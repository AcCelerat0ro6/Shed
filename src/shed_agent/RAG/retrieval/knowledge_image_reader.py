"""检索结果关联图表原件的安全读取器与防 SSRF 远程文件下载。

当多模态重排或 VLM 图表精读需要获取某条 ``SearchResult`` 对应的原始论文图表时，
本模块依据分块所属知识库的存储绑定路由至正确的读取路径：
- 本地托管资源（``local://...``）：校验规范路径严格位于应用本地存储根目录内，防路径穿越；
- 对象存储与托管资源（``storage://...``、``resource://...``、``minio://``、``s3://``、``oss://`` 等）：
  按知识库存储绑定或宿主回调解析对应的 ``ImageFileService`` 流式读取并受 32 MiB 字节上限保护；
- 外部 HTTP(S) 资源：通过 ``download_file`` 执行严格防 SSRF 校验（禁止内网/环回/保留 IP、
  限制危险端口、禁用环境代理、逐跳校验重定向并使用已校验的固定 IP 建连且保留原 Host 与 TLS SNI）。
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import socket
from collections.abc import AsyncIterable, Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from ...paths import local_storage_root
from ..common.local_paths import normalized_path
from .image_evidence import image_infos
from .image_rerank import MAX_IMAGE_BYTES
from .knowledgebase_search import KnowledgeBaseRepository
from .search import SearchResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 核心存储绑定模型、文件服务协议与检索结果图片读取器
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImageStorageBinding:
    """标识某张托管图片归属的对象存储后端 ID 与提供商类型。"""

    backend_id: str = ""
    provider: str = ""


class ImageFileService(Protocol):
    """宿主提供的底层图表文件只读流服务协议。"""

    def open_image(self, url: str) -> AbstractAsyncContextManager[AsyncIterable[bytes]]:
        """以异步字节流上下文打开指定图片地址。"""
        ...


# 按 ``resource://`` 引用解析其存储绑定的异步回调。
ResourceResolver = Callable[[str], Awaitable[ImageStorageBinding | None]]
# 按 ``(knowledge_base_id, binding)`` 解析底层图片文件读取服务的异步回调。
FileServiceResolver = Callable[[str, ImageStorageBinding], Awaitable[ImageFileService]]


class KnowledgeImageReader:
    """面向 ``SearchResult`` 的统一图表原件读取器（满足 ``ImageLoader`` 协议）。

    解析顺序：
        1. 提取结果中 ``image_info[0]`` 的有效地址；
        2. 非托管协议（如普通 ``http://`` / ``https://``）直接走防 SSRF 远程安全下载；
        3. 托管协议查询所属知识库与资源绑定，优先调用解析出的 ``ImageFileService``，
           无外部服务且为 ``local://`` 时在工作线程安全读取本地存储目录文件。
    """

    def __init__(self, repo: KnowledgeBaseRepository, *, resolve_resource: ResourceResolver | None = None,
                 resolve_file_service: FileServiceResolver | None = None, default_service: ImageFileService | None = None):
        self._repo = repo
        self._resolve_resource = resolve_resource
        self._resolve_file_service = resolve_file_service
        self._default_service = default_service

    async def __call__(self, row: SearchResult) -> bytes:
        """读取单条检索结果关联的首张图表原件二进制字节（受 ``MAX_IMAGE_BYTES`` 上限保护）。"""
        try:
            infos = image_infos(row.image_info)
        except (ValueError, TypeError) as error:
            raise ValueError(f"chunk {row.id} carries no image") from error
        if not infos:
            raise ValueError(f"chunk {row.id} carries no image")
        if not infos[0].address:
            raise ValueError(f"chunk {row.id} carries no image URL")
        url = infos[0].address
        scoped = re.fullmatch(r"storage://([^/]+)/(.+)", url)
        path = scoped[2] if scoped else url
        provider = path.partition("://")[0]
        resource = bool(re.fullmatch(r"resource://[A-Za-z0-9_-]{22}", url))
        if not resource and provider not in _PROVIDERS:
            return await download_image(url)

        kb = await self._repo.get_knowledge_base_by_id(row.knowledge_base_id)
        if kb is None:
            raise LookupError(f"knowledge base {row.knowledge_base_id} is unavailable")
        binding = ImageStorageBinding(scoped[1] if scoped else "", provider if provider in _PROVIDERS else "")
        if resource and self._resolve_resource:
            try:
                resolved = await self._resolve_resource(url)
                if resolved is not None:
                    binding = resolved
            except Exception:
                logger.warning("cannot resolve stored image resource", exc_info=True)
        if not binding.provider:
            binding = ImageStorageBinding(binding.backend_id or getattr(kb, "storage_backend_id", "") or "",
                                          getattr(kb, "storage_provider", "").strip().lower())
        service = self._default_service
        if self._resolve_file_service:
            try:
                service = await self._resolve_file_service(row.knowledge_base_id, binding)
            except Exception:
                logger.warning("cannot resolve image storage, using default service", exc_info=True)
        if service is not None:
            async with service.open_image(url) as stream:
                return await _bounded_read(stream, MAX_IMAGE_BYTES)
        if path.startswith("local://"):
            return await asyncio.to_thread(_read_local, path.removeprefix("local://"))
        raise LookupError(f"no image file service for {binding.provider or 'resource'}")


# ---------------------------------------------------------------------------
# 公开防 SSRF 远程文件/图片下载与 URL 预检接口
# ---------------------------------------------------------------------------


async def download_image(url: str) -> bytes:
    """按图片体积预算（取 ``MAX_IMAGE_BYTES`` 与 ``MAX_FILE_SIZE_MB`` 环境变量较小值）安全下载远程图片。"""
    try:
        mb = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    except ValueError:
        mb = 50
    limit = min(MAX_IMAGE_BYTES, (mb if mb > 0 else 50) << 20)
    return await download_file(url, limit=limit)


async def download_file(url: str, *, limit: int) -> bytes:
    """以逐跳防 SSRF 校验与严格字节预算安全下载远程文献原件或图片。

    安全机制：
        - 禁用环境代理与连接复用，整体受 60 秒超时保护，最多跟随 10 次重定向；
        - 每一跳均重新执行 URL 语法校验与 DNS 解析，验证全部解析 IP 均为公网地址（除非命中白名单）；
        - 直接连接校验通过的固定 IP（防 DNS Rebinding），同时通过 ``Host`` 请求头与 ``sni_hostname``
          扩展保留原始域名以完成正常路由与 TLS 证书校验。

    Args:
        url: 目标 HTTP/HTTPS 资源地址。
        limit: 允许读取的最大响应体字节数。

    Returns:
        下载完成的原始文件字节。

    Raises:
        ValueError: URL 语法非法、命中 SSRF 拦截规则、非 200 状态码、体积超限或重定向次数超限。
    """
    current = parse_download_url(url)
    # 连接目标锁定为已核验的公网 IP（防 DNS 重绑定），Host 头与 TLS SNI/证书验证保持原始域名；每跳重检。
    async with asyncio.timeout(60), httpx.AsyncClient(
        trust_env=False, timeout=60, limits=httpx.Limits(max_keepalive_connections=0),
    ) as client:
        for _ in range(10):
            ip = await _pinned_host(current)
            async with client.stream("GET", current.copy_with(host=ip), headers={"Host": current.netloc.decode("ascii"),
                                     "Accept-Encoding": "identity"},
                                     extensions={"sni_hostname": current.raw_host.decode("ascii")}) as response:
                if response.is_redirect and "location" in response.headers:
                    current = parse_download_url(response.headers["location"], base=current)
                    continue
                if response.status_code != 200:
                    raise ValueError(f"HTTP {response.status_code} fetching file")
                try:
                    length = int(response.headers.get("content-length", ""))
                except ValueError:
                    length = None
                if length is not None and length > limit:
                    raise ValueError(f"file exceeds {limit} bytes")
                return await _bounded_read(response.aiter_bytes(chunk_size=65536), limit)
    raise ValueError("stopped after 10 redirects")


def parse_download_url(value: str, *, base: httpx.URL | None = None) -> httpx.URL:
    """对下载目标地址执行纯语法安全预检（不触发 DNS 查询），支持相对重定向 ``Location`` 解析。

    拒绝包含空白/控制字符、空端口、内嵌用户信息（``user:pass@``）或非 HTTP(S) 协议的 URL。
    """
    # urlsplit 可能静默忽略部分控制字符，因此先行拦截原始空白与控制字符，保留合法百分号编码（如 %20）。
    if re.search(r"[\s\x00-\x1f\x7f-\x9f]", value):
        raise ValueError("invalid HTTP(S) URL")
    parsed = urlsplit(value)
    # 显式访问 parsed.port 以触发标准库对端口格式与有效范围的严格校验。
    if parsed.port == 0 or parsed.netloc.endswith(":") or parsed.username is not None:
        raise ValueError("invalid HTTP(S) URL")
    url = httpx.URL(value) if base is None else base.join(value)
    _download_port(url)
    return url


# ---------------------------------------------------------------------------
# 内部安全策略常量、SSRF 防护与本地沙盒读取辅助函数
# ---------------------------------------------------------------------------

# 识别为托管存储后端的 URI 协议头集合。
_PROVIDERS = {"local", "minio", "cos", "tos", "s3", "oss", "ks3", "obs", "dummy"}
# 禁止外部下载触达的常见内网基础服务端口（SSH、数据库、Redis、ES、Etcd 等）。
_RESTRICTED_PORTS = {22, 23, 25, 445, 3389, 5432, 3306, 6379, 27017, 9200, 2379, 2380, 8500, 4001}
# 禁止访问的内网与集群保留域名后缀。
_BLOCKED_SUFFIXES = (".local", ".localhost", ".internal", ".corp", ".lan", ".home", ".localdomain",
                     ".svc.cluster.local", ".pod.cluster.local")
# 禁止访问的环回、云厂商元数据与 Kubernetes 内部主机名。
_BLOCKED_NAMES = {"localhost", "metadata.tencentyun.com", "kubernetes", "kubernetes.default", "kubernetes.default.svc"}
# 拦截十进制整数、十六进制或八进制混淆形式的 IP 字面量。
_IP_LIKE = re.compile(r"(?:\d{8,10}|0x[0-9a-f]{6,8}|(?:0[0-7]+|0x[0-9a-f]+)\..*)", re.I)


async def _bounded_read(stream: AsyncIterable[bytes], limit: int) -> bytes:
    """从异步字节流按硬字节上限累积读取全部数据，超限时立即中断并抛出 ``ValueError``。"""
    buf = bytearray()
    async for part in stream:
        if len(buf) + len(part) > limit:
            raise ValueError(f"file exceeds {limit} bytes")
        buf.extend(part)
    return bytes(buf)


def _whitelisted(host: str) -> bool:
    """检查目标主机是否命中环境变量 ``SSRF_WHITELIST`` / ``SSRF_WHITELIST_EXTRA`` 白名单（支持精确域名、通配子域与 CIDR）。"""
    for name in ("SSRF_WHITELIST", "SSRF_WHITELIST_EXTRA"):
        for raw in os.getenv(name, "").split(","):
            entry = raw.strip().lower()
            if not entry:
                continue
            if entry == host or (entry.startswith("*.") and len(entry) > 2 and host.endswith(entry[1:])):
                return True
            if "/" in entry:
                try:
                    if ipaddress.ip_address(host) in ipaddress.ip_network(entry, strict=False):
                        return True
                except ValueError:
                    continue
    return False


def _public(address: str) -> bool:
    """校验 IPv4/IPv6 地址（含 IPv4 映射、6to4、NAT64、Teredo 封装地址）是否为可安全访问的公网单播地址。"""
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return _public(str(ip.ipv4_mapped))
        if ip.teredo or ip.is_site_local or ip in ipaddress.ip_network("64:ff9b:1::/48"):
            return False
        embedded = ip.sixtofour
        if ip in ipaddress.ip_network("64:ff9b::/96") or int(ip) < 2**32:
            embedded = ipaddress.IPv4Address(int(ip) & 0xffffffff)
        if embedded:
            return _public(str(embedded))
    return ip.is_global and not ip.is_multicast and not ip.is_reserved and not (
        ip.version == 4 and ip in ipaddress.ip_network("192.0.0.0/24")
    )


def _download_port(url: httpx.URL) -> int:
    """校验 URL 仅使用 HTTP/HTTPS、不含凭据且端口有效，返回显式或默认端口号。"""
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
        raise ValueError("invalid HTTP(S) URL")
    if url.port is None:
        return 443 if url.scheme == "https" else 80
    if not 1 <= url.port <= 65535:
        raise ValueError("invalid HTTP(S) port")
    return url.port


async def _pinned_host(url: httpx.URL) -> str:
    """对下载主机执行 SSRF 黑白名单校验并解析 DNS，确认全部解析 IP 合法后返回首个固定连接 IP。"""
    port = _download_port(url)
    host = url.raw_host.decode("ascii").lower()
    allowed = _whitelisted(host)
    if not allowed:
        if (len(str(url).encode()) > 2048 or host.rstrip(".") in _BLOCKED_NAMES
                or host.rstrip(".").endswith(_BLOCKED_SUFFIXES) or port in _RESTRICTED_PORTS
                or _IP_LIKE.fullmatch(host)):
            raise ValueError("URL is restricted")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            raise ValueError("direct IP URL is restricted")
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = [info[4][0] for info in infos]
    if not addresses or (not allowed and not all(_public(ip) for ip in addresses)):
        raise ValueError("URL resolves to a restricted address")
    return addresses[0]


def _read_local(relative: str) -> bytes:
    """在应用本地存储根目录沙盒内安全读取相对路径图片，拦截符号链接或路径穿越与 32 MiB 超限。"""
    base = normalized_path(local_storage_root())
    path = normalized_path((base / relative.lstrip("/")).resolve(strict=True))
    if not path.is_relative_to(base):
        raise ValueError("image path is outside the storage directory")
    with path.open("rb") as stream:
        data = stream.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image exceeds 32 MiB")
    return data
