"""Read the first stored image of a search result, using its owning KB and storage binding."""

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
from pathlib import Path
from typing import Protocol

import httpx

from .image_evidence import image_infos
from .image_rerank import MAX_IMAGE_BYTES
from .knowledgebase_search import KnowledgeBaseRepository
from .search import SearchResult

logger = logging.getLogger(__name__)
_PROVIDERS = {"local", "minio", "cos", "tos", "s3", "oss", "ks3", "obs", "dummy"}
_RESTRICTED_PORTS = {22, 23, 25, 445, 3389, 5432, 3306, 6379, 27017, 9200, 2379, 2380, 8500, 4001}
_BLOCKED_SUFFIXES = (".local", ".localhost", ".internal", ".corp", ".lan", ".home", ".localdomain",
                     ".svc.cluster.local", ".pod.cluster.local")
_BLOCKED_NAMES = {"localhost", "metadata.tencentyun.com", "kubernetes", "kubernetes.default", "kubernetes.default.svc"}
_IP_LIKE = re.compile(r"(?:\d{8,10}|0x[0-9a-f]{6,8}|(?:0[0-7]+|0x[0-9a-f]+)\..*)", re.I)


async def _bounded_read(stream: AsyncIterable[bytes], limit: int) -> bytes:
    buf = bytearray()
    async for part in stream:
        if len(buf) + len(part) > limit:
            raise ValueError(f"image exceeds {limit} bytes")
        buf.extend(part)
    return bytes(buf)


def _whitelisted(host: str) -> bool:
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


async def _pinned_host(url: httpx.URL) -> str:
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
        raise ValueError("invalid HTTP image URL")
    host = url.raw_host.decode("ascii").lower()
    allowed = _whitelisted(host)
    port = url.port or (443 if url.scheme == "https" else 80)
    if not allowed:
        if (len(str(url).encode()) > 2048 or host.rstrip(".") in _BLOCKED_NAMES
                or host.rstrip(".").endswith(_BLOCKED_SUFFIXES) or port in _RESTRICTED_PORTS
                or _IP_LIKE.fullmatch(host)):
            raise ValueError("image URL is restricted")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            raise ValueError("direct IP image URL is restricted")
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = [info[4][0] for info in infos]
    if not addresses or (not allowed and not all(_public(ip) for ip in addresses)):
        raise ValueError("image URL resolves to a restricted address")
    return addresses[0]


async def download_image(url: str) -> bytes:
    try:
        mb = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    except ValueError:
        mb = 50
    limit = min(MAX_IMAGE_BYTES, (mb if mb > 0 else 50) << 20)
    current = httpx.URL(url)
    # Connection authority is the checked IP, while Host, TLS SNI and certificate
    # verification use the original host. Recheck DNS and scheme at every hop.
    async with asyncio.timeout(60), httpx.AsyncClient(
        trust_env=False, timeout=60, limits=httpx.Limits(max_keepalive_connections=0),
    ) as client:
        for _ in range(10):
            ip = await _pinned_host(current)
            async with client.stream("GET", current.copy_with(host=ip), headers={"Host": current.netloc.decode("ascii"),
                                     "Accept-Encoding": "identity"},
                                     extensions={"sni_hostname": current.raw_host.decode("ascii")}) as response:
                if response.is_redirect and "location" in response.headers:
                    current = current.join(response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise ValueError(f"HTTP {response.status_code} fetching image")
                try:
                    length = int(response.headers.get("content-length", ""))
                except ValueError:
                    length = None
                if length is not None and length > limit:
                    raise ValueError(f"image exceeds {limit} bytes")
                return await _bounded_read(response.aiter_bytes(chunk_size=65536), limit)
    raise ValueError("stopped after 10 redirects")


@dataclass(frozen=True, slots=True)
class ImageStorageBinding:
    backend_id: str = ""
    provider: str = ""


class ImageFileService(Protocol):
    def open_image(self, url: str) -> AbstractAsyncContextManager[AsyncIterable[bytes]]: ...


ResourceResolver = Callable[[str], Awaitable[ImageStorageBinding | None]]
FileServiceResolver = Callable[[str, ImageStorageBinding], Awaitable[ImageFileService]]


class KnowledgeImageReader:
    def __init__(self, repo: KnowledgeBaseRepository, *, resolve_resource: ResourceResolver | None = None,
                 resolve_file_service: FileServiceResolver | None = None, default_service: ImageFileService | None = None):
        self._repo = repo
        self._resolve_resource = resolve_resource
        self._resolve_file_service = resolve_file_service
        self._default_service = default_service

    async def __call__(self, row: SearchResult) -> bytes:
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


def _read_local(relative: str) -> bytes:
    base = Path(os.getenv("LOCAL_STORAGE_BASE_DIR") or "/data/files").resolve()
    path = (base / relative.lstrip("/")).resolve(strict=True)
    if not path.is_relative_to(base):
        raise ValueError("image path is outside the storage directory")
    with path.open("rb") as stream:
        data = stream.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image exceeds 32 MiB")
    return data
