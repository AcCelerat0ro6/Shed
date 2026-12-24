"""Elasticsearch 8 异步存储客户端与连接工厂。

本模块依据部署配置建立面向 Elasticsearch 8 集群的异步 HTTP 连接，负责：
- 握手阶段强制校验集群主版本号为 ``8.x``，避免不兼容的脚本打分或 DSL 语法在运行期隐性失败；
- 为检索、索引探测与映射读取提供面向瞬态网关/传输故障（502/503/504 及 ``TransportError``）
  的有限次透明重试；
- 将底层连接生命周期交由异步上下文管理器 ``open_elasticsearch`` 托管。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from ..settings import ElasticsearchSettings

# 对齐 elastic-transport-go v8.9.0 的瞬态重试策略：针对 502/503/504 与传输层异常最多重试 3 次。
_RETRY_STATUSES = (502, 503, 504)
_MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# 对外存储句柄与生命周期工厂
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ElasticsearchStore:
    """绑定单一目标索引的 Elasticsearch 8 异步 HTTP 存储句柄，供检索仓储复用。"""

    client: httpx.AsyncClient
    index: str

    async def search(self, body: Mapping[str, object]) -> dict:
        """在当前配置的索引上执行 Elasticsearch Query DSL ``_search`` 请求。"""
        response = await _request(self.client, "POST", f"{quote(self.index, safe='')}/_search", json=dict(body))
        response.raise_for_status()
        return response.json()

    async def ensure_index(self, *, number_of_shards: int = 0, number_of_replicas: int = -1) -> None:
        """确保目标索引已存在；当返回 404 时按可选分片与副本设置自动创建空索引。"""
        index_path = quote(self.index, safe="")
        response = await _request(self.client, "HEAD", index_path)
        if response.status_code != 404:
            response.raise_for_status()
            return
        settings = {}
        if number_of_shards > 0:
            settings["number_of_shards"] = number_of_shards
        if number_of_replicas >= 0:
            settings["number_of_replicas"] = number_of_replicas
        response = await _request(self.client, "PUT", index_path, json={"settings": settings} if settings else {})
        response.raise_for_status()

    async def get_mapping(self) -> dict:
        """获取当前目标索引的字段映射（``_mapping``）定义，用于探测 ``.keyword`` 字段格式。"""
        response = await _request(self.client, "GET", f"{quote(self.index, safe='')}/_mapping")
        response.raise_for_status()
        return response.json()


@asynccontextmanager
async def open_elasticsearch(
    settings: ElasticsearchSettings, *, transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[ElasticsearchStore]:
    """按配置打开并校验 Elasticsearch 8 连接，退出上下文时自动关闭底层 HTTP 连接池。

    Args:
        settings: Elasticsearch 连接地址、认证凭据与默认索引配置。
        transport: 可选自定义 ``httpx.AsyncBaseTransport``（主要用于离线单测注入 Mock）。

    Yields:
        已通过版本握手验证的 ``ElasticsearchStore`` 实例。

    Raises:
        ValueError: 目标集群版本不是 Elasticsearch 8。
        httpx.HTTPError: 握手请求失败或集群不可达。
    """
    auth = (settings.username, settings.password) if settings.username else None
    timeout = httpx.Timeout(None, connect=30.0)
    async with httpx.AsyncClient(base_url=settings.addr, auth=auth, transport=transport, timeout=timeout) as client:
        response = await _request(client, "GET", "")
        response.raise_for_status()
        version = response.json().get("version", {}).get("number", "")
        if not isinstance(version, str) or version.partition(".")[0] != "8":
            raise ValueError(f"Expected Elasticsearch 8, received version {version!r}")
        yield ElasticsearchStore(client, settings.index)


# ---------------------------------------------------------------------------
# 内部瞬态重试辅助函数
# ---------------------------------------------------------------------------


async def _request(
    client: httpx.AsyncClient, method: str, path: str, *, json: Mapping[str, object] | None = None,
) -> httpx.Response:
    """向 Elasticsearch 发送异步 HTTP 请求，对传输层异常与 502/503/504 最多重试 3 次。"""
    # 与 elastic-transport-go v8.9.0 保持一致的重试上限与触发状态码。
    for _ in range(_MAX_RETRIES):
        try:
            response = await client.request(method, path, json=json)
        except httpx.TransportError:
            continue
        if response.status_code not in _RETRY_STATUSES:
            return response
    return await client.request(method, path, json=json)
