"""Elasticsearch 8 写入侧仓储扩展。

本模块继承检索侧 ``retrieval.elasticsearch_repository.ElasticsearchRetrieveRepository``，
复用其认证连接、索引句柄与精确匹配子字段探测能力，补齐学术文献入库所需的写入与补偿清理接口：
1. **显式稠密向量映射**（``prepare_vector``）：首次写向量前通过异步锁序列化注册
   ``dense_vector`` 映射，防止小维度测试或首批数据被 ES 动态识别为普通浮点数组；
2. **单条与 Bulk 幂等覆盖写入**（``save`` / ``batch_save``）：以 ``source_id`` 作为 ES ``_id``，
   同一分块的多种衍生来源（正文/图表/问题）各自独立覆盖重投，避免重复占用召回名额；
3. **强一致删除补偿**（``delete_by_knowledge_id_list`` / ``delete_by_chunk_id_list`` /
   ``delete_by_source_id_list``）：删除前主动 ``_refresh``，确保紧随部分成功 bulk 后的
   回滚能够彻底清除刚写入的残余索引文档。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from urllib.parse import quote

from ..retrieval.elasticsearch_repository import ElasticsearchRetrieveRepository as SearchRepository
from ..retrieval.engine_factory import ElasticsearchStore, _request
from ..retrieval.retriever import IndexInfo


# ---------------------------------------------------------------------------
# 1. Elasticsearch 8 读写一体仓储扩展
# ---------------------------------------------------------------------------
class ElasticsearchRetrieveRepository(SearchRepository):
    """带写入、映射校验与强制刷新删除能力的 Elasticsearch 8 仓储实现。"""

    def __init__(self, store: ElasticsearchStore, *, properties: Mapping[str, dict] | None = None) -> None:
        super().__init__(store, properties=properties)
        self._path = quote(store.index, safe="")
        self._mapping_lock = asyncio.Lock()

    async def prepare_vector(self, dimension: int) -> None:
        """首次写向量前显式创建 ``dense_vector`` 映射，并在已存在映射时校验维度兼容性。"""
        if dimension <= 0:
            return
        async with self._mapping_lock:
            mapping = self._properties.get("embedding")
            if mapping is None:
                mapping = {"type": "dense_vector", "dims": dimension}
                response = await _request(self._store.client, "PUT", f"{self._path}/_mapping",
                                          json={"properties": {"embedding": mapping}})
                response.raise_for_status()
                self._properties["embedding"] = mapping
            if mapping.get("type") != "dense_vector" or mapping.get("dims", dimension) != dimension:
                raise ValueError(f"incompatible Elasticsearch embedding mapping for dimension {dimension}")

    async def save(self, index_info: IndexInfo, params: Mapping[str, object] | None = None) -> None:
        """写入单条带向量的索引文档（以 ``source_id`` 作为文档 ``_id`` 覆盖写入）。"""
        doc = _document(index_info, params)
        if not doc["embedding"]:
            raise ValueError(f"empty embedding vector for chunk ID: {index_info.chunk_id}")
        await self.prepare_vector(len(doc["embedding"]))
        response = await _request(self._store.client, "PUT", f"{self._path}/_doc/{quote(index_info.source_id, safe='')}", json=doc)
        response.raise_for_status()

    async def batch_save(
        self, index_info_list: Sequence[IndexInfo], params: Mapping[str, object] | None = None,
    ) -> None:
        """通过 ES ``_bulk`` NDJSON 接口批量写入文档，并在响应中严格检查部分失败。"""
        if not index_info_list:
            return
        lines = []
        dimension = 0
        for info in index_info_list:
            doc = _document(info, params)
            # 同一 chunk 可有不同来源，按来源覆盖重投的文档，避免重复占用召回名额。
            action = json.dumps({"index": {"_index": self._store.index, "_id": info.source_id}})
            if vector := doc["embedding"]:
                if dimension and dimension != len(vector):
                    raise ValueError("incompatible Elasticsearch embedding dimensions in batch")
                dimension = len(vector)
            lines.extend((action, json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))))
        if dimension:
            await self.prepare_vector(dimension)
        response = await self._store.client.post(
            f"{self._path}/_bulk", content=("\n".join(lines) + "\n").encode("utf-8"),
            headers={"Content-Type": "application/x-ndjson"},
        )
        response.raise_for_status()
        inspect_bulk_response(response.json())

    def estimate_storage_size(
        self, index_info_list: Sequence[IndexInfo], params: Mapping[str, object] | None = None,
    ) -> int:
        """估算该批文档在 ES 中的存储开销（包含 UTF-8 正文、单精度浮点向量与约 50% 索引放大系数）。"""
        embeddings = (params or {}).get("embedding")
        size = 0
        for info in index_info_list:
            vector = embeddings.get(info.source_id) if isinstance(embeddings, Mapping) else None
            payload = len(info.content.encode("utf-8")) + (4 * len(vector) if vector is not None else 0)
            size += payload + 250 + payload // 2
        return size

    async def delete_by_knowledge_id_list(
        self, knowledge_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None:
        """按文献 ID 列表执行强制刷新后的精确批量删除。"""
        await self._delete("knowledge_id", knowledge_ids)

    async def delete_by_chunk_id_list(
        self, chunk_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None:
        """按分块 UUID 列表执行精准补偿删除。"""
        await self._delete("chunk_id", chunk_ids)

    async def delete_by_source_id_list(
        self, source_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None:
        """按索引来源 ID 列表删除指定衍生文档（如单个派生问题或单张图像向量）。"""
        await self._delete("source_id", source_ids)

    async def _delete(self, field: str, ids: Sequence[str]) -> None:
        """先刷新索引再执行 ``_delete_by_query?refresh=true``，并校验不存在残留冲突或超时。"""
        if not ids:
            return
        # Delete-by-query 只看得到已刷新文档。失败补偿可能紧跟在部分成功的 bulk 之后。
        client = self._store.client
        (await _request(client, "POST", f"{self._path}/_refresh")).raise_for_status()
        response = await _request(client, "POST", f"{self._path}/_delete_by_query?refresh=true",
                                  json={"query": {"terms": {self._id_field(field): list(ids)}}})
        response.raise_for_status()
        result = response.json()
        if result.get("failures") or result.get("timed_out") or result.get("version_conflicts"):
            raise RuntimeError(f"Elasticsearch incomplete delete by {field}")


# ---------------------------------------------------------------------------
# 2. Bulk 响应审查与文档序列化辅助
# ---------------------------------------------------------------------------
def inspect_bulk_response(response: dict) -> None:
    """审查 ES ``_bulk`` 响应体中的逐项错误。

    ES 在部分文档写入失败时仍会返回 HTTP 200；本函数仅汇总前 5 条失败的 ``_id`` 与错误类型，
    绝不将文献正文或向量内容泄露到异常消息中。
    """
    items = response.get("items", [])
    failures = [
        f"[{op} {item.get('_id', '')}] {(item.get('error') or {}).get('type', 'unknown')}"
        for entry in items for op, item in entry.items()
        if item.get("error") or item.get("status", 0) >= 400
    ]
    if failures:
        raise RuntimeError(
            f"elasticsearch: bulk partial failure ({len(failures)}/{len(items)} documents failed, "
            f"first {min(5, len(failures))}: {'; '.join(failures[:5])})"
        )
    if response.get("errors"):
        raise RuntimeError("elasticsearch: bulk reported errors without per-item failure detail")


def _document(info: IndexInfo, params: Mapping[str, object] | None) -> dict:
    """将 ``IndexInfo`` 校验并转换为 ES 写入文档字典，同时拦截非法 ``_id`` 路径段与超长字节。"""
    if not isinstance(info.source_id, str) or not info.source_id:
        raise ValueError("an Elasticsearch document requires a source_id")
    # quote 仍保留点段。单条和批量写入使用相同的路径限制与 ES _id 字节上限。
    if info.source_id in (".", "..") or len(info.source_id.encode("utf-8")) > 512:
        raise ValueError("Elasticsearch source_id cannot be '.' or '..' or exceed 512 UTF-8 bytes")
    params = params or {}
    vectors = params.get("embedding")
    enabled = params.get("chunk_enabled")
    vector = vectors.get(info.source_id) if isinstance(vectors, Mapping) else None
    return {
        "content": info.content, "source_id": info.source_id, "source_type": int(info.source_type),
        "chunk_id": info.chunk_id, "knowledge_id": info.knowledge_id, "knowledge_base_id": info.knowledge_base_id,
        "tag_id": "", "embedding": list(vector) if vector is not None else None,
        "is_enabled": enabled.get(info.chunk_id, info.is_enabled) if isinstance(enabled, Mapping) else info.is_enabled,
        "is_recommended": info.is_recommended,
    }
