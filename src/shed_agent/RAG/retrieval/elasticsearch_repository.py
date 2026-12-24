"""Elasticsearch 8 多通道（BM25 关键词 + 脚本余弦向量）检索仓储。

本模块实现 ``RetrieveEngine`` 协议的 Elasticsearch 8 后端适配器：
- 关键词通道：构建带前置元数据/启用状态过滤的 BM25 ``match`` 查询，保留原始 BM25 分值；
- 向量通道：通过 Painless ``cosineSimilarity`` 脚本得分执行带 ``min_score`` 截断的精确语义召回；
- 映射自适应：启动探测索引映射，自动兼容显式 ``keyword`` 映射与历史 ``text + .keyword`` 映射；
- 派生问题隔离：对关闭问题生成的文档型知识库，通过 Painless 脚本过滤 ``source_id`` 带有
  ``<chunk_id>-`` 前缀的派生问题索引行，同时不影响 FAQ 相似问命中。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from .knowledgebase_search_fanout import sanitize_for_log
from .retriever import DocumentChunk, IndexWithScore, MatchType, RetrieveParams, RetrieveResult, RetrieverType, SourceType

if TYPE_CHECKING:
    from .engine_factory import ElasticsearchStore

logger = logging.getLogger(__name__)

# Painless 向量余弦相似度打分脚本，将负相似度截断至 0.0 以满足 ES script_score 非负约束。
_VECTOR_SCORE = "Math.max(cosineSimilarity(params.query_vector, 'embedding'), 0.0)"

# 派生问题行判定脚本：同一正文分块衍生的研究问题与正文共享 chunk_id，但 source_id 形如 "<chunk_id>-..."。
_IS_GENERATED_QUESTION = (
    "if (!doc.containsKey(params.chunk) || doc[params.chunk].size() == 0 "
    "|| !doc.containsKey(params.source) || doc[params.source].size() == 0) return false; "
    "String chunk = doc[params.chunk].value; "
    "return !chunk.isEmpty() && doc[params.source].value.startsWith(chunk + '-');"
)


# ---------------------------------------------------------------------------
# 核心 Elasticsearch 检索仓储实现
# ---------------------------------------------------------------------------


class IndexNotReadyError(RuntimeError):
    """检索索引尚无可用的字段映射。"""


class ElasticsearchRetrieveRepository:
    """基于单一共享 Elasticsearch 8 索引的关键词与向量双通道检索仓储。

    并发调度由上层 ``CompositeRetrieveEngine`` 负责；本类专注于单通道 DSL 构造、
    前置过滤条件拼装与命中结果解码：
    - 标准字段（ID、``content``、``embedding``、``is_enabled``）可直接查询；
    - 关键词和向量通道共用知识库、文献 ID 过滤及排除条件；
    - 索引行若同时持久化了 ``text`` 原文字段，解码时会自动还原内嵌 ``DocumentChunk``。
    """

    def __init__(self, store: ElasticsearchStore, *, properties: Mapping[str, dict] | None = None) -> None:
        self._store = store
        self._properties = dict(properties or {})
        self._use_keyword_suffix = self._properties.get("chunk_id", {}).get("type") != "keyword"
        self._routes = {
            RetrieverType.KEYWORDS: self._retrieve_keywords,
            RetrieverType.VECTOR: self._retrieve_vector,
        }

    @classmethod
    async def open(
        cls, store: ElasticsearchStore, *, number_of_shards: int = 0, number_of_replicas: int = -1,
        read_only: bool = False,
    ) -> ElasticsearchRetrieveRepository:
        """查询入口只读映射。入库入口仍允许建索引并兼容尚无映射的空库。"""
        if not read_only:
            try:
                await store.ensure_index(number_of_shards=number_of_shards, number_of_replicas=number_of_replicas)
            except Exception:
                logger.exception("failed to ensure Elasticsearch index %r", store.index)
        try:
            mapping = await store.get_mapping()
        except Exception:
            if read_only:
                raise
            logger.warning("failed to get Elasticsearch mapping, using .keyword ID suffix", exc_info=True)
            return cls(store)

        index_mapping = mapping.get(store.index)
        if read_only and index_mapping is None and len(mapping) == 1:
            # ES 使用别名查询时按物理索引名返回映射。
            index_mapping = next(iter(mapping.values()))
        if index_mapping is None:
            if read_only:
                raise IndexNotReadyError("missing index mapping")
            logger.warning("index %r absent from Elasticsearch mapping, using .keyword ID suffix", store.index)
            return cls(store)
        props = index_mapping.get("mappings", {}).get("properties", {})
        if "chunk_id" not in props:
            if read_only:
                raise IndexNotReadyError("missing chunk_id mapping")
            logger.info("no chunk_id mapping for index %r, using .keyword ID suffix", store.index)
        return cls(store, properties=props)

    def support(self) -> tuple[RetrieverType, ...]:
        """返回本仓储支持的检索通道（关键词 ``KEYWORDS`` 与向量 ``VECTOR``）。"""
        return tuple(self._routes)

    async def retrieve(self, params: RetrieveParams) -> list[RetrieveResult]:
        """按 ``params.retriever_type`` 分发至对应通道执行召回。

        Raises:
            ValueError: 请求的检索通道不受本仓储支持。
            NotImplementedError: 请求携带了当前文本召回尚未支持的 ``tag_ids`` 物理过滤。
        """
        logger.debug("Elasticsearch retrieve: channel=%s", params.retriever_type)
        handler = self._routes.get(params.retriever_type)
        if handler is None:
            raise ValueError(f"invalid retriever type: {params.retriever_type}")
        if params.tag_ids:
            raise NotImplementedError("tag filters are not supported by text recall")
        return await handler(params)

    # -----------------------------------------------------------------------
    # 通道执行与 DSL 构造内部方法
    # -----------------------------------------------------------------------

    async def _retrieve_keywords(self, params: RetrieveParams) -> list[RetrieveResult]:
        """执行 BM25 关键词检索，保留原始 BM25 相关度得分（向量阈值不作用于关键词通道）。"""
        logger.info("Elasticsearch keyword retrieval: query=%s top_k=%d",
                    sanitize_for_log(params.query), params.top_k)
        query = {"bool": {
            "filter": self._get_base_conditions(params),
            "must": [{"match": {"content": {"query": params.query}}}],
        }}
        # 关键词召回保留原始 BM25 得分，由融合阶段统一归一化或参与 RRF；向量阈值仅作用于向量通道。
        return await self._search(params, query, MatchType.KEYWORDS)

    async def _retrieve_vector(self, params: RetrieveParams) -> list[RetrieveResult]:
        """执行基于 Painless 余弦相似度的精确向量检索，并下推 ``min_score`` 阈值。"""
        logger.info("Elasticsearch vector retrieval: dim=%d top_k=%d threshold=%.4f",
                    len(params.embedding), params.top_k, params.threshold)
        query = {"script_score": {
            "query": {"bool": {"filter": self._get_base_conditions(params)}},
            "script": {"source": _VECTOR_SCORE, "params": {"query_vector": list(params.embedding)}},
            "min_score": params.threshold,
        }}
        return await self._search(params, query, MatchType.EMBEDDING)

    async def _search(self, params: RetrieveParams, query: dict, match_type: MatchType) -> list[RetrieveResult]:
        """发送 ``_search`` 请求（排除大体积 ``embedding`` 字段回传）并解码全部命中记录。"""
        try:
            response = await self._store.search({
                "query": query, "size": params.top_k, "_source": {"excludes": ["embedding"]},
            })
            results = [_decode_hit(hit, match_type) for hit in response["hits"]["hits"]]
        except Exception:
            logger.exception("Elasticsearch %s search failed", params.retriever_type)
            raise
        if results:
            logger.info("Elasticsearch %s retrieval found %d results", params.retriever_type, len(results))
            logger.debug("top Elasticsearch score: %.4f", results[0].score)
        else:
            logger.warning("no Elasticsearch %s matches found", params.retriever_type)
        return [RetrieveResult(retriever_type=params.retriever_type, results=results)]

    def _get_base_conditions(self, params: RetrieveParams) -> list[dict]:
        """构造所有检索通道共享的 ES ``bool.filter`` 前置过滤条件。"""
        must: list[dict] = []
        for field, ids in (
            ("knowledge_base_id", params.knowledge_base_ids),
            ("knowledge_id", params.knowledge_ids),
        ):
            if ids:
                must.append({"terms": {self._id_field(field): list(ids)}})

        # 使用 must_not 排除显式禁用的行，同时允许缺失 is_enabled 字段的历史索引行正常参与召回。
        must_not: list[dict] = [{"term": {"is_enabled": False}}]
        for field, ids in (
            ("knowledge_id", params.exclude_knowledge_ids),
            ("chunk_id", params.exclude_chunk_ids),
        ):
            if ids:
                must_not.append({"terms": {self._id_field(field): list(ids)}})
        if params.exclude_generated_question_kb_ids:
            must_not.append({"bool": {"filter": [
                {"terms": {self._id_field("knowledge_base_id"): list(params.exclude_generated_question_kb_ids)}},
                {"term": {"source_type": int(SourceType.CHUNK)}},
                {"script": {"script": {
                    "source": _IS_GENERATED_QUESTION,
                    "params": {"chunk": self._id_field("chunk_id"), "source": self._id_field("source_id")},
                }}},
            ]}})

        return [{"bool": {"must": must, "must_not": must_not}}]

    def _id_field(self, field: str) -> str:
        """依据索引映射探测结果返回用于精确匹配的 ID 字段名（原字段或 ``.keyword``）。"""
        return f"{field}.keyword" if self._use_keyword_suffix else field


# ---------------------------------------------------------------------------
# 内部 ES 命中行解码函数
# ---------------------------------------------------------------------------


def _decode_hit(hit: dict, match_type: MatchType) -> IndexWithScore:
    """将单条 Elasticsearch ``hits.hits`` 文档解码为标准化 ``IndexWithScore``。"""
    source = hit["_source"]
    chunk_id = source.get("chunk_id", "")
    chunk = None
    if "text" in source:
        # 索引中的 content 可能是派生问题或摘要；仅当行内持久化了权威 text 原文时构造 DocumentChunk。
        chunk = DocumentChunk(
            chunk_id=chunk_id, text=source["text"], package=source.get("package", ""),
            version=source.get("version", ""), doc_type=source.get("doc_type", ""),
            source_url=source.get("source_url", ""), section=source.get("section", ""),
            context_header=source.get("context_header", ""), chunk_metadata=source.get("chunk_metadata", {}),
        )
    score = float(hit["_score"])
    return IndexWithScore(
        id=hit["_id"], content=source.get("content", ""), source_id=source.get("source_id", ""),
        source_type=SourceType(source.get("source_type", 0)), chunk_id=chunk_id,
        knowledge_id=source.get("knowledge_id", ""), knowledge_base_id=source.get("knowledge_base_id", ""),
        score=score, vector_score=score if match_type == MatchType.EMBEDDING else 0.0,
        match_type=match_type, is_enabled=source.get("is_enabled", False), chunk=chunk,
    )
