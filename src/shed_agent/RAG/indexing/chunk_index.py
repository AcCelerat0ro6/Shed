"""多通道混合索引路由与向量/关键词批量写入服务。

本模块对标 WeKnora 的组合索引写入架构，统一承载学术文献正文分块、图表文本子块、
预计算图像稠密向量以及后处理摘要/派生问题的写入、容量估算与补偿回滚：
1. **聚合路由**（``CompositeIndexEngine``）：按仓储实例去重分组，同一混合引擎（如 ES 8）
   仅执行一次批量写入，不同底层存储并行写入并按知识库开关动态裁剪内置通道；
2. **混合写入服务**（``KeywordsVectorHybridRetrieveEngineService``）：解耦向量编码并发池与
   底层存储，支持内联 Base64 图像载荷剥离、指数退避重试、维度强校验与按分块 UUID 精准回滚；
3. **知识库路由解析**（``resolve_index_engine_for_kb`` / ``resolve_index_embedder``）：保证正文、
   图片与后处理始终落入同一知识库绑定的向量存储与召回通道。
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Protocol, runtime_checkable

from ..ingest.knowledge_process_config import KnowledgeBase
from ..retrieval.embedder import Embedder
from ..retrieval.knowledgebase_search import EmbeddingModelService
from ..retrieval.knowledgebase_search_fanout import VectorStoreUnavailableError
from ..retrieval.retriever import IndexInfo, RetrieveEngine, RetrieveParams, RetrieveResult, RetrieverType

# 入库端单次预检与索引写入的默认分块窗口大小。
INDEX_WINDOW_SIZE = 200


# ---------------------------------------------------------------------------
# 1. 索引存储与写入端协议契约
# ---------------------------------------------------------------------------
class IndexRepository(RetrieveEngine, Protocol):
    """底层索引仓储写入协议：在只读 ``RetrieveEngine`` 基础上扩展写、删与容量估算能力。"""

    async def save(self, index_info: IndexInfo, params: Mapping[str, object] | None = None) -> None: ...
    async def batch_save(self, index_info_list: Sequence[IndexInfo], params: Mapping[str, object] | None = None) -> None: ...
    async def delete_by_knowledge_id_list(self, knowledge_ids: Sequence[str], dimension: int, knowledge_type: str) -> None: ...
    def estimate_storage_size(self, index_info_list: Sequence[IndexInfo], params: Mapping[str, object] | None = None) -> int: ...


class IndexWriter(Protocol):
    """通用索引写入器协议：内置通道使用 ``RetrieverType``，扩展通道可使用自定义字符串名。"""

    async def batch_index(
        self, embedder: Embedder | None, index_info_list: Sequence[IndexInfo], retriever_types: Sequence[str],
    ) -> None: ...

    def estimate_storage_size(
        self, embedder: Embedder | None, index_info_list: Sequence[IndexInfo], retriever_types: Sequence[str],
    ) -> int: ...

    async def delete_by_knowledge_id_list(
        self, knowledge_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None: ...


@runtime_checkable
class PrecomputedVectorWriter(Protocol):
    """预计算向量写入扩展协议：按输入位置严格配对写入，禁止从图注文本二次重编码向量。"""

    async def batch_index_vectors(
        self, index_info_list: Sequence[IndexInfo], vectors: Sequence[Sequence[float]],
    ) -> None: ...


# ---------------------------------------------------------------------------
# 2. 组合索引路由器与知识库绑定解析
# ---------------------------------------------------------------------------
class CompositeIndexEngine:
    """按写入器实例聚合多个召回通道的组合路由引擎。

    同一底层存储实例（如同时承接向量与 BM25 的 ES 仓储）仅写入一次，避免重复提交；
    不同存储实例之间并发写入并等待全部退出后再向上报告异常，防止补偿清理与在途写入竞争。
    """

    def __init__(self, routes: Mapping[str, IndexWriter]) -> None:
        if not routes:
            raise ValueError("no index routes configured")
        grouped: dict[int, tuple[IndexWriter, list[str]]] = {}
        for channel, writer in routes.items():
            grouped.setdefault(id(writer), (writer, []))[1].append(channel)
        self._writers = tuple(grouped.values())

    def for_knowledge_base(self, kb: KnowledgeBase) -> CompositeIndexEngine:
        """按目标知识库的通道开关收窄内置向量/关键词通道，同时保留扩展通道与原路由不变。"""
        if kb.vector_enabled and kb.keyword_enabled:
            return self
        return CompositeIndexEngine({
            kind: writer for writer, kinds in self._writers for kind in kinds
            if (kind != RetrieverType.VECTOR or kb.vector_enabled)
            and (kind != RetrieverType.KEYWORDS or kb.keyword_enabled)
        })

    async def prepare(self, dimension: int) -> None:
        """在替换旧分块前预检所有底层索引引擎的向量维度映射。"""
        for writer, channels in self._writers:
            prepare = getattr(writer, "prepare", None)
            if prepare is not None:
                await prepare(dimension, channels)

    async def batch_index(self, embedder: Embedder | None, index_info_list: Sequence[IndexInfo]) -> None:
        """按 ``source_id`` 去重后向全部聚合写入器并发批量写入文本/向量索引。"""
        unique = {}
        for info in index_info_list:
            unique.setdefault(info.source_id, info)
        if unique:
            infos = tuple(unique.values())
            await _join([writer.batch_index(embedder, infos, kinds) for writer, kinds in self._writers])

    async def batch_index_vectors(
        self, embedder: Embedder, index_info_list: Sequence[IndexInfo], vectors: Sequence[Sequence[float]],
    ) -> None:
        """向所有启用向量通道的写入器并发提交预计算图像向量。

        同一混合引擎只写一次；纯关键词通道和其他非向量召回通道不会接收图像向量。
        """
        validate_vectors(vectors, len(index_info_list), embedder.get_dimensions())
        if not index_info_list:
            return
        seen = set()
        for info in index_info_list:
            if info.source_id in seen:
                raise ValueError(f"source id {info.source_id} appears twice")
            seen.add(info.source_id)
        targets: list[PrecomputedVectorWriter] = []
        for writer, channels in self._writers:
            if RetrieverType.VECTOR not in channels:
                continue
            if not isinstance(writer, PrecomputedVectorWriter):
                raise TypeError("vector index writer does not support precomputed vectors")
            targets.append(writer)
        if not targets:
            raise ValueError("no vector index route configured")
        await _join([writer.batch_index_vectors(index_info_list, vectors) for writer in targets])

    def estimate_storage_size(self, embedder: Embedder | None, index_info_list: Sequence[IndexInfo]) -> int:
        """汇总所有写入器对当前窗口的预估索引存储字节数。"""
        return sum(writer.estimate_storage_size(embedder, index_info_list, kinds) for writer, kinds in self._writers)

    async def delete_by_knowledge_id_list(
        self, knowledge_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None:
        """按文献 ID 列表并发删除全部聚合写入器中的索引记录。"""
        await _join([writer.delete_by_knowledge_id_list(knowledge_ids, dimension, knowledge_type)
                     for writer, _ in self._writers])

    async def delete_partial_index(
        self, knowledge_id: str, chunk_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None:
        """优先按本轮独有的分块 UUID 列表执行失败补偿清理，避免误删并发新代次写入的 ES 文档。"""
        async def rollback(writer: IndexWriter) -> None:
            delete = getattr(writer, "delete_partial_index", None)
            if delete is not None:
                await delete(knowledge_id, chunk_ids, dimension, knowledge_type)
            else:
                await writer.delete_by_knowledge_id_list([knowledge_id], dimension, knowledge_type)

        await _join([rollback(writer) for writer, _ in self._writers])


# 根据知识库绑定的 vector_store_id 解析组合索引引擎的异步回调协议。
IndexEngineResolver = Callable[[str | None], Awaitable[CompositeIndexEngine]]


async def resolve_index_engine_for_kb(
    kb: KnowledgeBase, writer: IndexWriter | None, resolver: IndexEngineResolver | None,
) -> CompositeIndexEngine:
    """为指定知识库解析统一写入路由，保证正文、图表与后处理共享同一存储与通道策略。"""
    if resolver is not None:
        engine = await resolver(kb.vector_store_id)
        return engine.for_knowledge_base(kb)
    if kb.vector_store_id:
        raise VectorStoreUnavailableError("bound vector store has no resolver")
    if writer is None:
        raise ValueError("no index engine configured")
    routes: dict[str, IndexWriter] = {}
    if kb.keyword_enabled:
        routes[RetrieverType.KEYWORDS] = writer
    if kb.vector_enabled:
        routes[RetrieverType.VECTOR] = writer
    return CompositeIndexEngine(routes)


async def resolve_index_embedder(kb: KnowledgeBase, models: EmbeddingModelService | None) -> Embedder | None:
    """按知识库配置解析向量化模型；纯关键词知识库直接返回 ``None``，不校验旧模型 ID。"""
    if not kb.vector_enabled:
        return None
    if models is None:
        raise ValueError("no embedding model service configured")
    return _require_embedder(await models.get_embedding_model(kb.embedding_model_id))


# ---------------------------------------------------------------------------
# 3. 混合检索/写入引擎服务实现
# ---------------------------------------------------------------------------
class KeywordsVectorHybridRetrieveEngineService:
    """关键词 + 稠密向量混合检索引擎写入适配器。

    仅依赖 ``Embedder`` 协议与 ``IndexRepository``，向量编码的并发限流策略交由注入的
    模型池负责，本类负责按窗口切批、并发落库与异常屏障收敛。
    """

    def __init__(self, repository: IndexRepository) -> None:
        self.repository = repository

    def support(self) -> Sequence[RetrieverType]:
        """透传底层仓储支持的召回通道类型集合。"""
        return self.repository.support()

    async def retrieve(self, params: RetrieveParams) -> list[RetrieveResult]:
        """透传检索请求至底层仓储。"""
        return await self.repository.retrieve(params)

    async def prepare(self, dimension: int, retriever_types: Sequence[str]) -> None:
        """若包含向量通道且底层仓储提供 ``prepare_vector``，则预先确保向量字段映射一致。"""
        prepare = getattr(self.repository, "prepare_vector", None)
        if prepare is not None and RetrieverType.VECTOR in retriever_types:
            await prepare(dimension)

    async def index(self, embedder: Embedder | None, index_info: IndexInfo, retriever_types: Sequence[str]) -> None:
        """单条索引写入：按需执行文本清洗与向量编码后调用仓储 ``save``。"""
        vectors = {}
        if RetrieverType.VECTOR in retriever_types:
            vectors[index_info.source_id] = await _require_embedder(embedder).embed(sanitize_for_embedding(index_info.content))
        await self.repository.save(index_info, {"embedding": vectors})

    async def batch_index(
        self, embedder: Embedder | None, index_info_list: Sequence[IndexInfo], retriever_types: Sequence[str],
    ) -> None:
        """按窗口并发批量索引：向量通道先批量编码再按批并发 ``batch_save``，关键词通道直接分批写入。"""
        vector = RetrieverType.VECTOR in retriever_types
        batch_size = _VECTOR_BATCH_SIZE if vector else _KEYWORD_BATCH_SIZE
        window_size = batch_size * _MAX_CONCURRENCY
        for start in range(0, len(index_info_list), window_size):
            window = index_info_list[start:start + window_size]
            embeddings = None
            if vector:
                embeddings = await _batch_embed(_require_embedder(embedder), [sanitize_for_embedding(i.content) for i in window])
            await self._save_window(window, batch_size, embeddings)

    async def batch_index_vectors(
        self, index_info_list: Sequence[IndexInfo], vectors: Sequence[Sequence[float]],
    ) -> None:
        """将已预计算的图像或跨模态稠密向量按窗口并发写入底层仓储。"""
        window_size = _VECTOR_BATCH_SIZE * _MAX_CONCURRENCY
        for start in range(0, len(index_info_list), window_size):
            end = start + window_size
            await self._save_window(index_info_list[start:end], _VECTOR_BATCH_SIZE, vectors[start:end])

    def estimate_storage_size(
        self, embedder: Embedder | None, index_info_list: Sequence[IndexInfo], retriever_types: Sequence[str],
    ) -> int:
        """估算本批文档的索引存储占用，向量通道使用零分配 ``range`` 占位避免构造稠密数组。"""
        params = {}
        if RetrieverType.VECTOR in retriever_types:
            # range 仅表示预估长度，不为每个分块创建稠密占位向量。
            placeholder = range(_require_embedder(embedder).get_dimensions())
            params["embedding"] = {info.source_id: placeholder for info in index_info_list}
        return self.repository.estimate_storage_size(index_info_list, params)

    async def delete_by_knowledge_id_list(
        self, knowledge_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None:
        """按文献 ID 列表删除索引记录。"""
        await self.repository.delete_by_knowledge_id_list(knowledge_ids, dimension, knowledge_type)

    async def delete_partial_index(
        self, knowledge_id: str, chunk_ids: Sequence[str], dimension: int, knowledge_type: str,
    ) -> None:
        """优先按分块 UUID 精准删除，底层不支持时降级为按整篇文献删除。"""
        delete = getattr(self.repository, "delete_by_chunk_id_list", None)
        if delete is not None:
            await delete(chunk_ids, dimension, knowledge_type)
        else:
            await self.delete_by_knowledge_id_list([knowledge_id], dimension, knowledge_type)

    async def _save_window(
        self, window: Sequence[IndexInfo], batch_size: int, embeddings: Sequence[Sequence[float]] | None,
    ) -> None:
        """将单个窗口拆分为子批并并发执行 ``batch_save``，等待全部退出后统一收敛错误。"""
        writes = []
        for offset in range(0, len(window), batch_size):
            batch = window[offset:offset + batch_size]
            params = {}
            if embeddings is not None:
                params["embedding"] = {info.source_id: embeddings[offset + i] for i, info in enumerate(batch)}
            writes.append(self.repository.batch_save(batch, params))
        await _join(writes)


# ---------------------------------------------------------------------------
# 4. 公开文本清洗与向量维度校验工具
# ---------------------------------------------------------------------------
def sanitize_for_embedding(content: str) -> str:
    """在送入向量模型前剥离残留 Base64 data URI 载荷并施加安全字符上限。"""
    if "base64," in content.lower():
        for pattern in _IMAGE_PAYLOADS:
            content = pattern.sub("[image]", content)
    return content[:_SAFETY_MAX_CHARS]


def validate_vectors(vectors: Sequence[Sequence[float]], count: int, dimension: int) -> None:
    """强校验批量向量输出条数、非空性以及与索引声明维度的一致性。"""
    if len(vectors) != count:
        raise ValueError(f"embedding model returned {len(vectors)} embeddings for {count} inputs")
    for vector in vectors:
        if len(vector) == 0 or (dimension > 0 and len(vector) != dimension):
            raise ValueError(f"invalid embedding dimension {len(vector)} for model dimension {dimension}")


# ---------------------------------------------------------------------------
# 5. 内部批处理参数、正则常量与重试辅助函数
# ---------------------------------------------------------------------------
_VECTOR_BATCH_SIZE = 40
_KEYWORD_BATCH_SIZE = 10
_MAX_CONCURRENCY = 5
_EMBED_ATTEMPTS = 5
_EMBED_BASE_DELAY = 0.2
_SAFETY_MAX_CHARS = 20_000
_IMAGE_PAYLOADS = (
    re.compile(r"""<img\b[^>]*\bsrc=["']\s*data:image/[a-z0-9.+-]+;base64,[^"']+["'][^>]*>""", re.I | re.S),
    re.compile(r"!\[[^\]]*\]\(\s*data:image/[a-z0-9.+-]+;base64,[^)]+\)", re.I | re.S),
    re.compile(r"data:image/[a-z0-9.+-]+;base64,[a-z0-9+/=]{200,}", re.I),
    re.compile(r"data:[a-z0-9.+/-]+;base64,[a-z0-9+/=]{200,}", re.I),
)


def _require_embedder(model: Embedder | None) -> Embedder:
    """校验向量通道必需的编码模型已正确注入。"""
    if model is None:
        raise ValueError("vector indexing requires an embedding model")
    return model


async def _join(writes: Sequence[Awaitable[None]]) -> None:
    """等待本轮所有并发写入协程全部退出后再上抛首个异常，杜绝补偿清理与迟到写入并发交错。"""
    results = await asyncio.gather(*writes, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def _batch_embed(model: Embedder, texts: list[str]) -> Sequence[Sequence[float]]:
    """调用模型池执行批量向量化，对瞬态故障指数退避重试，对本地 ``ValueError`` 立即透传。"""
    for attempt in range(_EMBED_ATTEMPTS - 1):
        try:
            vectors = await model.batch_embed_with_pool(model, texts)
            break
        except ValueError:
            # 本地凭据、输入和维度校验失败，重新提交同一批输入不会改变结果。
            raise
        except Exception:
            await asyncio.sleep(_EMBED_BASE_DELAY * 2**attempt)
    else:
        vectors = await model.batch_embed_with_pool(model, texts)
    validate_vectors(vectors, len(texts), model.get_dimensions())
    return vectors
