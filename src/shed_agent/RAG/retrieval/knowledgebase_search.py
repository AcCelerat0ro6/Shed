"""文献库检索查询向量生成与维度一致性校验。

本模块负责将用户的学术检索问句或参考图片，通过目标文献库所绑定的嵌入模型转换为
查询向量，并在返回前严格校验实际向量维度与模型配置维度是否匹配，防止因模型配置
漂移或索引未重建导致静默检索失真。
"""

import logging
from collections.abc import Sequence
from typing import Protocol

from .embedder import Embedder, as_image_embedder, embed_image_query, embed_query
from .imageprep import prepare_image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 依赖仓储/模型协议与维度异常定义
# ---------------------------------------------------------------------------


class KnowledgeBase(Protocol):
    """查询向量生成所需的最小文献库元数据视图。"""

    @property
    def embedding_model_id(self) -> str:
        """返回该文献库绑定的向量模型 ID。"""
        ...


class KnowledgeBaseRepository(Protocol):
    """按 ID 读取文献库配置的只读仓储协议。"""

    async def get_knowledge_base_by_id(self, kb_id: str) -> KnowledgeBase | None:
        """根据知识库 ID 加载文献库元数据。"""
        ...


class EmbeddingModelService(Protocol):
    """按模型 ID 解析并初始化向量模型实例的服务协议。"""

    async def get_embedding_model(self, model_id: str) -> Embedder:
        """加载指定 ID 对应的 ``Embedder`` 实例。"""
        ...


class QueryEmbeddingDimensionError(ValueError):
    """生成的查询向量维度与模型声明配置不一致时抛出的诊断异常（错误码 2201）。"""

    code = 2201

    def __init__(self, model: str, expected: int, actual: int) -> None:
        hint = f"check the embedding model configuration and rebuild the affected index ({expected} dimensions)"
        self.details = {"model": model, "expected_dimension": expected, "actual_dimension": actual, "hint": hint}
        super().__init__(
            f"embedding vector dimension does not match the configured model {model!r}: "
            f"expected {expected}, got {actual}. {hint}"
        )


# ---------------------------------------------------------------------------
# 公开查询向量化入口
# ---------------------------------------------------------------------------


async def _query_model_id(kb_id: str, repo: KnowledgeBaseRepository) -> str:
    kb = await repo.get_knowledge_base_by_id(kb_id)
    if kb is None:
        raise LookupError("knowledge base not found")
    # 兼容只实现 embedding_model_id 属性的旧目录，同时遵守显式关闭的向量开关。
    if not getattr(kb, "vector_enabled", True):
        raise ValueError("vector retrieval is disabled for this knowledge base")
    return kb.embedding_model_id


async def get_query_embedding(
    kb_id: str, query_text: str, *, repo: KnowledgeBaseRepository, model_service: EmbeddingModelService,
) -> Sequence[float]:
    """使用指定文献库绑定的模型计算查询文本向量。

    共享同一向量模型与维度的多个文献库可直接复用本函数返回的查询向量，减少重复模型调用。

    Args:
        kb_id: 主文献库 ID，用于解析关联的嵌入模型。
        query_text: 待编码的学术检索查询文本。
        repo: 文献库元数据仓储。
        model_service: 嵌入模型服务。

    Returns:
        通过维度校验的查询向量序列。

    Raises:
        QueryEmbeddingDimensionError: 模型返回的向量维度与声明维度不符。
    """
    return await _embed_with_model(await _query_model_id(kb_id, repo), query_text, model_service)


async def get_query_image_embedding(
    kb_id: str, image: bytes, *, repo: KnowledgeBaseRepository, model_service: EmbeddingModelService,
) -> Sequence[float]:
    """使用指定文献库绑定的多模态嵌入模型计算查询图片向量。

    会自动按模型声明的 ``image_limits()`` 预处理图片，并以查询模式编码后校验维度。

    Args:
        kb_id: 主文献库 ID。
        image: 原始查询图片二进制字节。
        repo: 文献库元数据仓储。
        model_service: 嵌入模型服务。

    Returns:
        通过维度校验的图像查询向量序列。

    Raises:
        ValueError: 图片为空、模型不支持图像编码或模型未返回有效向量。
        QueryEmbeddingDimensionError: 模型返回的向量维度与声明维度不符。
    """
    if not image:
        raise ValueError("query image is empty")
    model_id = await _query_model_id(kb_id, repo)
    try:
        model = await model_service.get_embedding_model(model_id)
    except Exception:
        logger.exception("get_query_image_embedding: failed to get embedding model %r", model_id)
        raise
    image_model = as_image_embedder(model)
    if image_model is None:
        raise ValueError(f"embedding model {model.get_model_name()} cannot embed images")
    prepared = prepare_image(image, image_model.image_limits())
    vectors = await embed_image_query(image_model, prepared)
    if not vectors or not len(vectors[0]):
        raise ValueError("embedding model returned no vector for the query image")
    return _validate_dimension(model, vectors[0])


# ---------------------------------------------------------------------------
# 内部模型调用与维度校验辅助函数
# ---------------------------------------------------------------------------


async def _embed_with_model(
    model_id: str, query_text: str, model_service: EmbeddingModelService,
) -> Sequence[float]:
    """按模型 ID 获取嵌入模型，以查询模式编码文本并执行维度一致性校验。"""
    try:
        model = await model_service.get_embedding_model(model_id)
    except Exception:
        logger.exception("get_query_embedding: failed to get embedding model %r", model_id)
        raise

    vector = await embed_query(model, query_text)
    return _validate_dimension(model, vector)


def _validate_dimension(model: Embedder, vector: Sequence[float]) -> Sequence[float]:
    """校验非空向量长度与模型声明维度是否一致，不匹配时记录日志并抛出维度异常。"""
    actual = len(vector)
    if actual:
        expected = model.get_dimensions()
        if expected > 0 and expected != actual:
            error = QueryEmbeddingDimensionError(model.get_model_name(), expected, actual)
            logger.error("get_query_embedding: %s", error)
            raise error
    return vector
