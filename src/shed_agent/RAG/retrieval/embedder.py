"""文献检索与入库共用的文本及多模态图像向量化协议。

本模块定义向量模型适配器的统一接口契约，并通过 ``ContextVar`` 在异步任务维度
向底层提供商传递“查询编码（query）”与“文档编码（document）”模式标识，使支持
非对称检索提示词的学术嵌入模型（如 BGE、Qwen-Embedding、Jina 等）能够在不污染
核心方法签名的前提下自动切换编码指令。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextvars import ContextVar
from typing import Protocol, runtime_checkable

from .imageprep import ImageLimits, PreparedImage

# 标记当前异步调用链是否处于“检索查询向量化”模式；默认 False 表示常规文档入库编码模式。
_query_input: ContextVar[bool] = ContextVar("embedding_query_input", default=False)


# ---------------------------------------------------------------------------
# 核心向量化协议
# ---------------------------------------------------------------------------


class EmbedderPooler(Protocol):
    """支持按调用方指定模型并发执行批量文本向量化的协程池协议。"""

    async def batch_embed_with_pool(self, model: Embedder, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """使用 ``model`` 分批并发向量化，并严格按 ``texts`` 的原始顺序返回对应向量列表。"""
        ...


class Embedder(EmbedderPooler, Protocol):
    """文本向量模型统一协议。

    所有异步方法通过 asyncio 任务取消传播中断信号，并通过抛出异常向调用方报告错误。
    """

    async def embed(self, text: str) -> Sequence[float]:
        """将单条查询或文献片段编码为稠密浮点向量。"""
        ...

    async def batch_embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """批量编码多条文本，严格按输入顺序返回等长的向量序列。"""
        ...

    def get_model_name(self) -> str:
        """返回底层嵌入模型名称（用于日志诊断与维度不一致报错）。"""
        ...

    def get_dimensions(self) -> int:
        """返回模型配置的预期输出维度；返回 0 或非正值表示不作硬性维度校验。"""
        ...

    def get_model_id(self) -> str:
        """返回模型在系统配置中的唯一标识 ID。"""
        ...


@runtime_checkable
class EmbeddingPreflight(Protocol):
    """可选的本地预检能力。不得发送模型请求，配置或输入不合法时抛出 ValueError。"""

    def validate_embedding_inputs(self, texts: Iterable[str]) -> None: ...


@runtime_checkable
class ImageEmbedder(Protocol):
    """可选的多模态图像向量化扩展协议，用于论文图表跨模态语义检索与以图搜图。"""

    def accepts_images(self) -> bool:
        """声明当前模型与部署端点是否支持直接对图片字节进行向量编码。"""
        ...

    def image_limits(self) -> ImageLimits:
        """返回模型端点要求的单张图片体积上限及允许的 MIME 格式集合。"""
        ...

    async def batch_embed_images(self, images: Sequence[PreparedImage]) -> Sequence[Sequence[float]]:
        """对已完成格式与尺寸适配的图片序列执行批量向量化。"""
        ...


# ---------------------------------------------------------------------------
# 查询编码上下文辅助函数与多模态能力探测
# ---------------------------------------------------------------------------


async def embed_query(model: Embedder, text: str) -> Sequence[float]:
    """在“查询编码”上下文中对检索问句执行向量化。

    Args:
        model: 目标文本向量模型实例。
        text: 用户或主 Agent 发起的检索查询文本。

    Returns:
        生成的查询向量序列。
    """
    token = _query_input.set(True)
    try:
        return await model.embed(text)
    finally:
        _query_input.reset(token)


async def embed_image_query(model: ImageEmbedder, image: PreparedImage) -> Sequence[Sequence[float]]:
    """在“查询编码”上下文中对已预处理的查询图片执行向量化。

    Args:
        model: 支持多模态图像编码的模型实例。
        image: 经 ``prepare_image`` 校验与缩放后的图片对象。

    Returns:
        包含单张图片向量的二维序列。
    """
    token = _query_input.set(True)
    try:
        return await model.batch_embed_images([image])
    finally:
        _query_input.reset(token)


def as_image_embedder(model: Embedder) -> ImageEmbedder | None:
    """探测给定文本向量模型是否同时具备可用的图像向量化能力。

    仅当对象实现 ``ImageEmbedder`` 协议且 ``accepts_images()`` 返回真值时返回该实例，
    否则返回 ``None``。
    """
    return model if isinstance(model, ImageEmbedder) and model.accepts_images() else None


def is_embed_query() -> bool:
    """查询当前异步执行上下文是否处于检索查询编码模式。

    底层模型适配器可据此自动附加厂商要求的前缀指令（如 query/passage prompt），
    默认返回 ``False``（文档编码模式）。
    """
    return _query_input.get()
