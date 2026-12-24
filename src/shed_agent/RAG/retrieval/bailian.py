"""阿里云百炼 Qwen3-VL 多模态图文向量化与重排异步适配器。

本模块通过 DashScope 北京地域原生异步 HTTP 接口对接 ``qwen3-vl-embedding`` 与
``qwen3-vl-rerank``，同时服务于学术文献入库编码、多模态图文召回及融合重排：
1. **独立生命周期工厂**（``open_bailian_models`` / ``BailianModels``）：共享单个
   ``httpx.AsyncClient`` 连接池，逐请求注入各自独立的向量/重排 API Key，支持脱离
   PostgreSQL 与 Elasticsearch 单独测试或联调；
2. **多模态向量适配器**（``BailianEmbedder``）：同时实现 ``Embedder``、``ImageEmbedder``
   与单模型 ``SearchModelService``；关闭多模态融合确保每个分块/图表独立成向量，仅在查询侧
   附加学术论文检索指令 ``_INSTRUCT``，入库前基于 UTF-8 字节预算执行零远程调用预检；
3. **图文重排适配器**（``BailianReranker``）：同时实现 ``Reranker``、``ImageReranker`` 与
   单模型 ``RerankModelService``；自动按 120k Token 预算分批并保留字符边界裁剪超长文档，
   返回全量候选得分交由本地复合打分与 MMR 多样性算法决策。
"""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import AsyncIterator, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..settings import BailianSettings
from .embedder import Embedder, is_embed_query
from .imageprep import ImageLimits, PreparedImage
from .knowledgebase_search import QueryEmbeddingDimensionError
from .knowledgebase_search_rerank import RankResult, RerankModel
from .knowledgebase_search_storegroup import EmbeddingModelIdentity


# ---------------------------------------------------------------------------
# 1. 生命周期入口、组合容器与脱敏异常
# ---------------------------------------------------------------------------
@asynccontextmanager
async def open_bailian_models(
    settings: BailianSettings | None = None, *, transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[BailianModels]:
    """打开共享连接池的百炼向量与重排适配器组合（逐请求独立鉴权，支持脱离存储单独使用）。"""
    config = settings if settings is not None else BailianSettings.from_env()
    async with httpx.AsyncClient(transport=transport) as client:
        yield BailianModels(BailianEmbedder(config, client), BailianReranker(config, client))


@dataclass(frozen=True, slots=True)
class BailianModels:
    """共享底层 HTTP 连接池的百炼多模态向量编码器与重排器组合容器。"""

    embedder: BailianEmbedder
    reranker: BailianReranker


class BailianAPIError(RuntimeError):
    """脱敏的百炼接口异常：仅携带 HTTP 状态、业务错误码与请求标识，绝不记录密钥、正文或图片。"""


# ---------------------------------------------------------------------------
# 2. 原生 HTTP 基类与向量/重排适配器实现
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _BailianClient:
    """DashScope 原生 HTTP 调用基类，提供统一鉴权、并发限流、禁用重定向与脱敏错误包装。"""

    settings: BailianSettings
    client: httpx.AsyncClient = field(repr=False)
    limiter: asyncio.Semaphore | None = field(default=None, repr=False, compare=False)

    def accepts_images(self) -> bool:
        """声明当前百炼 Qwen3-VL 模型原生支持图像输入。"""
        return True

    def image_limits(self) -> ImageLimits:
        """返回百炼接口允许的图像字节上限与 MIME 白名单。"""
        return _IMAGE_LIMITS

    async def _post(
        self, path: str, key: str, model: str, inputs: dict[str, Any], parameters: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            async with self.limiter or nullcontext():
                response = await self.client.post(
                    self.settings.base_url + path, headers={"Authorization": f"Bearer {key}"},
                    json={"model": model, "input": inputs, "parameters": parameters},
                    timeout=self.settings.timeout_sec, follow_redirects=False,
                )
        except httpx.TransportError as exc:
            raise BailianAPIError(f"Bailian {model} transport failed ({type(exc).__name__})") from None
        try:
            body = response.json()
        except ValueError:
            raise BailianAPIError(f"Bailian {model} HTTP {response.status_code} invalid JSON") from None
        if not isinstance(body, dict):
            raise BailianAPIError(f"Bailian {model} invalid response")
        if not response.is_success or body.get("code") or not isinstance(body.get("output"), dict):
            raise _api_error(model, response.status_code, body)
        return body["output"]


class BailianEmbedder(_BailianClient):
    """百炼多模态向量编码器：同时实现 ``Embedder``、``ImageEmbedder`` 与单模型 ``SearchModelService``。"""

    def get_model_name(self) -> str:
        return self.settings.embedding_model

    def get_model_id(self) -> str:
        return self.settings.embedding_model

    def get_dimensions(self) -> int:
        return self.settings.embedding_dimensions

    async def get_model_by_id(self, model_id: str) -> EmbeddingModelIdentity | None:
        if model_id != self.get_model_id():
            return None
        return EmbeddingModelIdentity(self.get_model_name(), self.settings.base_url, self.get_dimensions())

    async def get_embedding_model(self, model_id: str) -> BailianEmbedder:
        if model_id != self.get_model_id():
            raise LookupError(f"expected embedding_model_id={self.get_model_id()}")
        return self

    def validate_embedding_inputs(self, texts: Iterable[str]) -> None:
        """入库预检与直接编码共用的本地预算检查，支持逐窗口流式校验整篇文献的实际索引文本。"""
        self._require_key()
        for text in texts:
            _validate_text(text, "embedding text", _EMBED_TEXT_TOKENS)

    async def embed(self, text: str) -> list[float]:
        """编码单条文本并返回稠密向量。"""
        return (await self.batch_embed([text]))[0]

    async def batch_embed(self, texts: Sequence[str]) -> list[list[float]]:
        """按 20 条上限分批编码文本序列，执行维度、有限浮点数与非零向量强校验。"""
        if not texts:
            return []
        self.validate_embedding_inputs(texts)
        vectors = []
        for start in range(0, len(texts), _EMBED_TEXT_BATCH):
            contents = [{"text": t} for t in texts[start:start + _EMBED_TEXT_BATCH]]
            vectors.extend(await self._embed(contents))
        return vectors

    async def batch_embed_with_pool(self, model: Embedder, texts: Sequence[str]) -> list[Sequence[float]]:
        """按 4 路并发窗口批量编码，等待本轮全部协程退出后再上抛异常，防止重试与在途请求交叠。"""
        if not texts:
            return []
        self.validate_embedding_inputs(texts)
        vectors = []
        window = _CONCURRENCY * _EMBED_TEXT_BATCH
        for start in range(0, len(texts), window):
            batches = await asyncio.gather(*(
                model.batch_embed(texts[i:i + _EMBED_TEXT_BATCH])
                for i in range(start, min(start + window, len(texts)), _EMBED_TEXT_BATCH)
            ), return_exceptions=True)
            for batch in batches:
                if isinstance(batch, BaseException):
                    raise batch
                vectors.extend(batch)
        return vectors

    async def batch_embed_images(self, images: Sequence[PreparedImage]) -> list[list[float]]:
        """按条数与原图总字节双上限分批编码论文图表，返回与输入等长的稠密图像向量列表。"""
        vectors = []
        for contents in _image_batches(images, _EMBED_IMAGE_BATCH):
            vectors.extend(await self._embed(contents))
        return vectors

    def _require_key(self) -> str:
        if not self.settings.embedding_api_key:
            raise ValueError("EMBEDDING_API_KEY is not configured")
        return self.settings.embedding_api_key

    async def _embed(self, contents: list[dict[str, str]]) -> list[list[float]]:
        """执行单次 DashScope 多模态向量请求并校验返回下标、维度与数值合法性。"""
        # 关闭融合，确保每个分块或图表各自产生一个向量。仅查询侧附加检索任务说明。
        parameters: dict[str, Any] = {"dimension": self.get_dimensions(), "enable_fusion": False}
        if is_embed_query():
            parameters["instruct"] = _INSTRUCT
        output = await self._post(
            _EMBED_PATH, self._require_key(), self.get_model_name(), {"contents": contents}, parameters,
        )
        vectors = []
        for row in _ordered_rows(output.get("embeddings"), len(contents)):
            vector = row.get("embedding")
            if not isinstance(vector, list):
                raise BailianAPIError("Bailian response missing a dense vector")
            if len(vector) != self.get_dimensions():
                raise QueryEmbeddingDimensionError(self.get_model_name(), self.get_dimensions(), len(vector))
            if not all(type(x) in (int, float) and math.isfinite(x) for x in vector) or not any(vector):
                raise BailianAPIError("Bailian returned an invalid or zero vector")
            vectors.append(vector)
        return vectors


class BailianReranker(_BailianClient):
    """百炼多模态重排器：同时实现 ``Reranker``、``ImageReranker`` 与单模型 ``RerankModelService``。"""

    def get_model_name(self) -> str:
        return self.settings.rerank_model

    def get_model_id(self) -> str:
        return self.settings.rerank_model

    @property
    def configured(self) -> bool:
        """指示是否已配置有效的 ``RERANK_API_KEY``。"""
        return bool(self.settings.rerank_api_key)

    async def get_model_by_id(self, model_id: str) -> RerankModel | None:
        if model_id != self.get_model_id():
            return None
        return RerankModel(id=model_id, active=self.configured, is_default=True,
                           default_for=("Rerank",), capabilities=("text", "image"))

    async def list_models(self) -> list[RerankModel]:
        model = await self.get_model_by_id(self.get_model_id())
        return [model] if model is not None and model.active else []

    async def get_rerank_model(self, model_id: str) -> BailianReranker:
        if model_id != self.get_model_id():
            raise LookupError(f"expected rerank_model_id={self.get_model_id()}")
        self._require_key()
        return self

    def max_passage_runes(self, query: str) -> int:
        """返回 ``0`` 禁用通用层字符截断，统一交由 ``_fit_document`` 按 UTF-8 字节预算安全裁剪。"""
        # 通用层按字符裁剪会误判中英文混排。改由 _fit_document 统一处理直调与流水线请求。
        return 0

    async def rerank(self, query: str, documents: Sequence[str]) -> list[RankResult]:
        """对候选文本列表执行按预算分批的跨编码重排，按相关性降序返回全量打分结果。"""
        return await self._rank(query, _rerank_batches(query, documents))

    async def rerank_images(self, query: str, images: Sequence[PreparedImage]) -> list[RankResult]:
        """对候选论文图表执行按条数（上限 40）与 Token 预算双约束的分批重排。"""
        # 图像文档每批最多 40 张，同时预留每张最多 8000 token 及重复的查询预算。
        per_image = _RERANK_ITEM_TOKENS + len(query.encode()) + _PROMPT_RESERVE
        size = min(40, max(1, _RERANK_REQUEST_TOKENS // per_image))
        return await self._rank(query, _image_batches(images, size))

    def _require_key(self) -> str:
        if not self.settings.rerank_api_key:
            raise ValueError("RERANK_API_KEY is not configured")
        return self.settings.rerank_api_key

    async def _rank(self, query: str, batches: Iterator[list[dict[str, str]]]) -> list[RankResult]:
        """逐批调用 DashScope 重排接口、合并原始下标并按 ``relevance_score`` 降序返回。"""
        _validate_text(query, "rerank query", _RERANK_QUERY_TOKENS)
        question = {"text": query}
        results = []
        for documents in batches:
            # 保留全部分数，最终 Top-K 由本地复合打分和 MMR 决定。
            output = await self._post(
                _RERANK_PATH, self._require_key(), self.get_model_name(),
                {"query": question, "documents": documents},
                {"return_documents": False, "top_n": len(documents), "instruct": _INSTRUCT},
            )
            offset = len(results)
            for row in _ordered_rows(output.get("results"), len(documents)):
                score = row.get("relevance_score")
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise BailianAPIError("Bailian returned an invalid relevance_score")
                results.append(RankResult(index=offset + row["index"], relevance_score=float(score)))
        return sorted(results, key=lambda result: result.relevance_score, reverse=True)


# ---------------------------------------------------------------------------
# 3. 内部批处理、保守预算校验、结果排序与脱敏错误构造辅助
# ---------------------------------------------------------------------------
def _rerank_batches(query: str, documents: Sequence[str]) -> Iterator[list[dict[str, str]]]:
    """按单批 100 条与 120k 保守 UTF-8 字节总预算将候选文本拆分为重排批次。"""
    # 文本每批至多 100 条，查询按文档重复计费。以 UTF-8 字节数保守估算 120k token 总预算。
    query_budget = len(query.encode()) + _PROMPT_RESERVE
    batch = []
    total = 0
    for text in documents:
        passage, document_budget = _fit_document(text)
        size = query_budget + document_budget
        if batch and (len(batch) == 100 or total + size > _RERANK_REQUEST_TOKENS):
            yield batch
            batch, total = [], 0
        batch.append({"text": passage})
        total += size
    if batch:
        yield batch


def _image_batches(images: Sequence[PreparedImage], size: int) -> Iterator[list[dict[str, str]]]:
    """按张数上限与原图总字节上限切分图像编码/重排批次，防止批量 Base64 膨胀打爆内存或请求体。"""
    # 单独限制原图总字节，防止批量 Base64 编码大图时内存和 HTTP 请求体过大。
    batch = []
    total = 0
    for image in images:
        if not image.data or not _IMAGE_LIMITS.accepts(image.mime_type) or not _IMAGE_LIMITS.fits(len(image.data)):
            raise ValueError("invalid image for Bailian, use prepare_image with the model's image_limits")
        if len(batch) == size or total + len(image.data) > _IMAGE_LIMITS.max_bytes:
            yield batch
            batch, total = [], 0
        batch.append({"image": image.data_uri()})
        total += len(image.data)
    if batch:
        yield batch


def _ordered_rows(rows: Any, count: int) -> list[dict[str, Any]]:
    """按响应项 ``index`` 重排结果数组，强制保证每个输入下标恰好出现一次。"""
    if not isinstance(rows, list) or len(rows) != count:
        raise BailianAPIError(f"Bailian expected {count} results, got an incomplete or invalid response")
    indexed = {}
    for row in rows:
        index = row.get("index") if isinstance(row, dict) else None
        if type(index) is not int or not 0 <= index < count or index in indexed:
            raise BailianAPIError("Bailian returned a missing, invalid or duplicate index")
        indexed[index] = row
    return [indexed[i] for i in range(count)]


def _validate_text(value: str, kind: str, budget: int) -> None:
    """以 UTF-8 字节数作为 Qwen 字节级 BPE Token 的保守上界进行离线非空与长度校验。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Bailian requires nonempty text")
    if len(value) > budget or (4 * len(value) > budget and len(value.encode("utf-8")) > budget):
        raise ValueError(f"Bailian {kind} exceeds the conservative {budget} UTF-8 byte budget")


def _fit_document(text: str) -> tuple[str, int]:
    """仅裁剪发往重排模型的文本副本至单条预算上限，严格保持 UTF-8 字符边界与原始候选下标。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Bailian requires nonempty text")
    limit = _RERANK_ITEM_TOKENS
    if len(text) <= limit and (size := len(text.encode("utf-8"))) <= limit:
        return text, size
    # 先去掉超长文档的前导空白，避免裁剪后变成空输入。末尾不足一个字符的字节仍计入预算。
    prefix = text.lstrip()[:limit].encode("utf-8")[:limit]
    return prefix.decode("utf-8", errors="ignore"), len(prefix)


def _api_error(model: str, status: int, body: dict[str, Any]) -> BailianAPIError:
    """仅提取符合安全字符白名单且不以 ``sk-`` 开头的 ``code`` 与 ``request_id`` 拼装异常消息。"""
    details = []
    for name in ("code", "request_id"):
        value = body.get(name)
        if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", value) and not value.startswith("sk-"):
            details.append(f"{name}={value}")
    return BailianAPIError(f"Bailian {model} HTTP {status} {' '.join(details)}".rstrip())


# ---------------------------------------------------------------------------
# 4. 内部接口路径、学术检索任务指令与 Token/并发预算常量
# ---------------------------------------------------------------------------
_EMBED_PATH = "/services/embeddings/multimodal-embedding/multimodal-embedding"
_RERANK_PATH = "/services/rerank/text-rerank/text-rerank"
_INSTRUCT = "Retrieve passages and figures from research papers that provide evidence to answer the query."
_IMAGE_LIMITS = ImageLimits(max_bytes=10_000_000, mime_types=("image/jpeg", "image/png", "image/webp", "image/bmp"))
_EMBED_TEXT_BATCH = 20
_EMBED_IMAGE_BATCH = 10
_EMBED_TEXT_TOKENS = 32_000
_CONCURRENCY = 4
_RERANK_REQUEST_TOKENS = 120_000
_RERANK_ITEM_TOKENS = 8_000
# 百炼参数说明对 query 单独规定了 4,000 Token 上限。
_RERANK_QUERY_TOKENS = 4_000
_PROMPT_RESERVE = 128
