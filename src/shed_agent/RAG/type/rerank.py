"""文献检索重排请求覆盖项、执行状态诊断信封与知识库检索选项契约。

本模块定义横跨检索内核（``RAG.retrieval``）与编排流水线（``RAG.chat_pipeline``）的
重排与诊断数据结构：
- ``RerankOptions`` / ``PipelineRerankOptions``：区分公开接口（受 200 条硬上限保护）与
  内部受信任对话配置的请求级重排参数；
- ``RerankOutcome`` / ``RerankDiagnostics`` / ``ImageRerankDiagnostics``：完整记录重排模型来源、
  主阈值与降级生效阈值、最高分、图表打分与纯图保底计数，驱动主 Agent Reflect 补搜及前端白盒面板；
- ``RetrievalResult`` / ``KnowledgeSearchOptions`` / ``ImageKnowledgeSearchOptions``：标准检索响应信封
  与单次请求级图文检索覆盖项。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from enum import StrEnum
from typing import Literal

from ..retrieval import search
from ..retrieval.imageprep import decode_query_image
from ..retrieval.retriever_config import MAX_REQUESTED_RESULTS

# 重排模型解析来源标识常量（请求显式指定 / 租户配置 / 自动探测）。
RERANK_MODEL_SOURCE_REQUEST = "request"
RERANK_MODEL_SOURCE_TENANT = "tenant"
RERANK_MODEL_SOURCE_AUTO = "auto"


# ---------------------------------------------------------------------------
# 重排选项与结果诊断信封模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class RerankOptions:
    """单次公开检索请求的重排参数覆盖项；传入空选项对象即表示启用重排。"""

    enabled: bool | None = None
    model_id: str = ""  # 留空时优先采用租户配置，其次自动探测首个可用重排模型。
    top_k: int = 0  # 0 表示沿用检索接口自身的返回结果数。
    threshold: float | None = None  # None 表示沿用租户配置；显式传入 0 或负数均合法生效。

    def __post_init__(self) -> None:
        self.validate()

    @property
    def is_enabled(self) -> bool:
        """仅当显式传入 ``enabled=False`` 时关闭重排，其余情况均视为启用。"""
        return self.enabled is not False

    def validate(self) -> None:
        """校验 ``top_k`` 非负且不超过公开上限 ``MAX_REQUESTED_RESULTS``（200）；允许以 ``None`` 安全调用。"""
        if self is None:
            return
        self._validate_nonnegative_top_k()
        if self.top_k > MAX_REQUESTED_RESULTS:
            raise ValueError(f"rerank.top_k must not exceed {MAX_REQUESTED_RESULTS}")

    def to_dict(self) -> dict[str, object]:
        """序列化为紧凑请求字典，显式保留 ``enabled=False`` 与零分阈值。"""
        result: dict[str, object] = {}
        if self.enabled is not None:
            result["enabled"] = self.enabled
        if self.model_id:
            result["model_id"] = self.model_id
        if self.top_k:
            result["top_k"] = self.top_k
        if self.threshold is not None:
            result["threshold"] = self.threshold
        return result

    def _validate_nonnegative_top_k(self) -> None:
        if self.top_k < 0:
            raise ValueError("rerank.top_k must not be negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class PipelineRerankOptions(RerankOptions):
    """内部受信任会话流水线使用的重排选项，不受公开接口 200 条 ``top_k`` 上限约束。"""

    def validate(self) -> None:
        self._validate_nonnegative_top_k()


def is_rerank_enabled(options: RerankOptions | None) -> bool:
    """安全判断可选的 ``RerankOptions`` 是否启用重排（允许传入 ``None``）。"""
    return options is not None and options.is_enabled


class RerankOutcome(StrEnum):
    """重排管线的最终执行结果状态码，供白盒面板展示与 Agent 自主补搜决策消费。"""

    OK = "ok"
    THRESHOLD_DEGRADED = "threshold_degraded"
    FALLBACK_TOP1 = "fallback_top1"
    ALL_BELOW_THRESHOLD = "all_below_threshold"
    MODEL_ERROR = "model_error"
    MODEL_UNAVAILABLE = "model_unavailable"
    NO_MODEL = "no_model"
    DISABLED = "disabled"
    NO_CANDIDATES = "no_candidates"


class _ImageRerankCounters:
    # 通过独立槽位承载多模态图像计数，同时保持 RerankDiagnostics 原有 dataclass 字段列表不被破坏。
    __slots__ = ("images_scored", "images_kept")
    images_scored: int
    images_kept: int


@dataclass(slots=True, kw_only=True)
class RerankDiagnostics(_ImageRerankCounters):
    """单次重排的结构化诊断报告，记录模型来源、阈值降级轨迹、最高模型分与候选出入规模。"""

    applied: bool = False
    outcome: RerankOutcome | Literal[""] = ""  # 空字符串表示尚未进入重排状态记录。
    model_id: str = ""
    model_source: str = ""
    threshold: float = 0.0
    effective_threshold: float = 0.0
    top_score: float = 0.0
    candidate_count: int = 0
    result_count: int = 0
    error: str = ""

    def __post_init__(self) -> None:
        if not hasattr(self, "images_scored"):
            self.images_scored = 0
        if not hasattr(self, "images_kept"):
            self.images_kept = 0

    def to_dict(self) -> dict[str, object]:
        """转换为可安全 JSON 序列化的诊断字典（非有限分值转标准文本，空可选字段与零图计数自动省略）。"""
        payload = asdict(self)
        for key in ("threshold", "effective_threshold", "top_score"):
            if not math.isfinite(payload[key]):
                payload[key] = score_text(payload[key])
        for key in ("model_id", "model_source", "error"):
            if payload[key] == "":
                del payload[key]
        for key in ("images_scored", "images_kept"):
            count = getattr(self, key)
            if count:
                payload[key] = count
            else:
                payload.pop(key, None)
        return payload


@dataclass(slots=True, kw_only=True)
class ImageRerankDiagnostics(RerankDiagnostics):
    """显式将多模态图片打分与纯图保底计数纳入 dataclass 字段的诊断子类，兼容既有调用方构造方式。"""

    images_scored: int = 0
    images_kept: int = 0


@dataclass(slots=True, kw_only=True)
class RetrievalMeta:
    """检索响应信封的元信息容器，当前承载重排诊断报告。"""

    rerank: RerankDiagnostics | None = None

    def to_dict(self) -> dict[str, object]:
        """序列化为接口响应元信息字典；未启用或无诊断时返回空字典。"""
        return {} if self.rerank is None else {"rerank": self.rerank.to_dict()}


@dataclass(slots=True, kw_only=True)
class RetrievalResult:
    """检索服务返回的完整响应信封（结果列表 + 诊断元信息），区分 ``None`` 与空列表 ``[]`` 语义。"""

    results: list[search.SearchResult | None] | None = None
    meta: RetrievalMeta = field(default_factory=RetrievalMeta)


# ---------------------------------------------------------------------------
# 知识库检索接口请求覆盖选项
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class KnowledgeSearchOptions:
    """知识库检索入口的请求级参数覆盖项；省略 ``rerank`` 时默认使用租户配置执行重排。"""

    vector_threshold: float | None = None
    keyword_threshold: float | None = None
    match_count: int = 0
    disable_keywords_match: bool = False
    disable_vector_match: bool = False
    parent_slot_aggregation: bool = False  # 开启后归属同一父块的多条子块合计仅占一个 Top-K 名额。
    rerank: RerankOptions | None = None

    def with_encoded_query_image(self, raw: str) -> ImageKnowledgeSearchOptions:
        """解码接口传输的 Base64 / Data URI 查询图片，并在保留全部检索覆盖项的前提下提升为图文选项。"""
        data, media_type = decode_query_image(raw)
        if isinstance(self, ImageKnowledgeSearchOptions):
            return replace(self, query_image=data, query_image_media_type=media_type)
        values = {item.name: getattr(self, item.name) for item in fields(KnowledgeSearchOptions)}
        return ImageKnowledgeSearchOptions(**values, query_image=data, query_image_media_type=media_type)

    @property
    def rerank_enabled(self) -> bool:
        """返回知识库检索默认语义下是否开启重排（``rerank`` 为 ``None`` 时默认开启）。"""
        return self.rerank is None or self.rerank.is_enabled


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageKnowledgeSearchOptions(KnowledgeSearchOptions):
    """携带已解码查询图片字节与 MIME 类型的多模态知识库检索覆盖项。"""

    query_image: bytes = field(default=b"", repr=False)
    query_image_media_type: str = ""


# ---------------------------------------------------------------------------
# 诊断数值格式化辅助函数
# ---------------------------------------------------------------------------


def score_text(value: float) -> str:
    """将浮点分数格式化为可观测性字段使用的规范文本（含 ``NaN`` / ``+Inf`` / ``-Inf`` 显式拼写）。"""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return str(value).removesuffix(".0")
