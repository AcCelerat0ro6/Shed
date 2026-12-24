"""文献多模态检索的重排核心管线、三级阈值降级、复合打分与 MMR 多样性去重。

本模块是 RAG 检索重排阶段的核心引擎，承接混合召回或流水线搜索产出的候选证据列表，
按统一策略完成精排与多样性筛选，同时输出结构化 ``RerankDiagnostics`` 供主 Agent 自主
判断是否需要换词补搜（Reflect）：
1. 候选截断与段落构建：优先保留图谱命中并按召回分截断至 ``max_candidates``，随后经
   ``enriched_passage`` / ``model_passage`` 与模型字符上限截断构造送入重排器的文本；
2. 多模态协同打分：通过 ``score_candidates`` 优先以原图打分 ``image_vector`` 候选，其余走文本重排；
3. 三级阈值降级：主阈值 -> 若主阈值 > 0.3 则按 0.7 倍降级（底线 0.3） -> Top-1 兜底
   （>= ``fallback_min_score``） -> 全部低于阈值（``ALL_BELOW_THRESHOLD``）；
4. 复合打分与倒排加速 MMR：按 ``0.6 * model + 0.3 * base + 0.1 * source_weight`` 融合重排分与
   召回分，再通过倒排索引加速的 Jaccard MMR 去重输出多样化 Top-K，最后追加纯图保底命中。
"""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from itertools import accumulate
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..type.rerank import (
    RERANK_MODEL_SOURCE_AUTO, RERANK_MODEL_SOURCE_REQUEST, RERANK_MODEL_SOURCE_TENANT,
    ImageRerankDiagnostics, RerankDiagnostics, RerankOutcome, score_text,
)
from .image_rerank import (
    KEPT_BY_IMAGE_VECTOR, METADATA_KEPT_BY, ImageLoader, kept_images, score_candidates, summarize_selection,
)
from .imageprep import ImageLimits, PreparedImage
from .rerank_passage import enriched_passage, model_passage, tokenize_simple
from .retrieval_trace import LogTracer, RetrieveTracer
from .retriever import JsonValue, MatchType
from .search import SearchResult

if TYPE_CHECKING:
    from .knowledgebase_search_storegroup import SearchKnowledgeBase

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 重排超参常量与元数据键
# ---------------------------------------------------------------------------

# 常规场景下 Top-1 兜底降级允许接受的最低模型相关性分值。
DEFAULT_FALLBACK_MIN_SCORE = 0.15
# 单次送入重排模型的默认最大候选条数上限。
DEFAULT_MAX_CANDIDATES = 200
# MMR 最大边际相关性平衡系数（0.7 偏向相关性，0.3 惩罚词项冗余）。
DEFAULT_MMR_LAMBDA = 0.7
# 写入结果 metadata 的加权前复合分数键名，供 FAQ 提权并列时恢复原始相关度排序。
COMPOSITE_SCORE_KEY = "composite_score"

# 二级阈值降级的下限底线与衰减因子。
_DEGRADE_FLOOR = 0.3
_DEGRADE_FACTOR = 0.7
# 兼容大小写两种模型记录拼写（部分既有 Shed 模型配置使用小写 "rerank"）。
_RERANK_TYPES = {"Rerank", "rerank"}


# ---------------------------------------------------------------------------
# 重排运行选项、结果信封与核心公开入口
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class RerankRunOptions:
    """单次重排运行的控制选项（各字段零值表示由调用方或服务层按需显式注入）。"""

    threshold: float = 0.0
    top_k: int = 0
    fallback_min_score: float = 0.0
    max_candidates: int = 0
    faq_score_boost: float = 0.0
    load_image: ImageLoader | None = None
    image_keep_score: float = 0.0


@dataclass(slots=True)
class RerankResult:
    """重排管线完整输出，除最终入选列表外还保留中间段落、打分及下标映射以便追踪和二次处理。

    不变量：``indices[i]`` 始终精确对应 ``results[i]`` 在原始未过滤输入列表中的位置下标。
    """

    results: list[SearchResult]
    indices: list[int]
    diagnostics: RerankDiagnostics
    candidates: list[SearchResult] = field(default_factory=list)
    passages: list[str] = field(default_factory=list)
    model_scores: list[RankResult] = field(default_factory=list)
    scored: list[SearchResult] = field(default_factory=list)


async def rerank(
    model: Reranker, query: str, results: list[SearchResult], options: RerankRunOptions | None = None, *,
    suppressed_questions: Set[str] = frozenset(),
    diagnostics: RerankDiagnostics | None = None,
    tracer: RetrieveTracer | None = None,
) -> RerankResult:
    """执行完整的多模态重排、三级阈值降级、复合打分、MMR 去重与纯图保底管线。

    本函数不原地修改输入的 ``results`` 元素，并在 ``finally`` 中统一将选型分布、
    阈值降级结果与图表决策样本写入 ``diagnostics`` 及追踪 Span。

    Args:
        model: 实现 ``Reranker``（可选同时实现 ``ImageReranker`` / ``PassageLimiter``）的模型实例。
        query: 学术检索查询文本。
        results: 上游召回并水合后的候选结果列表（允许稀疏列表含 ``None``）。
        options: 重排阈值、Top-K、候选上限、纯图保底分等运行参数。
        suppressed_questions: 关闭了派生问题生成的知识库 ID 集合，避免将旧派生问题拼入重排文本。
        diagnostics: 可选外部诊断对象，供调用方回读状态与错误详情。
        tracer: 可选可观测性追踪器，默认使用 ``LogTracer``。

    Returns:
        包含重排后证据、原下标映射、模型原始分与诊断信息的 ``RerankResult``。
    """
    if options is None:
        options = RerankRunOptions()
    if diagnostics is None:
        diagnostics = ImageRerankDiagnostics()
    diagnostics.threshold = diagnostics.effective_threshold = options.threshold
    diagnostics.applied = False
    diagnostics.top_score = 0.0
    diagnostics.error = ""
    result = RerankResult([], [], diagnostics)
    candidate_indices: list[int] = []
    enriched: list[str] = []
    passing: list[RankResult] = []
    scored_as_image: set[int] = set()
    images_kept = 0
    if tracer is None:
        tracer = LogTracer()
    span = tracer.start_span("diagnostics.rerank.selection", {}, {"observation_kind": "diagnostic", "sample_scope": "image_vectors"})
    error: BaseException | None = None
    try:
        keep = _top_by_score(results, options.max_candidates)
        for index, row in enumerate(results):
            if row is None or (keep is not None and index not in keep):
                continue
            body = enriched_passage(row, row.knowledge_base_id in suppressed_questions)
            passage = model_passage(row, body)
            if passage.strip():
                result.candidates.append(row)
                candidate_indices.append(index)
                result.passages.append(passage)
                enriched.append(body)
        diagnostics.candidate_count = len(result.candidates)
        if not result.candidates:
            diagnostics.outcome = RerankOutcome.NO_CANDIDATES
            return result
        _fit_passages(result.passages, max_passage_runes(model, query))
        try:
            scores, scored_as_image = await score_candidates(
                model, query, result.candidates, result.passages, options.load_image,
            )
        except Exception as exc:
            error = exc
            logger.warning("rerank model call failed, keeping retrieval order", exc_info=True)
            diagnostics.error = str(exc)
            diagnostics.outcome = RerankOutcome.MODEL_ERROR
            result.results = results
            result.indices = list(range(len(results)))
            return result

        result.model_scores = [score for score in scores if 0 <= score.index < len(result.candidates)]
        diagnostics.applied = True
        best = _best_score(result.model_scores)
        if best is not None:
            diagnostics.top_score = best.relevance_score
        passing, diagnostics.outcome, diagnostics.effective_threshold = _apply_threshold(
            result.model_scores, options,
        )
        scored = [
            (_scored_copy(result.candidates[score.index], score.relevance_score, options.faq_score_boost), score.index)
            for score in passing
        ]
        # 提权后的 FAQ 条目可能同时触及 1.0 封顶；使用提权前复合分数保持其原始相关性偏序。
        scored.sort(key=lambda item: (item[0].score, pre_boost_score(item[0])), reverse=True)
        result.scored = [row for row, _ in scored]
        if options.top_k > 0:
            picks = select_mmr(
                result.scored, min(options.top_k, len(scored)), passages=[enriched[index] for _, index in scored],
            )
        else:
            picks = range(len(scored))
        for pick in picks:
            row, index = scored[pick]
            result.results.append(row)
            result.indices.append(candidate_indices[index])
        for index, score in kept_images(
            result.candidates, result.model_scores, passing, scored_as_image, options.image_keep_score,
        ):
            row = result.candidates[index]
            if score is not None:
                row = _scored_copy(row, score.relevance_score, options.faq_score_boost)
            result.results.append(replace(row, metadata={**(row.metadata or {}), METADATA_KEPT_BY: KEPT_BY_IMAGE_VECTOR}))
            result.indices.append(candidate_indices[index])
            images_kept += 1
        logger.info("rerank: %d candidates -> %d results, outcome=%s threshold=%.3f effective=%.3f top=%.4f",
                    len(result.candidates), len(result.results), diagnostics.outcome, options.threshold,
                    diagnostics.effective_threshold, diagnostics.top_score)
        return result
    except BaseException as exc:
        error = exc
        raise
    finally:
        diagnostics.result_count = len(result.results)
        diagnostics.images_scored = len(scored_as_image)
        diagnostics.images_kept = images_kept
        summary = {
            **diagnostics.to_dict(), "input_count": len(results), "output_count": len(result.results),
            "top_k": options.top_k,
            "threshold": score_text(diagnostics.threshold),
            "effective_threshold": score_text(diagnostics.effective_threshold),
            "fallback_min_score": score_text(options.fallback_min_score),
            "top_model_score": score_text(diagnostics.top_score),
            "max_candidates": options.max_candidates,
            "image_keep_score": score_text(options.image_keep_score),
            "images_scored": len(scored_as_image), "images_kept_by_vector": images_kept,
            **summarize_selection(results, candidate_indices, result.model_scores, passing,
                                  result.results, result.indices, scored_as_image,
                                  diagnostics.outcome == RerankOutcome.MODEL_ERROR),
            "input_chunk_types": dict(Counter(row.chunk_type for row in results if row is not None)),
            "candidate_chunk_types": dict(Counter(row.chunk_type for row in result.candidates)),
            "output_chunk_types": dict(Counter(row.chunk_type for row in result.results if row is not None)),
        }
        span.finish(summary, error)
        logger.info("rerank selection: %s", summary)


async def rerank_with_indices(
    model: Reranker, query: str, results: list[SearchResult], *, suppressed_questions: set[str], top_k: int,
    diagnostics: RerankDiagnostics, tracer: RetrieveTracer, max_candidates: int = DEFAULT_MAX_CANDIDATES,
    minimum_fallback_score: float = DEFAULT_FALLBACK_MIN_SCORE,
    load_image: ImageLoader | None = None, image_keep_score: float = 0.0, faq_score_boost: float = 0.0,
) -> RerankResult:
    """以展开关键字参数形式调用 ``rerank`` 并返回带原下标映射的完整 ``RerankResult``。"""
    options = RerankRunOptions(
        threshold=diagnostics.threshold, top_k=top_k, fallback_min_score=minimum_fallback_score,
        max_candidates=max_candidates, faq_score_boost=faq_score_boost, load_image=load_image,
        image_keep_score=image_keep_score,
    )
    return await rerank(model, query, results, options, suppressed_questions=suppressed_questions,
                        diagnostics=diagnostics, tracer=tracer)


async def rerank_text(
    model: Reranker, query: str, results: list[SearchResult], *, suppressed_questions: set[str], top_k: int,
    diagnostics: RerankDiagnostics, tracer: RetrieveTracer, max_candidates: int = DEFAULT_MAX_CANDIDATES,
    minimum_fallback_score: float = DEFAULT_FALLBACK_MIN_SCORE,
    load_image: ImageLoader | None = None, image_keep_score: float = 0.0, faq_score_boost: float = 0.0,
) -> list[SearchResult]:
    """面向既有检索调用方的便捷包装函数，仅返回最终重排后的 ``SearchResult`` 列表。"""
    result = await rerank_with_indices(model, query, results, suppressed_questions=suppressed_questions, top_k=top_k,
                                       diagnostics=diagnostics, tracer=tracer, max_candidates=max_candidates,
                                       minimum_fallback_score=minimum_fallback_score, load_image=load_image,
                                       image_keep_score=image_keep_score, faq_score_boost=faq_score_boost)
    return result.results


def select_mmr(
    results: Sequence[SearchResult], top_k: int, lambda_: float = DEFAULT_MMR_LAMBDA, *,
    passages: Sequence[str] | None = None, suppressed_questions: Set[str] = frozenset(),
) -> list[int]:
    """使用倒排索引加速的 Maximal Marginal Relevance（MMR）多样性重选算法。

    在候选相关性得分与已选集合最大 Jaccard 词项冗余度之间权衡：
    ``mmr(i) = lambda_ * score(i) - (1 - lambda_) * max_{j in S} Jaccard(tokens(i), tokens(j))``。
    同分时严格保留输入先后顺序，返回按 MMR 入选顺序排列的候选下标列表。
    """
    if top_k <= 0 or not results:
        return []
    if top_k == 1:
        return [max(range(len(results)), key=lambda i: lambda_ * results[i].score)]
    if passages is None:
        passages = [enriched_passage(row, row.knowledge_base_id in suppressed_questions) for row in results]
    tokens, offsets, postings = _build_mmr_postings(passages)
    remaining = list(range(len(results)))
    max_redundancy = [0.0] * len(results)
    intersections = [0] * len(results)
    taken = [False] * len(results)
    selected = []
    touched = []
    while remaining and len(selected) < top_k:
        position, best_score = 0, -math.inf
        for pos, index in enumerate(remaining):
            mmr = lambda_ * results[index].score - (1.0 - lambda_) * max_redundancy[index]
            if mmr > best_score:
                position, best_score = pos, mmr
        chosen = remaining.pop(position)
        selected.append(chosen)
        taken[chosen] = True
        if not remaining or len(selected) == top_k:
            break
        touched.clear()
        for term in tokens[chosen]:
            for offset in range(offsets[term], offsets[term + 1]):
                candidate = postings[offset]
                if not taken[candidate]:
                    if intersections[candidate] == 0:
                        touched.append(candidate)
                    intersections[candidate] += 1
        for candidate in touched:
            intersection = intersections[candidate]
            union = len(tokens[candidate]) + len(tokens[chosen]) - intersection
            max_redundancy[candidate] = max(max_redundancy[candidate], intersection / union)
            intersections[candidate] = 0
    return selected


async def resolve_rerank_model(
    models: RerankModelService | None, requested: str, configured: str,
) -> tuple[str, str]:
    """按优先级解析本次检索应使用的重排模型 ID 及其来源标识。

    解析顺序：
        1. 请求显式指定的 ``requested``（严格校验存在、启用且类型为 Rerank）；
        2. 租户/文献库级配置的 ``configured``；
        3. 自动探测可用列表（优先 ``default_for`` 含 Rerank -> 其次 ``is_default`` -> 首个可用模型）。

    Returns:
        二元组 ``(model_id, model_source)``；无可用模型时返回 ``("", "")``。
    """
    if requested:
        try:
            model = await models.get_model_by_id(requested) if models is not None else None
        except Exception as error:
            raise ValueError(f"rerank model {requested!r} not found or not active") from error
        if model is None or not model.active:
            raise ValueError(f"rerank model {requested!r} not found or not active")
        if model.type not in _RERANK_TYPES:
            raise ValueError(f"model {requested!r} is a {model.type} model, not a rerank model")
        return model.id, RERANK_MODEL_SOURCE_REQUEST
    if configured:
        return configured, RERANK_MODEL_SOURCE_TENANT  # 沿用既有诊断字段值以标识配置来源。
    if models is None:
        return "", ""
    try:
        available = await models.list_models()
    except Exception:
        logger.warning("rerank model auto-detection failed", exc_info=True)
        return "", ""
    first = deployment_default = None
    for model in available:
        if model is None or not model.active or model.type not in _RERANK_TYPES:
            continue
        if _RERANK_TYPES.intersection(model.default_for):
            return model.id, RERANK_MODEL_SOURCE_AUTO
        if deployment_default is None and model.is_default:
            deployment_default = model
        if first is None:
            first = model
    selected = deployment_default or first
    return (selected.id, RERANK_MODEL_SOURCE_AUTO) if selected else ("", "")


def composite_score(row: SearchResult, model_score: float, base_score: float) -> float:
    """计算重排后复合得分：``0.6 * model_score + 0.3 * base_score + 0.1 * source_weight`` 并截断至 ``[0, 1]``。

    本地文献库来源权重为 ``1.0``，联网检索来源权重为 ``0.95``；图谱召回命中因无向量召回底分，
    以 ``model_score`` 替代 ``base_score`` 参与加权。
    """
    source_weight = 0.95 if row.knowledge_source.lower() == "web_search" else 1.0
    if row.match_type == MatchType.GRAPH:
        base_score = model_score
    return min(max(0.6 * model_score + 0.3 * base_score + 0.1 * source_weight, 0.0), 1.0)


def pre_boost_score(row: SearchResult | None) -> float:
    """读取记录在元数据中的提权前复合分数（若无或解析失败则回退至 ``row.score``）。"""
    if row is None:
        return 0.0
    raw_score = (row.metadata or {}).get(COMPOSITE_SCORE_KEY)
    if raw_score is not None:
        try:
            return float(raw_score)
        except ValueError:
            pass
    return row.score


def fallback_min_score(explicit_scope: bool) -> float:
    """根据用户是否显式指定文献/知识库范围返回 Top-1 兜底最低分。

    当用户显式限定了目标论文（``explicit_scope=True``）时返回 ``-inf``，确保至少能回传
    该范围内相关度最高的候选片段供主 Agent 核验；全库检索时保持 ``DEFAULT_FALLBACK_MIN_SCORE``。
    """
    return -math.inf if explicit_scope else DEFAULT_FALLBACK_MIN_SCORE


def max_passage_runes(model: Reranker, query: str) -> int:
    """查询模型对单条段落的最大字符数限制；未实现 ``PassageLimiter`` 时返回 0（不截断）。"""
    return model.max_passage_runes(query) if isinstance(model, PassageLimiter) else 0


def search_result_knowledge_base_ids(results: Sequence[SearchResult | None]) -> tuple[str, ...]:
    """提取候选检索结果中去重且保持首次出现顺序的非空知识库 ID 元组。"""
    return tuple(dict.fromkeys(row.knowledge_base_id for row in results if row is not None and row.knowledge_base_id))


def question_generation_off_ids(kbs: Sequence[SearchKnowledgeBase | None]) -> set[str]:
    """筛选关闭了离线问题生成开关的非 FAQ 文档型知识库 ID 集合，用于重排时屏蔽旧派生问题。"""
    return {
        kb.id for kb in kbs
        if kb is not None and kb.id and kb.knowledge_base_type != "faq" and not kb.question_generation_enabled
    }


# ---------------------------------------------------------------------------
# 重排模型协议、抽象基类、配置与响应线缆模型
# ---------------------------------------------------------------------------


@runtime_checkable
class RerankerIdentity(Protocol):
    """重排模型身份标识能力协议，用于诊断面板与日志上报当前使用的模型。"""

    def get_model_name(self) -> str:
        """返回底层重排模型名称。"""
        ...

    def get_model_id(self) -> str:
        """返回重排模型配置 ID。"""
        ...


@runtime_checkable
class Reranker(RerankerIdentity, Protocol):
    """文本重排模型统一协议：按查询对一批段落相关性打分并返回带输入下标的得分序列。"""

    async def rerank(self, query: str, documents: Sequence[str]) -> Sequence[RankResult]:
        """计算 ``documents`` 相对 ``query`` 的相关性得分。"""
        ...


@runtime_checkable
class PassageLimiter(Protocol):
    """可选的段落长度预算协议，允许具体模型依据上下文窗口动态声明单条段落最大字符数。"""

    def max_passage_runes(self, query: str) -> int:
        """返回在给定查询下允许送入模型的单条段落最大 Unicode 字符数（0 表示不限）。"""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class RerankerConfig:
    """宿主构造外部重排模型客户端时使用的提供商连接与认证配置（敏感凭据默认不出现在 repr 中）。"""

    api_key: str = field(default="", repr=False)
    base_url: str = ""
    model_name: str = ""
    source: str = ""
    model_id: str = ""
    provider: str = ""
    spec: Mapping[str, JsonValue] | None = None
    extra_config: Mapping[str, str] | None = field(default=None, repr=False)
    custom_headers: Mapping[str, str] | None = field(default=None, repr=False)
    app_id: str = ""
    app_secret: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class RerankModel:
    """模型注册表中单个重排模型条目的元数据记录，用于模型路由与自动探测。"""

    id: str
    type: str = "Rerank"
    active: bool = True
    is_default: bool = False
    default_for: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()


class RerankModelService(Protocol):
    """重排模型目录查询与实例化服务协议。"""

    async def get_model_by_id(self, model_id: str) -> RerankModel | None:
        """按模型 ID 查询重排模型元数据记录。"""
        ...

    async def list_models(self) -> Sequence[RerankModel]:
        """列举当前租户/部署下可见的模型记录列表。"""
        ...

    async def get_rerank_model(self, model_id: str) -> Reranker:
        """按模型 ID 获取或初始化可执行的 ``Reranker`` 实例。"""
        ...


class AbstractReranker(ABC):
    """重排模型抽象基类，供具体云端或本地 Cross-Encoder 模型适配器继承实现。"""

    @abstractmethod
    async def rerank(self, query: str, documents: Sequence[str]) -> Sequence[RankResult]:
        """根据文档段落与检索查询的相关性打分并返回对应输入下标的 ``RankResult`` 序列。"""

    @abstractmethod
    def get_model_name(self) -> str:
        """返回模型名称。"""

    @abstractmethod
    def get_model_id(self) -> str:
        """返回模型唯一标识 ID。"""

    def max_passage_runes(self, query: str) -> int:
        """返回单条段落的最大字符数限制（对应 ``PassageLimiter``）；返回 0 表示不限制。"""
        return 0


class AbstractImageReranker(AbstractReranker, ABC):
    """支持直接对论文图表原图打分的多模态重排模型抽象基类。"""

    @abstractmethod
    def accepts_images(self) -> bool:
        """返回当前模型与端点是否支持直接对图片文档打分。"""

    @abstractmethod
    def image_limits(self) -> ImageLimits:
        """返回厂商规定的单张图片格式与尺寸限制。"""

    @abstractmethod
    async def rerank_images(self, query: str, images: Sequence[PreparedImage]) -> Sequence[RankResult]:
        """以与文本重排一致的分数量纲对图片候选打分，返回对应 ``images`` 下标的打分结果。"""


class AbstractRerankModelService(ABC):
    """重排模型管理服务抽象基类，定义元数据查询与模型工厂契约而不绑定具体实现。"""

    @abstractmethod
    async def get_model_by_id(self, model_id: str) -> RerankModel | None:
        """按模型 ID 查询重排模型元数据。"""

    @abstractmethod
    async def list_models(self) -> Sequence[RerankModel]:
        """列出当前可用的模型元数据。"""

    @abstractmethod
    async def get_rerank_model(self, model_id: str) -> Reranker:
        """按模型 ID 获取并初始化对应的重排模型实例。"""


@dataclass(frozen=True, slots=True)
class RankDocument:
    """重排 API 响应中回显的单条文档正文对象。"""

    text: str = ""

    @classmethod
    def from_wire(cls, value: JsonValue) -> RankDocument:
        """从反序列化后的 JSON 值（字符串、对象或 ``None``）兼容构造 ``RankDocument``。"""
        if isinstance(value, str):
            return cls(text=value)
        text = _wire_object(value, "document").get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError("document.text must be a string")
        return cls(text=text or "")

    @classmethod
    def from_json(cls, data: str | bytes | bytearray) -> RankDocument:
        """从原始 JSON 文本或字节流解析 ``RankDocument``。"""
        return cls.from_wire(_decode_rerank_json(data))


@dataclass(frozen=True, slots=True)
class RankResult:
    """重排模型返回的单条打分项，通过 ``index`` 关联至本次请求传入的候选列表位置。"""

    index: int
    relevance_score: float
    document: RankDocument = field(default_factory=RankDocument)

    @classmethod
    def from_wire(cls, value: JsonValue) -> RankResult:
        """兼容解析主流重排服务响应字段（优先 ``relevance_score``，次选 ``score``），严格校验数值有限性。"""
        fields = _wire_object(value, "rank result")
        index = fields.get("index")
        if index is not None and (type(index) is not int or not -(1 << 63) <= index < (1 << 63)):
            raise ValueError("rank index must be a signed 64-bit integer")
        scores: dict[str, float] = {}
        for key in ("relevance_score", "score"):
            score = fields.get(key)
            if score is None:
                continue
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"{key} must be a finite number")
            try:
                scores[key] = float(score)
            except OverflowError as error:
                raise ValueError(f"{key} must be a finite number") from error
            if not math.isfinite(scores[key]):
                raise ValueError(f"{key} must be a finite number")
        return cls(index=index or 0, relevance_score=scores.get("relevance_score", scores.get("score", 0.0)),
                   document=RankDocument.from_wire(fields.get("document")))

    @classmethod
    def from_json(cls, data: str | bytes | bytearray) -> RankResult:
        """从原始 JSON 文本或字节流解析单条 ``RankResult``。"""
        return cls.from_wire(_decode_rerank_json(data))


# ---------------------------------------------------------------------------
# 内部候选截断、三级阈值降级、倒排 MMR 与 JSON 解码辅助函数
# ---------------------------------------------------------------------------


def _top_by_score(results: Sequence[SearchResult], limit: int) -> set[int] | None:
    """在候选总数超过 ``limit`` 时保留全部图谱命中及得分最高的 ``limit`` 条普通候选下标。"""
    if limit <= 0 or len(results) <= limit:
        return None
    ordinary: list[int] = []
    keep: set[int] = set()
    for index, row in enumerate(results):
        if row is None:
            continue
        if row.match_type == MatchType.GRAPH:
            keep.add(index)
        else:
            ordinary.append(index)
    if len(ordinary) <= limit:
        return None
    # 稳定排序在同分时保留靠前输入；最终仍按原始输入顺序收集保留段落再送入模型。
    ordinary.sort(key=lambda index: results[index].score, reverse=True)
    keep.update(ordinary[:limit])
    return keep


def _fit_passages(passages: list[str], limit: int) -> None:
    """按模型声明的单条字符数上限原地截断超长段落，并汇总记录截断条数日志。"""
    if limit <= 0:
        return
    trimmed = 0
    for index, passage in enumerate(passages):
        if len(passage) > limit:
            passages[index] = passage[:limit]
            trimmed += 1
    if trimmed:
        logger.info("trimmed %d rerank passages to the model's %d-character limit", trimmed, limit)


def _filter_scores(scores: Sequence[RankResult], threshold: float) -> list[RankResult]:
    """筛选模型相关性得分不低于给定阈值的打分项。"""
    return [score for score in scores if score.relevance_score >= threshold]


def _best_score(scores: Sequence[RankResult]) -> RankResult | None:
    """返回模型打分列表中的最高分条目；空列表返回 ``None``。"""
    return max(scores, key=lambda score: score.relevance_score, default=None)


def _apply_threshold(
    scores: Sequence[RankResult], options: RerankRunOptions,
) -> tuple[list[RankResult], RerankOutcome, float]:
    """执行三级重排阈值判定：主阈值 -> 0.7 倍降级（下限 0.3） -> Top-1 兜底 -> 全部淘汰。"""
    threshold = options.threshold
    passing = _filter_scores(scores, threshold)
    if passing:
        return passing, RerankOutcome.OK, threshold
    if threshold > _DEGRADE_FLOOR:
        threshold = max(threshold * _DEGRADE_FACTOR, _DEGRADE_FLOOR)
        passing = _filter_scores(scores, threshold)
        if passing:
            return passing, RerankOutcome.THRESHOLD_DEGRADED, threshold
    best = _best_score(scores)
    if best is not None and best.relevance_score >= options.fallback_min_score:
        return [best], RerankOutcome.FALLBACK_TOP1, threshold
    return [], RerankOutcome.ALL_BELOW_THRESHOLD, threshold


def _scored_copy(row: SearchResult, model_score: float, faq_boost: float) -> SearchResult:
    """基于复合打分构造新的 ``SearchResult`` 副本，在 metadata 中记录召回分、模型分与可选 FAQ 提权痕迹。"""
    score = composite_score(row, model_score, row.score)
    metadata = {
        **(row.metadata or {}), "base_score": f"{row.score:.4f}", "model_score": f"{model_score:.4f}",
        COMPOSITE_SCORE_KEY: f"{score:.4f}",
    }
    if faq_boost > 1.0 and row.chunk_type == "faq":
        metadata["faq_boosted"] = "true"
        metadata["faq_original_score"] = f"{score:.4f}"
        score = min(score * faq_boost, 1.0)
    return replace(row, score=score, metadata=metadata)


def _build_mmr_postings(passages: Sequence[str]) -> tuple[list[list[int]], list[int], list[int]]:
    """为 MMR 候选段落构建紧凑 CSR 格式词项倒排表，将每次迭代的交集计算复杂度限制在共享词项上。"""
    term_ids: dict[str, int] = {}
    counts: list[int] = []
    rows: list[list[int]] = []
    for text in passages:
        terms = []
        for word in tokenize_simple(text):
            term = term_ids.setdefault(word, len(term_ids))
            if term == len(counts):
                counts.append(0)
            counts[term] += 1
            terms.append(term)
        rows.append(terms)
    offsets = list(accumulate(counts, initial=0))
    postings = [0] * offsets[-1]
    cursors = offsets[:-1]
    for row, terms in enumerate(rows):
        for term in terms:
            postings[cursors[term]] = row
            cursors[term] += 1
    return rows, offsets, postings


def _decode_rerank_json(data: str | bytes | bytearray) -> JsonValue:
    """严格解析重排服务 JSON 响应，拒绝 NaN/Infinity 等非标准 JSON 数值常量。"""
    def invalid_constant(value: str) -> JsonValue:
        raise ValueError(f"invalid JSON literal {value}")

    return json.loads(data, parse_constant=invalid_constant)


def _wire_object(value: JsonValue, name: str) -> dict[str, JsonValue]:
    """将 JSON 对象键名统一折叠为小写，兼容不同提供商的字段大小写差异。"""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return {key.casefold(): field_value for key, field_value in value.items()}
