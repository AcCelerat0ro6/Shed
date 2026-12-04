"""与 WeKnora 的检索 API 对齐的文本重排和 MMR。"""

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

from .image_rerank import (
    KEPT_BY_IMAGE_VECTOR, METADATA_KEPT_BY, ImageLoader, kept_images, score_candidates, summarize_selection,
)
from .imageprep import ImageLimits, PreparedImage
from .rerank_passage import enriched_passage, model_passage, tokenize_simple
from .retrieval_trace import LogTracer, RetrieveTracer
from .retriever import JsonValue, MatchType
from .search import SearchResult
from .type.rerank import (
    RERANK_MODEL_SOURCE_AUTO, RERANK_MODEL_SOURCE_REQUEST, RERANK_MODEL_SOURCE_TENANT,
    ImageRerankDiagnostics, RerankDiagnostics, RerankOutcome, score_text,
)

if TYPE_CHECKING:
    from .knowledgebase_search_storegroup import SearchKnowledgeBase

logger = logging.getLogger(__name__)
DEFAULT_FALLBACK_MIN_SCORE = 0.15
DEFAULT_MAX_CANDIDATES = 200
DEFAULT_MMR_LAMBDA = 0.7
_DEGRADE_FLOOR = 0.3
_DEGRADE_FACTOR = 0.7
COMPOSITE_SCORE_KEY = "composite_score"


def _decode_rerank_json(data: str | bytes | bytearray) -> JsonValue:
    def invalid_constant(value: str) -> JsonValue:
        raise ValueError(f"invalid JSON literal {value}")

    return json.loads(data, parse_constant=invalid_constant)


def _wire_object(value: JsonValue, name: str) -> dict[str, JsonValue]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return {key.casefold(): field_value for key, field_value in value.items()}


@dataclass(frozen=True, slots=True)
class RankDocument:
    text: str = ""

    @classmethod
    def from_wire(cls, value: JsonValue) -> RankDocument:
        if isinstance(value, str):
            return cls(text=value)
        text = _wire_object(value, "document").get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError("document.text must be a string")
        return cls(text=text or "")

    @classmethod
    def from_json(cls, data: str | bytes | bytearray) -> RankDocument:
        return cls.from_wire(_decode_rerank_json(data))


@dataclass(frozen=True, slots=True)
class RankResult:
    index: int
    relevance_score: float
    document: RankDocument = field(default_factory=RankDocument)

    @classmethod
    def from_wire(cls, value: JsonValue) -> RankResult:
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
        return cls.from_wire(_decode_rerank_json(data))


@runtime_checkable
class RerankerIdentity(Protocol):
    """Model identity capability for hosts that report the configured model."""

    def get_model_name(self) -> str: ...
    def get_model_id(self) -> str: ...


@runtime_checkable
class Reranker(RerankerIdentity, Protocol):
    """Score passages relative to a query and return indices into the supplied batch."""

    async def rerank(self, query: str, documents: Sequence[str]) -> Sequence[RankResult]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class RerankerConfig:
    """Provider configuration for a host-supplied reranker."""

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


@runtime_checkable
class PassageLimiter(Protocol):
    def max_passage_runes(self, query: str) -> int: ...


def max_passage_runes(model: Reranker, query: str) -> int:
    return model.max_passage_runes(query) if isinstance(model, PassageLimiter) else 0


@dataclass(frozen=True, slots=True, kw_only=True)
class RerankModel:
    id: str
    type: str = "Rerank"
    active: bool = True
    is_default: bool = False
    default_for: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()


# Existing Shed model records use the lowercase spelling.
_RERANK_TYPES = {"Rerank", "rerank"}


class RerankModelService(Protocol):
    async def get_model_by_id(self, model_id: str) -> RerankModel | None: ...
    async def list_models(self) -> Sequence[RerankModel]: ...
    async def get_rerank_model(self, model_id: str) -> Reranker: ...


class AbstractReranker(ABC):
    """重排模型抽象基类（对应 WeKnora rerank.Reranker），由具体模型适配层继承实现。"""

    @abstractmethod
    async def rerank(self, query: str, documents: Sequence[str]) -> Sequence[RankResult]:
        """根据文档与查询的相关性打分并返回对应输入下标的重排结果。"""

    @abstractmethod
    def get_model_name(self) -> str:
        """返回模型名称。"""

    @abstractmethod
    def get_model_id(self) -> str:
        """返回模型唯一标识 ID。"""

    def max_passage_runes(self, query: str) -> int:
        """返回单条段落的最大字符数限制（对应 PassageLimiter）；返回 0 表示不限制。"""
        return 0


class AbstractImageReranker(AbstractReranker, ABC):
    """支持多模态图片打分的重排模型抽象基类（对应 WeKnora rerank.ImageReranker）。"""

    @abstractmethod
    def accepts_images(self) -> bool:
        """返回当前模型与端点是否支持直接对图片文档打分。"""

    @abstractmethod
    def image_limits(self) -> ImageLimits:
        """返回厂商规定的单张图片格式与尺寸限制。"""

    @abstractmethod
    async def rerank_images(self, query: str, images: Sequence[PreparedImage]) -> Sequence[RankResult]:
        """以与文本重排一致的分数量纲对图片候选进行打分，返回对应 images 的下标结果。"""


class AbstractRerankModelService(ABC):
    """重排模型服务抽象基类（对应 WeKnora interfaces.ModelService 重排子集），暂不绑定具体模型实现。"""

    @abstractmethod
    async def get_model_by_id(self, model_id: str) -> RerankModel | None:
        """按模型 ID 查询重排模型元数据。"""

    @abstractmethod
    async def list_models(self) -> Sequence[RerankModel]:
        """列出当前可用的模型元数据。"""

    @abstractmethod
    async def get_rerank_model(self, model_id: str) -> Reranker:
        """按模型 ID 获取并初始化对应的重排模型实例。"""


def search_result_knowledge_base_ids(results: Sequence[SearchResult | None]) -> tuple[str, ...]:
    """提取检索结果中去重且保序的非空知识库 ID（对应 WeKnora SearchResultKnowledgeBaseIDs）。"""
    return tuple(dict.fromkeys(row.knowledge_base_id for row in results if row is not None and row.knowledge_base_id))


def question_generation_off_ids(kbs: Sequence[SearchKnowledgeBase | None]) -> set[str]:
    """返回关闭了问题生成开关的知识库 ID 集合（对应 WeKnora QuestionGenerationOffIDs）。"""
    return {
        kb.id for kb in kbs
        if kb is not None and kb.id and kb.knowledge_base_type != "faq" and not kb.question_generation_enabled
    }


async def resolve_rerank_model(
    models: RerankModelService | None, requested: str, configured: str,
) -> tuple[str, str]:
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
        return configured, RERANK_MODEL_SOURCE_TENANT  # Keep the existing diagnostics value for configured models.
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


def fallback_min_score(explicit_scope: bool) -> float:
    """供上层显式禁用召回阈值时选择兜底分数。"""
    return -math.inf if explicit_scope else DEFAULT_FALLBACK_MIN_SCORE


def _top_by_score(results: Sequence[SearchResult], limit: int) -> set[int] | None:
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
    # Stable sorting chooses the earlier input on ties. Kept passages are
    # still collected in their original order before the model call.
    ordinary.sort(key=lambda index: results[index].score, reverse=True)
    keep.update(ordinary[:limit])
    return keep


def _fit_passages(passages: list[str], limit: int) -> None:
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
    return [score for score in scores if score.relevance_score >= threshold]


def _best_score(scores: Sequence[RankResult]) -> RankResult | None:
    return max(scores, key=lambda score: score.relevance_score, default=None)


def _apply_threshold(
    scores: Sequence[RankResult], options: RerankRunOptions,
) -> tuple[list[RankResult], RerankOutcome, float]:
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


def composite_score(row: SearchResult, model_score: float, base_score: float) -> float:
    source_weight = 0.95 if row.knowledge_source.lower() == "web_search" else 1.0
    if row.match_type == MatchType.GRAPH:
        base_score = model_score
    return min(max(0.6 * model_score + 0.3 * base_score + 0.1 * source_weight, 0.0), 1.0)


def pre_boost_score(row: SearchResult | None) -> float:
    if row is None:
        return 0.0
    raw_score = (row.metadata or {}).get(COMPOSITE_SCORE_KEY)
    if raw_score is not None:
        try:
            return float(raw_score)
        except ValueError:
            pass
    return row.score


def _scored_copy(row: SearchResult, model_score: float, faq_boost: float) -> SearchResult:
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


def select_mmr(
    results: Sequence[SearchResult], top_k: int, lambda_: float = DEFAULT_MMR_LAMBDA, *,
    passages: Sequence[str] | None = None, suppressed_questions: Set[str] = frozenset(),
) -> list[int]:
    """Return selected positions in MMR order, preserving the input order on ties."""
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


@dataclass(frozen=True, slots=True, kw_only=True)
class RerankRunOptions:
    """Shared reranker options with Go zero values. Services supply their own configured thresholds."""

    threshold: float = 0.0
    top_k: int = 0
    fallback_min_score: float = 0.0
    max_candidates: int = 0
    faq_score_boost: float = 0.0
    load_image: ImageLoader | None = None
    image_keep_score: float = 0.0


@dataclass(slots=True)
class RerankResult:
    """indices[i] identifies results[i] in the original, unfiltered input."""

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
    """Run the shared WeKnora-style selection pipeline without mutating input rows."""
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
        # Boosted FAQs can tie at 1. Preserve their pre-boost relevance order.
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
    """List-returning API for existing search callers."""
    result = await rerank_with_indices(model, query, results, suppressed_questions=suppressed_questions, top_k=top_k,
                                       diagnostics=diagnostics, tracer=tracer, max_candidates=max_candidates,
                                       minimum_fallback_score=minimum_fallback_score, load_image=load_image,
                                       image_keep_score=image_keep_score, faq_score_boost=faq_score_boost)
    return result.results
