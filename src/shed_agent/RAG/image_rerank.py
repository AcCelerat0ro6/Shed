"""Score original images when the reranker supports them and defend pictorial evidence on text fallback."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .image_evidence import KEPT_BY_IMAGE_VECTOR as KEPT_BY_IMAGE_VECTOR
from .image_evidence import METADATA_KEPT_BY as METADATA_KEPT_BY
from .image_evidence import image_infos
from .imageprep import ImageLimits, PreparedImage, prepare_image
from .search import SearchResult

if TYPE_CHECKING:
    from .knowledgebase_search_rerank import RankResult, Reranker

logger = logging.getLogger(__name__)
ImageLoader = Callable[[SearchResult], Awaitable[bytes]]
MIN_IMAGE_KEEP_SCORE = 0.25
MAX_IMAGE_BYTES = 32 << 20
PICTORIAL_OCR_RUNES = 200
MAX_KEPT_IMAGES = 2
IMAGE_LOAD_CONCURRENCY = 4


class ErrImagesUnsupported(RuntimeError):
    """Raised by reranker implementations when image documents are unsupported."""

    def __init__(self, message: str = "rerank model does not accept images") -> None:
        super().__init__(message)


@runtime_checkable
class ImageReranker(Protocol):
    def accepts_images(self) -> bool: ...
    def image_limits(self) -> ImageLimits: ...
    async def rerank_images(self, query: str, images: Sequence[PreparedImage]) -> Sequence[RankResult]: ...


def as_image_reranker(model: Reranker) -> ImageReranker | None:
    if isinstance(model, ImageReranker) and model.accepts_images():
        return model
    return None


def image_keep_score_for(vector_threshold: float) -> float:
    return max(vector_threshold, MIN_IMAGE_KEEP_SCORE)


def _is_image_vector_hit(row: SearchResult | None) -> bool:
    return row is not None and row.chunk_type == "image_vector"


def _is_pictorial(row: SearchResult) -> bool:
    try:
        infos = image_infos(row.image_info)
    except (ValueError, TypeError):
        infos = []
    if not infos:
        logger.warning("unreadable image info on %s, treating it as text", row.id)
        return False
    return sum(len(info.ocr_text) for info in infos) < PICTORIAL_OCR_RUNES


async def _image_candidates(
    model: ImageReranker, candidates: Sequence[SearchResult], load_image: ImageLoader,
) -> list[tuple[int, PreparedImage]]:
    limits = model.image_limits()
    slots = asyncio.Semaphore(IMAGE_LOAD_CONCURRENCY)

    async def load(index: int, row: SearchResult) -> tuple[int, PreparedImage] | None:
        async with slots:
            try:
                data = await load_image(row)
                if len(data) > MAX_IMAGE_BYTES:
                    raise ValueError("image exceeds 32 MiB")
                return index, prepare_image(data, limits)
            except Exception:
                logger.warning("image of %s unreadable, scoring its passage", row.id, exc_info=True)
                return None

    prepared = await asyncio.gather(*(
        load(index, row) for index, row in enumerate(candidates) if _is_image_vector_hit(row)
    ))
    return [pair for pair in prepared if pair is not None]


async def score_candidates(model: Reranker, query: str, candidates: Sequence[SearchResult],
                           passages: Sequence[str], load_image: ImageLoader | None) -> tuple[list[RankResult], set[int]]:
    scores: list[RankResult] = []
    scored: set[int] = set()
    image_model = as_image_reranker(model) if load_image is not None else None
    if image_model is not None and load_image is not None:
        pairs = await _image_candidates(image_model, candidates, load_image)
        if pairs:
            try:
                image_scores = await image_model.rerank_images(query, [image for _, image in pairs])
            except Exception:
                logger.warning("image scoring failed, scoring passages", exc_info=True)
            else:
                for score in image_scores:
                    if 0 <= score.index < len(pairs):
                        pos = pairs[score.index][0]
                        scored.add(pos)
                        scores.append(replace(score, index=pos))
    remaining = [i for i in range(len(passages)) if i not in scored]
    if remaining:
        text_scores = await model.rerank(query, [passages[i] for i in remaining])
        scores.extend(replace(score, index=remaining[score.index]) for score in text_scores
                      if 0 <= score.index < len(remaining))
        scores.sort(key=lambda score: score.relevance_score, reverse=True)
    return scores, scored


def kept_images(candidates: Sequence[SearchResult], scores: Sequence[RankResult], passing: Sequence[RankResult],
                scored_as_image: set[int], keep_score: float) -> list[tuple[int, RankResult | None]]:
    if keep_score <= 0:
        return []
    excluded = scored_as_image.union(s.index for s in passing)
    # WeKnora traverses rejected model scores in their original order. Also
    # consider candidates omitted by the model, carrying their retrieval score.
    best_by_index: dict[int, RankResult | None] = {}
    for score in scores:
        previous = best_by_index.get(score.index)
        if previous is None or score.relevance_score > previous.relevance_score:
            best_by_index[score.index] = score
    for index in range(len(candidates)):
        best_by_index.setdefault(index, None)
    kept = [
        (index, score) for index, score in best_by_index.items()
        if index not in excluded and _is_image_vector_hit(candidates[index])
        and not candidates[index].vector_score < keep_score and _is_pictorial(candidates[index])
    ]
    kept.sort(key=lambda item: candidates[item[0]].vector_score, reverse=True)
    return kept[:MAX_KEPT_IMAGES]


def summarize_selection(
    results: Sequence[SearchResult], candidate_indices: Sequence[int], scores: Sequence[RankResult],
    passing: Sequence[RankResult], output: Sequence[SearchResult], indices: Sequence[int], scored_as_image: set[int],
    model_error: bool,
) -> dict[str, object]:
    positions = {original: i for i, original in enumerate(candidate_indices)}
    returned = dict(zip(indices, output, strict=True))
    grades = {s.index: s.relevance_score for s in scores}
    qualified = {s.index for s in passing}
    decisions: Counter[str] = Counter()
    samples = []
    for original, row in enumerate(results):
        if not _is_image_vector_hit(row):
            continue
        pos = positions.get(original)
        if original in returned:
            if model_error:
                decision = "model_error_fallback"
            elif (returned[original].metadata or {}).get(METADATA_KEPT_BY) == KEPT_BY_IMAGE_VECTOR:
                decision = "image_vector_fallback"
            else:
                decision = "kept"
        elif pos is None:
            decision = "candidate_cap_or_empty_passage"
        elif pos not in grades:
            decision = "no_model_score"
        else:
            decision = "top_k_mmr_cut" if pos in qualified else "rerank_rejected"
        decisions[decision] += 1
        if len(samples) < 10:
            sample = {"input_rank": original + 1, "chunk_id": row.id, "knowledge_id": row.knowledge_id,
                      "vector_score": f"{row.vector_score:.4f}", "retrieval_score": f"{row.score:.4f}", "decision": decision}
            if pos in grades:
                sample.update(model_score=f"{grades[pos]:.4f}", scored_as="image" if pos in scored_as_image else "text")
            samples.append(sample)
    return {"image_decision_counts": dict(decisions), "image_samples": samples,
            "image_samples_truncated": sum(decisions.values()) - len(samples)}
