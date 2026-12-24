"""论文多模态图表原图重排打分与纯图证据降级保底策略。

学术论文中的架构图、实验曲线图和热力图往往缺乏密集的 OCR 文本。若当前部署的重排模型
仅支持纯文本打分，这类“纯图像素信息主导”的 ``image_vector`` 命中极易被文本重排模型
误判为低相关性而淘汰。本模块提供双层视觉证据保护机制：
1. 原生多模态打分：当重排模型实现 ``ImageReranker`` 且允许直接图像输入时，并发加载并预处理
   图表原件，直接调用 ``rerank_images`` 按与文本一致的分数量纲打分；
2. 文本回退下的纯图保底（``kept_images``）：当仅走文本重排时，对 OCR 字符数少于
   ``PICTORIAL_OCR_RUNES``（200）且原始图像向量相似度不低于 ``keep_score`` 的纯图命中，
   至多保底保留 ``MAX_KEPT_IMAGES``（2）条，并在元数据中打标 ``kept_by=image_vector``。
"""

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

# 按检索结果读取其首张关联图片原始字节的异步回调类型。
ImageLoader = Callable[[SearchResult], Awaitable[bytes]]

# 纯图证据在文本重排降级保底路径下的最低图像向量相似度底线。
MIN_IMAGE_KEEP_SCORE = 0.25
# 重排/上下文加载单张图片原件允许的最大字节上限（32 MiB）。
MAX_IMAGE_BYTES = 32 << 20
# 判定某张图表属于“纯图/少字图”（需保底保护）的 OCR 文本总字符数阈值。
PICTORIAL_OCR_RUNES = 200
# 单次重排最多额外保底保留的纯图证据条数。
MAX_KEPT_IMAGES = 2
# 并发拉取与解码图表原件的最大协程并发度。
IMAGE_LOAD_CONCURRENCY = 4


# ---------------------------------------------------------------------------
# 多模态图片重排协议与异常
# ---------------------------------------------------------------------------


@runtime_checkable
class ImageReranker(Protocol):
    """支持直接对图片候选进行查询相关性打分的多模态重排模型协议。"""

    def accepts_images(self) -> bool:
        """返回当前模型端点是否支持图像输入打分。"""
        ...

    def image_limits(self) -> ImageLimits:
        """返回模型端点要求的单张图片体积与 MIME 格式限制。"""
        ...

    async def rerank_images(self, query: str, images: Sequence[PreparedImage]) -> Sequence[RankResult]:
        """对图片序列执行相关性打分，返回指向输入 ``images`` 下标的 ``RankResult`` 序列。"""
        ...


class ErrImagesUnsupported(RuntimeError):
    """重排模型实现声明不支持图片文档输入时抛出的异常。"""

    def __init__(self, message: str = "rerank model does not accept images") -> None:
        super().__init__(message)


# ---------------------------------------------------------------------------
# 公开多模态打分、纯图保底与诊断汇总入口
# ---------------------------------------------------------------------------


async def score_candidates(
    model: Reranker, query: str, candidates: Sequence[SearchResult],
    passages: Sequence[str], load_image: ImageLoader | None,
) -> tuple[list[RankResult], set[int]]:
    """对混合候选列表执行多模态协同打分：优先对 ``image_vector`` 候选做原图打分，其余交由文本重排。

    容错策略：单张图片加载失败仅回退该条目至文本段落打分；整个 ``rerank_images`` 调用异常时，
    全部图像候选自动回退至文本重排而不中断主流程。

    Returns:
        二元组 ``(合并排序后的 RankResult 列表, 通过原图通道成功打分的候选下标集合)``。
    """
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


def kept_images(
    candidates: Sequence[SearchResult], scores: Sequence[RankResult], passing: Sequence[RankResult],
    scored_as_image: set[int], keep_score: float,
) -> list[tuple[int, RankResult | None]]:
    """从文本重排未通过（或模型遗漏未打分）的候选中筛选需要保底留存的纯图 ``image_vector`` 证据。

    仅对满足以下全部条件的候选生效：
        - 未通过原生图像重排通道打分（避免推翻 VLM 重排的显式视觉否定结论）；
        - 未进入常规 ``passing`` 通过列表；
        - 为 ``image_vector`` 类型、属于少字纯图（``_is_pictorial``）且原始 ``vector_score >= keep_score``。

    最终按原始 ``vector_score`` 降序最多保留 ``MAX_KEPT_IMAGES`` 条。
    """
    if keep_score <= 0:
        return []
    excluded = scored_as_image.union(s.index for s in passing)
    # 按模型返回的原始顺序汇总每条候选的最高模型得分；模型遗漏未打分的候选以 None 占位并沿用召回分。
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


def as_image_reranker(model: Reranker) -> ImageReranker | None:
    """探测重排模型是否实现 ``ImageReranker`` 协议且当前允许接收图片文档。"""
    if isinstance(model, ImageReranker) and model.accepts_images():
        return model
    return None


def image_keep_score_for(vector_threshold: float) -> float:
    """计算纯图证据保底生效的最低向量相似度阈值（不低于 ``MIN_IMAGE_KEEP_SCORE``）。"""
    return max(vector_threshold, MIN_IMAGE_KEEP_SCORE)


def summarize_selection(
    results: Sequence[SearchResult], candidate_indices: Sequence[int], scores: Sequence[RankResult],
    passing: Sequence[RankResult], output: Sequence[SearchResult], indices: Sequence[int], scored_as_image: set[int],
    model_error: bool,
) -> dict[str, object]:
    """统计重排阶段所有 ``image_vector`` 候选的最终去向分布与前 10 条样本，供可观测性诊断上报。"""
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


# ---------------------------------------------------------------------------
# 内部图像候选并发加载与纯图判定辅助函数
# ---------------------------------------------------------------------------


async def _image_candidates(
    model: ImageReranker, candidates: Sequence[SearchResult], load_image: ImageLoader,
) -> list[tuple[int, PreparedImage]]:
    """以有限并发加载并按模型规格预处理全部 ``image_vector`` 候选原图，单图异常静默跳过以回退文本打分。"""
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


def _is_image_vector_hit(row: SearchResult | None) -> bool:
    """判断检索结果是否属于由图像向量索引命中的图表分块。"""
    return row is not None and row.chunk_type == "image_vector"


def _is_pictorial(row: SearchResult) -> bool:
    """判断图表分块是否属于低 OCR 字数的纯视觉图表（总 OCR 码点数 < ``PICTORIAL_OCR_RUNES``）。"""
    try:
        infos = image_infos(row.image_info)
    except (ValueError, TypeError):
        infos = []
    if not infos:
        logger.warning("unreadable image info on %s, treating it as text", row.id)
        return False
    return sum(len(info.ocr_text) for info in infos) < PICTORIAL_OCR_RUNES
