"""单张学术文献图表的自适应 SmartOCR 编排管线。

本模块将视觉语言模型（图注观察）与专用 OCR 引擎解耦，通过“观察 -> 决策 -> 可选纠偏 ->
按需转录 -> 输出质检”五步流在保证学术图表检索质量的同时大幅削减无效 OCR 成本：
1. **属性观察与图注生成**：调用 ``Captioner.observe`` 单次请求同步获取 ``contain.text`` /
   ``contain.data_visual``（及按需几何属性）与 1~2 句语义图注；
2. **规则驱动的 OCR 路由**：依据知识库或单篇文献的 ``image_actions`` 条件与 ``ocr_on_unobserved``
   兜底策略判断是否需要执行 OCR；
3. **可选几何纠偏预处理**：当 ``preprocess_mode`` 为 ``auto``（检出大留白或未摆正文字）或
   ``always`` 时，限时调用注入的 ``ImagePreprocessor`` 纠偏，仅替换 OCR 输入，不影响原图哈希与向量；
4. **转录与清洗拦截**：调用 ``OCRer.ocr`` 并在工作线程执行 ``validate_ocr_text``，拒绝截断输出、
   空白无意义符号及 VLM 重复循环幻觉。
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from ..indexing.chunk_tasks import ImageMultimodalPayload
from ..ingest.document_source import clean_invalid_utf8
from ..ingest.knowledge_process_config import VLMConfig
from .image_attrs import (
    build_image_attrs_prompt,
    build_vlm_ocr_prompt,
    decide_ocr,
    injected_image_attrs,
    parse_image_attrs_response,
)
from .ocr_sanitizer import OCRValidationError, validate_ocr_text

# 单张图片几何纠偏预处理默认超时上限（秒）。
IMAGE_PREPROCESS_TIMEOUT = 60.0


# ---------------------------------------------------------------------------
# 1. 核心 SmartOCR 管线编排器
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class SmartOCRPipeline:
    """自适应单图 SmartOCR 执行管线，具体视觉模型与可选页面纠偏器由调用方注入。"""

    captioner: Captioner
    ocrer: OCRer
    preprocessor: ImagePreprocessor | None = None
    preprocess_timeout: float = IMAGE_PREPROCESS_TIMEOUT

    async def run(
        self, payload: ImageMultimodalPayload, image: bytes, vlm_config: VLMConfig = VLMConfig(),
    ) -> SmartOCRResult:
        """对单张图片执行完整的观察、OCR 决策、可选纠偏、转录与输出清洗流程。"""
        settings = SmartOCRSettings.from_params(payload.image_pipeline_params)
        result = SmartOCRResult()
        geometry = settings.preprocess_mode == "auto"
        prompt = build_image_attrs_prompt(vlm_config, payload.language, on_demand=geometry)
        try:
            raw = await self.captioner.observe(image, prompt, thinking=settings.observation_thinking)
        except Exception as exc:
            # 观察异常也走相同策略。保留第一个模型异常，零产出时由上层透传。
            result.observation_result = "failed"
            result.error = exc
        else:
            observation = parse_image_attrs_response(clean_invalid_utf8(raw))
            result.attrs = observation.attrs
            if settings.observation_caption:
                result.caption = observation.description
            asked = injected_image_attrs(geometry)
            answered = sum(spec.name in result.attrs for spec in asked)
            if not answered:
                result.observation_result = "none"
            elif answered < len(asked):
                result.observation_result = "partial"
            else:
                result.observation_result = "all_done"

        if not decide_ocr(result.attrs, payload.image_actions, settings.ocr_on_unobserved):
            result.ocr_result = (
                "skipped_observation_failed" if result.observation_result in ("none", "failed") else "skipped_attr_policy"
            )
            return result

        # 仅替换本次转录的输入。SHA-256 和图片向量均基于原图。
        ocr_image, result.preprocess_result = await self._preprocess(image, settings.preprocess_mode, result.attrs)
        try:
            raw = await self.ocrer.ocr(
                ocr_image, build_vlm_ocr_prompt(payload.image_source_type), thinking=settings.ocr_thinking,
            )
        except Exception as exc:
            result.ocr_result = "failed"
            result.ocr_error_code = "OCR_TRUNCATED" if isinstance(exc, TruncatedCompletionError) else "OCR_REQUEST_FAILED"
            result.error = result.error or exc
            return result

        try:
            result.ocr_text = await asyncio.to_thread(validate_ocr_text, clean_invalid_utf8(raw))
        except OCRValidationError as exc:
            result.ocr_result = "failed"
            result.ocr_error_code = "OCR_INVALID_OUTPUT"
            result.rejection_reason = exc.reason
            result.error = result.error or exc
        else:
            result.ocr_result = "done" if result.ocr_text else "skipped_no_text"
        return result

    async def _preprocess(
        self, image: bytes, mode: str, attrs: Mapping[str, str | bool],
    ) -> tuple[bytes, str]:
        """按 ``preprocess_mode`` 与几何观察属性决定是否限时执行页面裁边/旋正纠偏。"""
        if mode == "off":
            return image, "skipped_off"
        if self.preprocessor is None:
            return image, "skipped_no_capability"
        if mode != "always":
            if attrs.get("contain.text") not in ("block", "sparse"):
                return image, "skipped_no_text"
            croppable = attrs.get("layout.margin", "") in ("", "large")
            rotated = attrs.get("layout.upright") is False
            if not croppable and not rotated:
                return image, "skipped_already_tidy"

        timeout = self.preprocess_timeout if self.preprocess_timeout > 0 else IMAGE_PREPROCESS_TIMEOUT
        try:
            async with asyncio.timeout(timeout):
                rectified, fallback = await self.preprocessor.preprocess_image(image)
        except Exception:
            return image, "failed"
        if fallback or not rectified:
            return image, "skipped_declined"
        return rectified, "done"


# ---------------------------------------------------------------------------
# 2. 管线配置、执行结果模型与模型协议契约
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SmartOCRSettings:
    """单次 SmartOCR 运行的参数快照（从 ``image_pipeline_params`` 的 ``smartocr.*`` 槽位解析）。"""

    preprocess_mode: str = "off"
    ocr_on_unobserved: bool = True
    observation_thinking: bool = False
    ocr_thinking: bool = False
    observation_caption: bool = True

    @classmethod
    def from_params(cls, params: Mapping[str, object] | None) -> SmartOCRSettings:
        """仅读取 ``smartocr.*`` 槽位；未设置、显式 ``null`` 及非法类型值沿用默认配置。"""
        values = params or {}
        defaults = cls()

        def flag(key: str, default: bool) -> bool:
            value = values.get("smartocr." + key)
            if isinstance(value, str):
                return value in ("true", "1", "on")
            return value if isinstance(value, bool) else default

        mode = values.get("smartocr.preprocess.mode")
        if mode is None:
            mode = defaults.preprocess_mode
        return cls(
            preprocess_mode=mode if isinstance(mode, str) else "",
            ocr_on_unobserved=flag("ocr_on_unobserved", defaults.ocr_on_unobserved),
            observation_thinking=flag("observation.thinking_enabled", defaults.observation_thinking),
            ocr_thinking=flag("ocr.thinking_enabled", defaults.ocr_thinking),
            observation_caption=flag("observation.caption_enabled", defaults.observation_caption),
        )


@dataclass(slots=True)
class SmartOCRResult:
    """单张图片的 SmartOCR 提取结果；``attrs`` 仅记录模型实际给出的合法观察，来源坐标由入库层补入。"""

    attrs: dict[str, str | bool] = field(default_factory=dict)
    caption: str = ""
    ocr_text: str = ""
    observation_result: str = ""
    preprocess_result: str = ""
    ocr_result: str = ""
    ocr_error_code: str = ""
    rejection_reason: str = ""
    error: Exception | None = field(default=None, repr=False)

    @property
    def extraction_failed(self) -> bool:
        """判断观察或 OCR 阶段是否发生实质性失败（用于零产出时抛出 ``ImageExtractionError``）。"""
        return self.observation_result == "failed" or self.ocr_result in ("failed", "skipped_observation_failed")


class Captioner(Protocol):
    """视觉观察协议：单次请求同时返回受控属性键值对与 ``DESCRIPTION`` 图注。"""

    async def observe(self, image: bytes, prompt: str, *, thinking: bool) -> str: ...


class OCRer(Protocol):
    """OCR 转录协议：按给定提示词返回原始转录文本；发生截断时应抛出 ``TruncatedCompletionError``。"""

    async def ocr(self, image: bytes, prompt: str, *, thinking: bool) -> str: ...


class ImagePreprocessor(Protocol):
    """页面纠偏预处理协议：与 WeKnora DocReader 对齐，返回 ``(纠偏后图片字节, 是否应回退原图)``。"""

    async def preprocess_image(self, image: bytes) -> tuple[bytes, bool]: ...


class TruncatedCompletionError(RuntimeError):
    """视觉/OCR 模型输出达到 ``max_tokens`` 上限被截断，禁止将半截文本入库。"""
