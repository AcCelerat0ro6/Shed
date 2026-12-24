"""学术文献图表多模态理解与自适应 SmartOCR 子包。

本子包承接入库阶段派发的 ``image:multimodal`` 异步任务，面向学术论文中的实验曲线图、
架构框图、算法流程图、截图与扫描页表格，提供完整的视觉观察、按需 OCR 与图文双通道索引能力：
1. **多模态消费服务**（``image_multimodal``）：``ImageMultimodalService`` 负责队列领取、
   无超时任务心跳续租、本地原图读取、PostgreSQL 子块幂等落库、文本与图像双通道索引以及
   批次屏障结算；
2. **自适应 SmartOCR 管线**（``image_pipeline_smartocr``）：一次视觉观察同步提取属性与图注，
   基于规则决定是否触发页面纠偏与 VLM OCR，并过滤截断或乱码输出；
3. **属性注册表与提示词**（``image_attrs``）：维护 ``attrs/2`` 有序属性注册表、观察提示词、
   响应解析器及 OCR 决策函数；
4. **视觉模型云端适配**（``image_models``）：封装阿里云百炼 Qwen 图注模型与硅基流动
   PaddleOCR-VL 专用 OCR 模型的异步客户端；
5. **输出清洗与故障分类**（``ocr_sanitizer`` / ``image_task_errors``）：校验 OCR 输出拦截
   幻觉循环，并对 VLM 永久故障与瞬态故障进行脱敏分类归档。

本包采用按需延迟导出（PEP 562），避免与 ``indexing`` 子包之间的跨包初始化环。
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    # image_multimodal
    "IMAGE_RENEW_TIMEOUT": ".image_multimodal",
    "IMAGE_RETURN_TIMEOUT": ".image_multimodal",
    "IMAGE_SOURCE_MAX_ORDINAL": ".image_multimodal",
    "ImageExtractionError": ".image_multimodal",
    "ImageKnowledgeBaseRepository": ".image_multimodal",
    "ImageKnowledgeRepository": ".image_multimodal",
    "ImageMultimodalService": ".image_multimodal",
    "ImageProcessResult": ".image_multimodal",
    "InvalidSourceImageError": ".image_multimodal",
    "PipelineResolver": ".image_multimodal",
    "SkipImageRetry": ".image_multimodal",
    "set_image_source_attrs": ".image_multimodal",
    # image_pipeline_smartocr
    "IMAGE_PREPROCESS_TIMEOUT": ".image_pipeline_smartocr",
    "Captioner": ".image_pipeline_smartocr",
    "ImagePreprocessor": ".image_pipeline_smartocr",
    "OCRer": ".image_pipeline_smartocr",
    "SmartOCRPipeline": ".image_pipeline_smartocr",
    "SmartOCRResult": ".image_pipeline_smartocr",
    "SmartOCRSettings": ".image_pipeline_smartocr",
    "TruncatedCompletionError": ".image_pipeline_smartocr",
    # image_attrs
    "IMAGE_ATTR_PROMPT_VERSION": ".image_attrs",
    "IMAGE_ATTR_REGISTRY": ".image_attrs",
    "IMAGE_ATTR_SCHEMA_VERSION": ".image_attrs",
    "VLM_OCR_PROMPT": ".image_attrs",
    "VLM_OCR_SCANNED_PDF_PROMPT": ".image_attrs",
    "AttrObservation": ".image_attrs",
    "ImageAttrSpec": ".image_attrs",
    "build_image_attrs_prompt": ".image_attrs",
    "build_vlm_ocr_prompt": ".image_attrs",
    "decide_ocr": ".image_attrs",
    "injected_image_attrs": ".image_attrs",
    "parse_image_attrs_response": ".image_attrs",
    # image_models
    "BailianCaptioner": ".image_models",
    "ImageModelAPIError": ".image_models",
    "SiliconFlowOCRer": ".image_models",
    "open_image_pipeline": ".image_models",
    # ocr_sanitizer
    "OCRValidationError": ".ocr_sanitizer",
    "has_ocr_repetition": ".ocr_sanitizer",
    "normalize_ocr_text": ".ocr_sanitizer",
    "sanitize_ocr_text": ".ocr_sanitizer",
    "validate_ocr_text": ".ocr_sanitizer",
    # image_task_errors
    "image_failure_summary": ".image_task_errors",
    "is_permanent_vlm_failure": ".image_task_errors",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """按需延迟加载子包导出符号，消除与 ``indexing`` 子包之间的跨包初始化环。"""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
