"""WeKnora SmartOCR 图像属性注册表、观察/OCR 提示词构造、响应解析与 OCR 触发决策模块。

本模块定义 SmartOCR 观察阶段的唯一事实来源（``IMAGE_ATTR_REGISTRY``），确保提示词枚举值、
响应合法性校验与观察完整度统计三者严格一致：
1. **提示词构造**（``build_image_attrs_prompt`` / ``build_vlm_ocr_prompt``）：
   - 观察提示词按目标语言和是否需要几何纠偏属性动态拼装，并在独立标签内安全附加业务自定义指令；
   - OCR 提示词区分通用图表与扫描 PDF 页面，且不受自定义图注指令干扰，保护“No text content.”无字约定；
2. **结构化观察解析**（``parse_image_attrs_response``）：宽容剥离 Markdown 列表/加粗符号，
   仅保留注册表内合法枚举值，区分“未回答（缺失）”与“显式 ``false``”两种不同调度语义；
3. **规则决策**（``decide_ocr``）：按逻辑或评估 ``ImageActionsConfig.ocr.on`` 条件，全部未命中
   但存在规则依赖属性缺失时按 ``on_unobserved`` 策略兜底。
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from ..chat_pipeline.qa_config import language_name
from ..ingest.knowledge_process_config import ImageActionsConfig, VLMConfig, default_image_actions

# 持久化至 ImageInfo.attrs.source 的模式版本与观察提示词版本标识。
IMAGE_ATTR_SCHEMA_VERSION = "attrs/2"
IMAGE_ATTR_PROMPT_VERSION = "observe/1"


# ---------------------------------------------------------------------------
# 1. 公开提示词构造、观察解析与 OCR 触发决策函数
# ---------------------------------------------------------------------------
def build_image_attrs_prompt(cfg: VLMConfig, language: str = "", *, on_demand: bool = False) -> str:
    """构造单次视觉观察提示词（包含受控属性清单、图注语言要求与隔离的业务指令）。"""
    target = cfg.description_language.strip() or language_name(language.strip() or os.getenv("WEKNORA_LANGUAGE", ""))
    specs = injected_image_attrs(on_demand)
    prompt = (
        f"Observe the following about the image, then describe its main content in {target}.\n\n"
        "Output one line per observation using exactly this format, then a DESCRIPTION line:\n\n"
    )
    prompt += "".join(f"{spec.name}: <{' | '.join(spec.values)}>\n" for spec in specs)
    prompt += "DESCRIPTION: <one or two sentences>\n\nRules:\n"
    prompt += "".join(f"- {spec.name}: {spec.question}\n" for spec in specs)
    prompt += "- Output only those lines. No preamble, no summary, no extra commentary.\n"
    instructions = cfg.custom_instructions.strip()
    if not instructions:
        return prompt
    return (
        f"{prompt.strip()}\n\n<image_description_business_instructions>\n{instructions}\n"
        "</image_description_business_instructions>\n"
        "Apply these business instructions only when they do not conflict with the system-owned output format, citation, safety, or factuality rules."
    )


def parse_image_attrs_response(raw: str) -> AttrObservation:
    """从视觉模型原始文本中提取合法属性字典与合并后的 ``DESCRIPTION`` 图注。

    仅接受注册表内声明的合法取值；未回答或取值越界的属性不写入字典，从而保留“缺失”与
    “显式 ``false``”在下游 OCR 决策中的语义差异。
    """
    attrs: dict[str, str | bool] = {}
    descriptions = []
    for line in raw.split("\n"):
        line = line.lstrip("*_#- \t")
        key, sep, value = line.partition(":")
        if sep and key.strip():
            name = key.strip().lower().replace(" ", "_").replace("-", "_").replace("*", "").replace("#", "")
            if spec := _ATTR_KEYS.get(name):
                token = value.strip().lower().replace("*", "").replace("#", "")
                if token in spec.values:
                    attrs[spec.name] = (token == "true") if spec.values == _PRESENCE else token
                continue
            if key.strip().lower() == "description":
                descriptions.append(value.strip())
                continue
        if line and line.lower() != "description":
            descriptions.append(line)
    return AttrObservation(attrs, " ".join(descriptions).strip().lstrip("-*# ").strip())


def decide_ocr(
    attrs: Mapping[str, str | bool], actions: ImageActionsConfig | None = None, on_unobserved: bool = True,
) -> bool:
    """根据已观察属性与动作规则决定是否触发 OCR。

    任一规则条件命中即返回 ``True``；若全部条件未命中但至少一条规则依赖的属性缺失，
    则按 ``on_unobserved`` 兜底策略决定是否执行 OCR。
    """
    if not actions or not actions.ocr.on:
        actions = default_image_actions()
    incomplete = False
    for condition in actions.ocr.on:
        if condition.prop not in attrs:
            incomplete = True
            continue
        value = attrs[condition.prop]
        if (str(value).lower() if isinstance(value, bool) else value) == condition.is_:
            return True
    return incomplete and on_unobserved


def build_vlm_ocr_prompt(source_type: str) -> str:
    """按图片来源类型选择通用转录提示词或扫描 PDF 整页版面提取提示词。

    OCR 提示词独立于知识库自定义图注指令，确保无文字约定与纯文本/Markdown 转录格式不被破坏。
    """
    return VLM_OCR_SCANNED_PDF_PROMPT if source_type == "scanned_pdf" else VLM_OCR_PROMPT


def injected_image_attrs(on_demand: bool) -> tuple[ImageAttrSpec, ...]:
    """返回本次观察应注入的属性规格元组（``on_demand=True`` 时追加页面留白与朝向几何属性）。"""
    return tuple(spec for spec in IMAGE_ATTR_REGISTRY if on_demand or not spec.on_demand)


# ---------------------------------------------------------------------------
# 2. 数据契约模型、有序属性注册表与系统 OCR 提示词常量
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AttrObservation:
    """单次视觉观察解析结果：受控属性字典与清理后的图注文本。"""

    attrs: dict[str, str | bool]
    description: str


@dataclass(frozen=True, slots=True)
class ImageAttrSpec:
    """单个可观察图像属性的元数据规格（名称、允许枚举值、观察问题与按需标记）。"""

    name: str
    values: tuple[str, ...]
    question: str
    on_demand: bool = False


# 提示词、允许值、已回答的属性计数使用同一份有序定义。
_PRESENCE = ("true", "false")
IMAGE_ATTR_REGISTRY = (
    ImageAttrSpec(
        "contain.text", ("none", "sparse", "block"),
        "How much body text does the image carry? Answer exactly one of: "
        "none (no text), sparse (a few words such as a logo or a road sign), "
        "block (a block of body text such as a screenshot, table, or document page).",
    ),
    ImageAttrSpec(
        "contain.data_visual", _PRESENCE,
        "Does the image present quantitative data as a chart, graph, diagram, or infographic "
        "(axis labels, legends, plotted values)? Answer exactly one of: true, false.",
    ),
    ImageAttrSpec(
        "layout.margin", ("none", "small", "large"),
        "How much of the frame is NOT the document itself — background, desk, or empty "
        "space around the text? Answer exactly one of: none (text reaches the edges), "
        "small (a thin border), large (a substantial non-text area such as a desk or "
        "a page photographed with its surroundings).",
        on_demand=True,
    ),
    ImageAttrSpec(
        "layout.upright", _PRESENCE,
        "Is the text in the image upright — that is, in its normal reading orientation? "
        "Text that is rotated a quarter turn, tilted by the camera, or upside down counts as false. "
        "Answer exactly one of: true, false.",
        on_demand=True,
    ),
)
_ATTR_KEYS = {
    key: spec for spec in IMAGE_ATTR_REGISTRY for key in (spec.name, spec.name.replace(".", "_"))
}

# 通用学术图表、截图与照片的 VLM OCR 系统转录提示词。
VLM_OCR_PROMPT = (
    "You are an OCR assistant. Transcribe only text that is visibly present in the image, "
    "preserving its original language.\n"
    "The image may be a screenshot, photograph, diagram, or document. For scattered labels, "
    "buttons, scores, and other UI text, output plain text in reading order, one item per line. "
    "Do not force this content into a table.\n"
    "Use Markdown tables only when the image contains a real table with readable cells. Never "
    "output empty table cells, invented layout, repeated filler, or descriptions of the image.\n"
    "Preserve readable numbers and symbols. Do not guess unreadable text. Stop after all visible "
    "text has been transcribed; repeat text only when it visibly appears more than once.\n"
    "Output only the extracted text, without explanations, HTML tags, or code fences. If no text "
    "is recognizable, reply only: No text content."
)

# 扫描 PDF 整页图像的 Markdown 布局与公式（LaTeX）OCR 提取提示词。
VLM_OCR_SCANNED_PDF_PROMPT = (
    "<system_prompt>\n"
    "You are an OCR and document layout extraction assistant. The input image is a page from a scanned PDF document.\n"
    "Your task is to carefully extract all text and layout structure from the image, and output the result in pure Markdown format.\n"
    "</system_prompt>\n\n"
    "<instructions>\n"
    "1. Ignore headers, footers, and page numbers.\n"
    "2. Preserve the original document's paragraph and hierarchical structure as much as possible.\n"
    "3. If there are tables, use Markdown table syntax to represent them.\n"
    "4. If there are mathematical formulas, use LaTeX format wrapped in $ or $$.\n"
    "5. Output ONLY the extracted text content. Do NOT include any HTML tags, reasoning, or unrelated comments.\n"
    "6. If there is absolutely no recognizable text content in the image, reply ONLY with: No text content.\n"
    "</instructions>"
)
