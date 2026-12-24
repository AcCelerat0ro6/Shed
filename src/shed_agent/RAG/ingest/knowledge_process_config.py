"""文献入库处理配置模型、字段级覆盖合并与入队预检模块。

本模块管理学术文献知识库及单篇文献入库时的全套处理配置，涵盖：
1. 支持的文献文件类型词表与当前允许导入集合（PDF / Markdown）；
2. 分块策略（``ChunkingConfig``）、PDF/文档解析引擎路由规则（``ParserEngineRule``）、
   视觉多模态理解（``VLMConfig``）、离线派生问题生成（``QuestionGenerationConfig``）与
   图片管线动作（``ImageProcessingConfig`` / ``ImageActionsConfig``）；
3. 知识库默认配置（``KnowledgeBase``）与单篇上传覆盖项（``KnowledgeProcessOverrides``）的
   字段级合并逻辑，生成单次任务不可变快照（``EffectiveProcessConfig``）并执行指令长度预检。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from ..chat_pipeline.qa_resolution import QAKnowledgeBase
from ..chunker import SplitterConfig, derive_parent_child_configs, normalize_splitter_config
from ..chunker.models import DEFAULT_SEPARATORS

if TYPE_CHECKING:
    from .knowledge import Knowledge


class FileType(StrEnum):
    """系统保留的完整文档文件类型词表。

    当前实际开放导入的类型由 ``IMPORT_FILE_TYPES`` 单独限定（PDF 与 Markdown）。
    """

    PDF = "pdf"
    MD = "md"
    MARKDOWN = "markdown"
    TXT = "txt"
    TEXT = "text"
    DOCX = "docx"
    DOC = "doc"
    DOCM = "docm"
    ODT = "odt"
    RTF = "rtf"
    EPUB = "epub"
    HTML = "html"
    HTM = "htm"
    MHTML = "mhtml"
    XMIND = "xmind"
    PNG = "png"
    JPG = "jpg"
    JPEG = "jpeg"
    GIF = "gif"
    BMP = "bmp"
    TIFF = "tiff"
    WEBP = "webp"
    CSV = "csv"
    XLSX = "xlsx"
    XLS = "xls"
    XLSM = "xlsm"
    ODS = "ods"
    PPTX = "pptx"
    PPT = "ppt"
    PPTM = "pptm"
    ODP = "odp"
    JSON = "json"
    UNKNOWN = "unknown"


# Markdown 文件扩展名集合与当前入库管线允许导入的文献类型集合。
MARKDOWN_TYPES = frozenset({FileType.MD, FileType.MARKDOWN})
IMPORT_FILE_TYPES = MARKDOWN_TYPES | {FileType.PDF}
SMART_OCR_PIPELINE_ID = "smartocr"


class _Config(BaseModel):
    """入库配置 Pydantic 基类：不可变、兼容别名字段且在校验错误中隐藏敏感输入。"""

    # 允许兼容旧版/新版元数据中的附加字段，同时隐藏输入值避免在校验错误中泄漏密钥。
    model_config = ConfigDict(frozen=True, populate_by_name=True, hide_input_in_errors=True)


class ParserEngineRule(_Config):
    """按文件扩展名指定文档解析引擎的路由规则。"""

    file_types: tuple[str, ...] = ()
    engine: str = ""
    xlsx_first_row_as_header: bool | None = None


class ChunkingConfig(_Config):
    """文献分块与解析路由配置。

    字段零值表示未显式覆盖（继承知识库或分块器默认值）；实际执行分块时统一经由
    ``normalize_splitter_config`` 补全有效窗口与分隔符。
    """

    chunk_size: int = 0
    chunk_overlap: int = 0
    separators: tuple[str, ...] = ()
    parser_engine_rules: tuple[ParserEngineRule, ...] = ()
    enable_parent_child: bool = False
    parent_chunk_size: int = 0
    child_chunk_size: int = 0
    strategy: str = ""
    token_limit: int = 0
    languages: tuple[str, ...] = ()
    table_metadata_instructions: str = ""

    def resolve_parser_engine_rule(self, file_type: str) -> ParserEngineRule | None:
        """按归一化文件类型查找首条匹配的解析引擎路由规则。"""
        ext = normalize_file_type(file_type)
        if ext:
            for rule in self.parser_engine_rules:
                if any(normalize_file_type(item) == ext for item in rule.file_types):
                    return rule
        return None

    def resolve_parser_engine(self, file_type: str) -> str:
        """解析指定文件类型应使用的解析引擎名称（PDF 未配置规则时默认 ``mineru_cloud``）。"""
        rule = self.resolve_parser_engine_rule(file_type)
        if rule:
            return rule.engine.strip().lower()
        return "mineru_cloud" if normalize_file_type(file_type) == FileType.PDF else ""


class VLMConfig(_Config):
    """图表与视觉内容理解所用的多模态大模型（VLM）配置。"""

    enabled: bool = False
    model_id: str = ""
    description_language: str = ""
    custom_instructions: str = ""
    model_name: str = ""
    base_url: str = ""
    api_key: str = Field(default="", repr=False)
    interface_type: str = ""

    def is_enabled(self) -> bool:
        """判断是否已启用多模态图注能力（通过已注册模型 ID 或自定义端点配置）。"""
        return bool((self.enabled and self.model_id) or (self.model_name and self.base_url))


class QuestionGenerationConfig(_Config):
    """文献正文块离线派生研究问题生成配置。"""

    model_id: str = ""
    enabled: bool = False
    question_count: int = 0
    custom_instructions: str = ""


class ImageAttrCondition(_Config):
    """图片属性触发条件（如包含成块文字或数据可视化图表）。"""

    prop: str
    is_: str = Field(alias="is")


class ImageOCRAction(_Config):
    """图片 OCR 动作的触发条件集合。"""

    on: tuple[ImageAttrCondition, ...] = ()


class ImageActionsConfig(_Config):
    """图片管线条件动作配置集合。"""

    ocr: ImageOCRAction = ImageOCRAction()


def default_image_actions() -> ImageActionsConfig:
    """构建默认的学术图表 OCR 触发策略（含块状文本或数据可视化图表时执行 OCR）。"""
    return ImageActionsConfig(ocr=ImageOCRAction(on=(
        ImageAttrCondition(prop="contain.text", is_="block"),
        ImageAttrCondition(prop="contain.data_visual", is_="true"),
    )))


class ImageProcessingConfig(_Config):
    """仅执行 SmartOCR。保留旧配置的管线名和观察开关字段以兼容已保存的知识库。"""

    model_id: str = ""
    image_actions: ImageActionsConfig | None = None
    image_attrs_enabled: bool = True
    image_pipeline_id: str = Field(default=SMART_OCR_PIPELINE_ID, alias="image_pipeline")
    image_pipeline_params: dict[str, Any] | None = None
    image_vector_enabled: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class KnowledgeBase(QAKnowledgeBase):
    """支持入库与检索双侧能力的文献知识库配置模型。

    继承 ``QAKnowledgeBase`` 的检索模型与通道能力；新建知识库默认采用 512/50 分块窗口，
    若显式传入空 ``ChunkingConfig()`` 则交由下游分块器按默认值补全。
    """

    chunking_config: ChunkingConfig = ChunkingConfig(chunk_size=512, chunk_overlap=50, separators=DEFAULT_SEPARATORS)
    vlm_config: VLMConfig = VLMConfig()
    question_generation_config: QuestionGenerationConfig | None = None
    image_processing_config: ImageProcessingConfig = field(default_factory=ImageProcessingConfig)

    def __post_init__(self) -> None:
        # 同步检索侧扁平开关（question_generation_enabled / image_vector_enabled），确保入库与检索一致。
        if self.question_generation_config is not None:
            object.__setattr__(self, "question_generation_enabled", self.question_generation_config.enabled)
        image = self.image_processing_config
        if self.image_vector_enabled and "image_vector_enabled" not in image.model_fields_set:
            image = image.model_copy(update={"image_vector_enabled": True})
            object.__setattr__(self, "image_processing_config", image)
        object.__setattr__(self, "image_vector_enabled", self.vector_enabled and image.image_vector_enabled)


class KnowledgeProcessOverrides(_Config):
    """单篇文献上传或重解析时可携带的稀疏处理覆盖项（持久化于 ``Knowledge.metadata``）。"""

    summary_enabled: bool | None = None
    parser_engine_rules: tuple[ParserEngineRule, ...] = ()
    chunking_config: ChunkingConfig | None = None
    enable_multimodel: bool | None = None
    vlm_config: VLMConfig | None = None
    question_generation_config: QuestionGenerationConfig | None = None
    image_attrs_enabled: bool | None = None
    image_pipeline_id: str | None = Field(default=None, alias="image_pipeline")
    image_pipeline_params: dict[str, Any] | None = None
    image_vector_enabled: bool | None = None
    image_actions: ImageActionsConfig | None = None
    parser_engine_overrides: dict[str, str] = Field(default_factory=dict, repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class EffectiveProcessConfig:
    """合并知识库默认配置与单篇覆盖项后生成的单次任务不可变生效快照。"""

    summary_enabled: bool = True
    chunking_config: ChunkingConfig = ChunkingConfig()
    enable_multimodel: bool = False
    vlm_config: VLMConfig = VLMConfig()
    question_generation_config: QuestionGenerationConfig = QuestionGenerationConfig()
    image_attrs_enabled: bool = True
    image_vector_enabled: bool = False
    image_actions: ImageActionsConfig = field(default_factory=default_image_actions)
    image_pipeline_id: str = SMART_OCR_PIPELINE_ID
    image_pipeline_params: dict[str, Any] | None = None


def resolve_process_config(
    kb: KnowledgeBase, overrides: KnowledgeProcessOverrides | None = None,
) -> EffectiveProcessConfig:
    """按字段级继承与覆盖规则生成单次入库任务生效快照，不修改原 ``KnowledgeBase``。

    Args:
        kb: 文献所属知识库配置。
        overrides: 可选的单篇文献处理覆盖项。

    Returns:
        可直接供转换、分块与多模态后处理消费的 ``EffectiveProcessConfig`` 快照。
    """
    opts = overrides or KnowledgeProcessOverrides()
    cc = merge_chunking_config(kb.chunking_config, opts.chunking_config)
    if opts.parser_engine_rules:
        cc = cc.model_copy(update={"parser_engine_rules": opts.parser_engine_rules})

    vlm = kb.vlm_config
    if opts.vlm_config is not None:
        vlm = opts.vlm_config.model_copy(update={
            "description_language": opts.vlm_config.description_language or vlm.description_language,
            "custom_instructions": opts.vlm_config.custom_instructions or vlm.custom_instructions,
        })

    questions = kb.question_generation_config or QuestionGenerationConfig(enabled=kb.question_generation_enabled)
    model = questions.model_id.strip() or kb.summary_model_id.strip()
    q = opts.question_generation_config or questions
    questions = q.model_copy(update={
        "model_id": q.model_id.strip() or model,
        "custom_instructions": q.custom_instructions or questions.custom_instructions,
    })

    image = kb.image_processing_config
    # 只在单篇文献提供 SmartOCR 参数时整体覆盖。历史手动管线设置不改变观察和 OCR 调度。
    params = _smartocr_params(image.image_pipeline_params)
    if opts.image_pipeline_params is not None:
        custom_params = _smartocr_params(opts.image_pipeline_params)
        if custom_params or not opts.image_pipeline_params:
            params = custom_params

    actions = default_image_actions()
    for custom in (image.image_actions, opts.image_actions):
        if custom and custom.ocr.on:
            actions = custom

    return EffectiveProcessConfig(
        summary_enabled=True if opts.summary_enabled is None else opts.summary_enabled,
        chunking_config=cc,
        enable_multimodel=kb.vlm_config.is_enabled() if opts.enable_multimodel is None else opts.enable_multimodel,
        vlm_config=vlm,
        question_generation_config=questions,
        image_vector_enabled=image.image_vector_enabled if opts.image_vector_enabled is None else opts.image_vector_enabled,
        image_actions=actions,
        image_pipeline_params=deepcopy(params),
    )


def resolve_file_import_process_config(
    kb: KnowledgeBase, file_type: str, overrides: KnowledgeProcessOverrides | None = None,
    enable_multimodel: bool | None = None,
) -> EffectiveProcessConfig:
    """文献导入入队前配置解析与类型校验。

    已有文献进入后台执行阶段时仅需调用 ``resolve_process_config``。
    """
    if normalize_file_type(file_type) not in IMPORT_FILE_TYPES:
        raise ValueError(f"unsupported file type: {file_type or 'unknown'}")
    return _resolve_upload_config(kb, overrides, enable_multimodel)


def apply_knowledge_process_overrides(
    kb: KnowledgeBase, knowledge: Knowledge, overrides: KnowledgeProcessOverrides | None,
    enable_multimodel: bool | None = None,
) -> EffectiveProcessConfig:
    """校验单篇处理覆盖配置，仅在全部校验通过后才写入 ``knowledge.metadata``。

    避免预检失败时意外污染或覆写文献原有的持久化配置。
    """
    eff = _resolve_upload_config(kb, overrides, enable_multimodel)
    if overrides is not None:
        knowledge.set_process_overrides(overrides)
    return eff


def validate_effective_process_overrides(eff: EffectiveProcessConfig) -> None:
    """校验自定义指令长度上限（4000 字符）。SmartOCR 总是先观察，无手动动作组合需要校验。"""
    for label, value in (
        ("table metadata", eff.chunking_config.table_metadata_instructions),
        ("image", eff.vlm_config.custom_instructions),
        ("question generation", eff.question_generation_config.custom_instructions),
    ):
        if len(value) > 4000:
            raise ValueError(f"{label} instructions exceeds 4000 characters")


def build_splitter_config_from_chunking(cc: ChunkingConfig) -> SplitterConfig:
    """将入库 ``ChunkingConfig`` 转换为规范化的分块引擎 ``SplitterConfig``。"""
    return normalize_splitter_config(SplitterConfig(
        chunk_size=cc.chunk_size, chunk_overlap=cc.chunk_overlap, separators=list(cc.separators),
        strategy=cc.strategy, token_limit=cc.token_limit, languages=list(cc.languages),
    ))


def build_parent_child_configs(cc: ChunkingConfig, base: SplitterConfig) -> tuple[SplitterConfig, SplitterConfig]:
    """基于基础分块配置派生双层检索所需的 ``(父块配置, 子块配置)``。"""
    return derive_parent_child_configs(base, cc.parent_chunk_size, cc.child_chunk_size)


def merge_chunking_config(base: ChunkingConfig, override: ChunkingConfig | None) -> ChunkingConfig:
    """按稀疏覆盖规则合并分块配置。

    除 ``enable_parent_child`` 按显式布尔值快照覆盖（允许显式关闭）外，其余字段零值表示继承基线。
    """
    if override is None:
        return base
    # 唯有父子分块开关按完整快照语义处理（显式 False 可关闭）；其余零值代表继承知识库配置。
    changes = {key: value for key, value in override if value or key == "enable_parent_child"}
    return base.model_copy(update=changes)


def normalize_file_type(value: str) -> str:
    """将文件扩展名或常见 MIME 类型归一化为小写标准类型标识符。"""
    ext = value.strip().lower().removeprefix(".")
    return {"application/pdf": "pdf", "text/markdown": "md"}.get(ext, ext)


def _smartocr_params(params: dict[str, Any] | None) -> dict[str, Any] | None:
    prefix = SMART_OCR_PIPELINE_ID + "."
    return {key: value for key, value in (params or {}).items() if key.startswith(prefix)} or None


def _resolve_upload_config(
    kb: KnowledgeBase, overrides: KnowledgeProcessOverrides | None, enable_multimodel: bool | None,
) -> EffectiveProcessConfig:
    """合并上传请求参数并在存在覆盖项时执行约束校验。"""
    eff = resolve_process_config(kb, overrides)
    if enable_multimodel is not None and (overrides is None or overrides.enable_multimodel is None):
        eff = replace(eff, enable_multimodel=enable_multimodel)
    if overrides is not None:
        validate_effective_process_overrides(eff)
    return eff
