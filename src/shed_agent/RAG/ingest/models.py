"""学术 PDF 解析与文献入库前处理的核心数据模型与异常层次。

本模块定义 MinerU 云端解析引擎与本地 PyMuPDF 解析引擎共同遵循的标准输入配置
（``PDFParseOptions``）和统一输出契约（``PreparedPDFDocument``、``SourceBlock``、
``ExtractedImage``、``StoredImage``），使下游图片解析器、自适应分块器与引文高亮
定位索引完全屏蔽底层解析后端的差异。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..retrieval.search import SourceLocator
from ..settings import PDFParserBackend, PDFParserSettings

if TYPE_CHECKING:
    from .source_index import SourceIndex

# 轴对齐矩形边界框 (x0, y0, x1, y1)；在 SourceLocator 中归一化至 [0, 1] 展示坐标系。
BBox = tuple[float, float, float, float]


class PDFParseError(ValueError):
    """PDF 文献无法完成解析或预处理的基础异常类。"""


class PDFInputError(PDFParseError):
    """原始 PDF 字节未通过魔数、体积或内容哈希校验，重试相同输入无法恢复。"""


class EncryptedPDFError(PDFParseError):
    """目标 PDF 已加密且需要非空访问密码，无法直接解析。"""


class EmptyPDFError(PDFParseError):
    """目标 PDF 不包含任何有效页面。"""


@dataclass(frozen=True, slots=True, kw_only=True)
class PDFParseOptions:
    """学术 PDF 解析全链路控制选项。

    同时承载本地 PyMuPDF 启发式版面分析参数（扫描页识别、双栏容差、参考文献/附录裁剪、
    嵌入式位图与矢量图表裁剪阈值）以及 MinerU 云端 API v4 分支开关与覆盖配置。
    """

    force_scanned: bool = False
    scan_image_area_ratio: float = 0.5
    scan_min_chars_per_page: int = 10
    low_text_image_ratio: float = 0.1
    render_dpi: int = 150
    jpeg_quality: int = 85
    render_max_edge: int = 2048

    column_mid_tolerance_pt: float = 5.0
    full_width_min_ratio: float = 0.45
    filter_hidden_text: bool = True
    normalize_nfkc: bool = True
    detect_headings: bool = True
    exclude_references: bool = True
    exclude_appendix: bool = True
    strip_repeating_edges: bool = True

    extract_embedded_images: bool = False
    embed_min_pixels: int = 80
    embed_min_area_ratio: float = 0.01
    embed_repeat_page_frac: float = 0.5
    embed_max_images: int = 50
    render_vector_figures: bool = False
    strip_chart_text_debris: bool = True
    min_chart_area_ratio: float = 0.015
    max_chart_area_ratio: float = 0.42
    max_figure_height_ratio: float = 0.38

    # 解析后端分支开关：None 表示读取环境变量/默认配置（默认主力为 "mineru"），显式传 "pymupdf" 可切回本地引擎。
    parser: PDFParserBackend | None = None
    mineru_api_token: str | None = field(default=None, repr=False)
    mineru_base_url: str | None = None
    mineru_model_version: str | None = None
    mineru_language: str | None = None
    mineru_enable_formula: bool = True
    mineru_enable_table: bool = True
    mineru_poll_interval_sec: float | None = None
    mineru_timeout_sec: float | None = None
    mineru_env_file: str | Path | None = None
    mineru_auto_discover: bool = True
    # DocReader 模式在 ZIP 落盘前提前过滤图标，并将内联 Base64 图片留交后续 ImageResolver 统一处理。
    doc_reader_mode: bool = False

    @classmethod
    def from_settings(cls, settings: PDFParserSettings) -> PDFParseOptions:
        """固定服务启动时的解析配置，单次请求仍可覆盖允许的参数。"""
        cfg = settings.mineru
        return cls(
            parser=settings.backend, mineru_auto_discover=False, mineru_api_token=cfg.api_token,
            mineru_base_url=cfg.base_url, mineru_model_version=cfg.model_version, mineru_language=cfg.language,
            mineru_poll_interval_sec=cfg.poll_interval_sec, mineru_timeout_sec=cfg.timeout_sec,
        )

    def __post_init__(self) -> None:
        if self.parser is not None and self.parser not in ("mineru", "pymupdf"):
            raise ValueError("parser must be 'mineru' or 'pymupdf'")
        if self.mineru_poll_interval_sec is not None and self.mineru_poll_interval_sec <= 0:
            raise ValueError("mineru_poll_interval_sec must be positive")
        if self.mineru_timeout_sec is not None and self.mineru_timeout_sec <= 0:
            raise ValueError("mineru_timeout_sec must be positive")
        if min(self.render_dpi, self.render_max_edge, self.embed_min_pixels) <= 0:
            raise ValueError("render DPI, maximum edge and minimum embedded-image size must be positive")
        if not 1 <= self.jpeg_quality <= 95:
            raise ValueError("JPEG quality must be in [1, 95]")
        if min(self.scan_min_chars_per_page, self.embed_max_images, self.column_mid_tolerance_pt) < 0:
            raise ValueError("text threshold, image limit and column tolerance cannot be negative")
        ratios = (
            self.scan_image_area_ratio, self.low_text_image_ratio, self.full_width_min_ratio,
            self.embed_min_area_ratio, self.embed_repeat_page_frac, self.max_figure_height_ratio,
        )
        if not all(0 <= ratio <= 1 for ratio in ratios) or not 0 <= self.min_chart_area_ratio <= self.max_chart_area_ratio <= 1:
            raise ValueError("page and image ratios must be in [0, 1] with ordered chart bounds")


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedPDFDocument:
    """PDF 解析与本地原件/图片托管完成后的标准化预分块文档对象。

    - ``source_blocks`` 保留解析器原始块边界；
    - ``locator_blocks`` 返回用于引文高亮与传输序列化的最细粒度定位块集合（优先取 ``source_index.blocks``）。
    """

    markdown: str
    source_blocks: tuple[SourceBlock, ...]
    images: tuple[StoredImage, ...]
    file_hash: str
    metadata: dict[str, object]
    # source_blocks 反映解析器输出边界；locator_blocks 用于下游引文定位与序列化输出。
    source_index: SourceIndex | None = field(default=None, repr=False, compare=False)

    @property
    def locator_blocks(self) -> tuple[SourceBlock, ...]:
        """返回供引文溯源与线协议导出使用的定位块序列。"""
        return self.source_index.blocks if self.source_index is not None else self.source_blocks


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceBlock:
    """Markdown 文本中的一个半开 Unicode 码点区间及其对应的原件定位器。"""

    start: int
    end: int
    locator: SourceLocator


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredImage:
    """已完成持久化托管、携带 ``local://`` 访问地址及源码定位的文献图表元数据。"""

    original_ref: str
    serving_url: str
    mime_type: str
    sha256: str = ""
    image_source_type: str = ""
    caption_hint: str = ""
    source_locators: tuple[SourceLocator, ...] = ()
    inline: bool = False
    newly_stored: bool = False
    skip_multimodal: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ExtractedImage:
    """解析阶段从 PDF 或 MinerU 压缩包提取、尚未完成持久化映射的原始图片资产。"""

    ref_path: str
    image_bytes: bytes
    mime_type: str
    sha256: str
    page: int
    bbox: BBox | None
    image_source_type: str
    caption_hint: str = ""
