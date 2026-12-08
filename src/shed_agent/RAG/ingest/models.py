"""Inputs and outputs of PDF preparation, before chunking."""

from __future__ import annotations

from dataclasses import dataclass

from ..search import SourceLocator

BBox = tuple[float, float, float, float]


class PDFParseError(ValueError):
    """The input could not be prepared as a PDF."""


class EncryptedPDFError(PDFParseError):
    """The PDF requires a nonempty password."""


class EmptyPDFError(PDFParseError):
    """The PDF has no pages."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PDFParseOptions:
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

    def __post_init__(self) -> None:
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
class SourceBlock:
    """A half-open Unicode code point range in Markdown."""

    start: int
    end: int
    locator: SourceLocator


@dataclass(frozen=True, slots=True, kw_only=True)
class ExtractedImage:
    ref_path: str
    image_bytes: bytes
    mime_type: str
    sha256: str
    page: int
    bbox: BBox | None
    image_source_type: str
    caption_hint: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredImage:
    original_ref: str
    serving_url: str
    mime_type: str
    sha256: str
    image_source_type: str
    caption_hint: str = ""
    source_locators: tuple[SourceLocator, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedPDFDocument:
    markdown: str
    source_blocks: tuple[SourceBlock, ...]
    images: tuple[StoredImage, ...]
    file_hash: str
    metadata: dict[str, object]
