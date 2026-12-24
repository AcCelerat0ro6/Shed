"""文献深度调研助手自适应分块引擎子包。

本子包提供完整的学术文献结构化切分与双层父子检索索引构建能力，核心分层架构如下：
1. **策略编排与校验层**（``strategy`` / ``profiler`` / ``validator`` / ``backend``）：
   对输入文献执行结构画像（标题密度、代码块/表格占比、语种特征），自动在三级切分策略间择优，
   校验产出的块长分布与覆盖率并在异常时触发策略降级，支持父子两级索引组装与可插拔后端切换；
2. **三级切分引擎层**（``heading_splitter`` / ``heuristic_splitter`` / ``splitter``）：
   - Tier 1：基于 Markdown ATX 标题层级切分并注入多级章节面包屑（``context_header``）；
   - Tier 2：基于编号小节、中英文章节词、换页符、空行等启发式边界贪心装箱；
   - Tier 3：基于保护区间与分隔符优先级的递归切分，内置跨块长表格表头续接与语义重叠；
3. **原子保护、预算与底层支撑层**（``units`` / ``overlap`` / ``budget`` / ``header_tracker`` /
   ``heading_hierarchy`` / ``fenced_code`` / ``patterns`` / ``language`` / ``tokens`` / ``models``）：
   保护 LaTeX 块级公式、代码块、表格与链接不被腰斩，控制最终向量化 Token 字符预算并维护无损原文坐标。
"""

from .backend import SplitterBackend, WeKnoraSplitterBackend, use_splitter_backend
from .budget import token_budget_language
from .heading_hierarchy import HeadingHierarchy
from .heading_splitter import (
    HeadingBoundary,
    SectionBreadcrumb,
    find_heading_boundaries,
    findHeadingBoundaries,
    split_by_headings,
    split_by_headings_impl,
    splitByHeadingsImpl,
)
from .heuristic_splitter import (
    Boundary,
    allRuneIndices,
    appendChunk,
    appendOversizeBlock,
    applyOverlapAligned,
    dropBoundsInsideSpans,
    find_heuristic_boundaries,
    findHeuristicBoundaries,
    split_by_heuristics,
    split_by_heuristics_impl,
    splitByHeuristicsImpl,
)
from .language import LANG_CHINESE, LANG_ENGLISH, LANG_MIXED, detect_language
from .models import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChildChunk,
    Chunk,
    ParentChildResult,
    SplitterConfig,
    default_config,
)
from .patterns import chapter_patterns_for_langs, sentence_separators
from .profiler import DocProfile, StrategyTier, profile_document, select_strategy
from .splitter import split_text, split_text_parent_child
from .strategy import (
    STRATEGY_AUTO,
    STRATEGY_HEADING,
    STRATEGY_HEURISTIC,
    STRATEGY_LEGACY,
    STRATEGY_RECURSIVE,
    DeriveParentChildConfigs,
    Diagnostics,
    NormalizeLineEndings,
    NormalizeSplitterConfig,
    Split,
    SplitParentChild,
    SplitParentChildWithDiagnostics,
    SplitText,
    SplitWithDiagnostics,
    TierRejection,
    derive_parent_child_configs,
    merge_breadcrumbs,
    mergeBreadcrumbs,
    normalize_line_endings,
    normalize_splitter_config,
    run_tier,
    runTier,
    split,
    split_parent_child,
    split_parent_child_with_diagnostics,
    split_with_diagnostics,
)
from .tokens import approx_token_count, approx_token_count_from_rune_len, chars_for_token_limit
from .units import Span, protected_spans, protectedSpans, protectedSpansRune
from .validator import ValidationResult, validate_chunks

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "LANG_CHINESE",
    "LANG_ENGLISH",
    "LANG_MIXED",
    "STRATEGY_AUTO",
    "STRATEGY_HEADING",
    "STRATEGY_HEURISTIC",
    "STRATEGY_LEGACY",
    "STRATEGY_RECURSIVE",
    "Boundary",
    "ChildChunk",
    "Chunk",
    "DeriveParentChildConfigs",
    "Diagnostics",
    "DocProfile",
    "HeadingBoundary",
    "HeadingHierarchy",
    "NormalizeLineEndings",
    "NormalizeSplitterConfig",
    "ParentChildResult",
    "SectionBreadcrumb",
    "Span",
    "Split",
    "SplitParentChild",
    "SplitParentChildWithDiagnostics",
    "SplitText",
    "SplitWithDiagnostics",
    "SplitterBackend",
    "SplitterConfig",
    "StrategyTier",
    "TierRejection",
    "ValidationResult",
    "WeKnoraSplitterBackend",
    "allRuneIndices",
    "appendChunk",
    "appendOversizeBlock",
    "applyOverlapAligned",
    "approx_token_count",
    "approx_token_count_from_rune_len",
    "chapter_patterns_for_langs",
    "chars_for_token_limit",
    "default_config",
    "derive_parent_child_configs",
    "detect_language",
    "dropBoundsInsideSpans",
    "find_heading_boundaries",
    "find_heuristic_boundaries",
    "findHeadingBoundaries",
    "findHeuristicBoundaries",
    "merge_breadcrumbs",
    "mergeBreadcrumbs",
    "normalize_line_endings",
    "normalize_splitter_config",
    "profile_document",
    "protected_spans",
    "protectedSpans",
    "protectedSpansRune",
    "run_tier",
    "runTier",
    "select_strategy",
    "sentence_separators",
    "split",
    "split_by_headings",
    "split_by_headings_impl",
    "split_by_heuristics",
    "split_by_heuristics_impl",
    "splitByHeadingsImpl",
    "splitByHeuristicsImpl",
    "split_parent_child",
    "split_parent_child_with_diagnostics",
    "split_text",
    "split_text_parent_child",
    "split_with_diagnostics",
    "token_budget_language",
    "use_splitter_backend",
    "validate_chunks",
]
