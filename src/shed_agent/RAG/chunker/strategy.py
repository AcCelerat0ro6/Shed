"""学术文献自适应分层分块与父子双层切分的统一编排入口。

本模块是分块子包的顶层门面，面向文献入库管线提供单层自适应切分（``split``）与
父子双层切分（``split_parent_child``）能力：
1. 策略路由与自动降级：在 ``auto`` 模式下先由 ``profile_document`` 扫描论文结构信号，
   按 ``HEADING（标题层级） -> HEURISTIC（结构启发式） -> LEGACY（递归保护）`` 顺序依次尝试；
2. 质量校验与预算执行：每层切分结果先按嵌入模型 ``token_limit`` 强制执行字符预算，
   再经 ``validate_chunks`` 检验是否存在空切、巨块或碎片爆炸，不通过则记录拒因并自动回退下一层；
3. 父子双层装配：支持独立配置宽上下文父块（默认 4096 字符）与细粒度索引子块（默认 384 字符，
   20% 重叠），仅对子块施加嵌入 Token 上限，并在衔接处智能去重父子章节面包屑路径。
"""

import logging
from dataclasses import dataclass, field

from .backend import current_splitter_backend
from .budget import enforce_chunk_budget, token_rune_budget
from .models import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SEPARATORS,
    TRIM_SPACE,
    Chunk,
    ParentChildResult,
    SplitterConfig,
    copy_splitter_config,
)
from .profiler import DocProfile, StrategyTier, profile_document, select_strategy
from .splitter import assemble_parent_child, split_text
from .validator import validate_chunks

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 策略标识常量与诊断追踪模型
# ---------------------------------------------------------------------------

STRATEGY_AUTO = "auto"
STRATEGY_HEADING = "heading"
STRATEGY_HEURISTIC = "heuristic"
STRATEGY_RECURSIVE = "recursive"
STRATEGY_LEGACY = "legacy"


@dataclass(slots=True)
class TierRejection:
    """记录自适应分块链中某一策略层被质量校验器驳回的原因。"""

    tier: StrategyTier
    reason: str


@dataclass(slots=True)
class Diagnostics:
    """分块决策诊断快照，供入库预览与策略调优使用（父子双层切分时仅记录父块阶段决策）。"""

    selected_tier: StrategyTier = StrategyTier.LEGACY
    tier_chain: list[StrategyTier] = field(default_factory=list)
    rejected: list[TierRejection] = field(default_factory=list)
    profile: DocProfile | None = None


# ---------------------------------------------------------------------------
# 核心公开分块与配置派生入口
# ---------------------------------------------------------------------------


def split(text: str, cfg: SplitterConfig) -> list[Chunk]:
    """按配置执行自适应分层分块（零诊断开销路径，直接返回最终分块列表）。"""
    return _split(text, cfg, None)


def split_with_diagnostics(text: str, cfg: SplitterConfig) -> tuple[list[Chunk], Diagnostics]:
    """执行自适应分层分块，并同步返回文档画像、尝试链、淘汰原因与最终入选层诊断信息。"""
    diag = Diagnostics()
    return _split(text, cfg, diag), diag


def split_parent_child(text: str, parent_cfg: SplitterConfig, child_cfg: SplitterConfig) -> ParentChildResult:
    """执行父子双层分块：先切出宽上下文父块，再对每段父块独立画像并切出细粒度索引子块。"""
    result, _ = _split_parent_child(text, parent_cfg, child_cfg, with_diagnostics=False)
    return result


def split_parent_child_with_diagnostics(
    text: str,
    parent_cfg: SplitterConfig,
    child_cfg: SplitterConfig,
) -> tuple[ParentChildResult, Diagnostics]:
    """执行父子双层分块，并返回父块阶段的策略诊断信息。"""
    result, diag = _split_parent_child(text, parent_cfg, child_cfg, with_diagnostics=True)
    assert diag is not None
    return result, diag


def derive_parent_child_configs(
    base: SplitterConfig,
    parent_size: int = 0,
    child_size: int = 0,
) -> tuple[SplitterConfig, SplitterConfig]:
    """基于基础入库配置派生父块与子块两套独立 ``SplitterConfig``。

    默认父块大小为 4096 字符、子块大小为 384 字符（重叠率为 20%）；
    仅子块继承 ``base.token_limit``（因为只有子块会直接送入向量嵌入模型编码）。
    """
    if parent_size <= 0:
        parent_size = 4096
    if child_size <= 0:
        child_size = 384
    parent = SplitterConfig(
        chunk_size=parent_size,
        chunk_overlap=base.chunk_overlap,
        separators=list(base.separators),
        strategy=base.strategy,
        languages=list(base.languages),
    )
    child = SplitterConfig(
        chunk_size=child_size,
        chunk_overlap=child_size // 5,
        separators=list(base.separators),
        strategy=base.strategy,
        token_limit=base.token_limit,
        languages=list(base.languages),
    )
    return parent, child


def normalize_splitter_config(cfg: SplitterConfig) -> SplitterConfig:
    """在派生父子配置或执行切分前，为未指定字段补齐标准入库默认大小、重叠度与分隔符。"""
    cfg = default_chunk_size_and_overlap(cfg)
    if not cfg.separators:
        cfg.separators = list(DEFAULT_SEPARATORS)
    return cfg


def normalize_line_endings(text: str) -> str:
    """可选入库预处理：将 ``CRLF`` 与孤立 ``CR`` 统一规范为 ``LF``（需与来源索引保持同一文本）。"""
    if "\r" not in text:
        return text
    return text.replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------------------------
# 策略链解析、配置约束与面包屑衔接工具
# ---------------------------------------------------------------------------


def resolve_chain_with_profile(text: str, cfg: SplitterConfig) -> tuple[list[StrategyTier], DocProfile | None]:
    """根据配置中的策略提示决定待尝试的分层候选链，仅在 ``auto`` 或未识别策略时扫描文档画像。"""
    if cfg.strategy == STRATEGY_HEADING:
        return [StrategyTier.HEADING, StrategyTier.LEGACY], None
    if cfg.strategy == STRATEGY_HEURISTIC:
        return [StrategyTier.HEURISTIC, StrategyTier.LEGACY], None
    if cfg.strategy in (STRATEGY_RECURSIVE, STRATEGY_LEGACY, ""):
        return [StrategyTier.LEGACY], None
    # "auto" 与未识别的策略名称统一触发文档画像分析，自动决策分层回退链。
    profile = profile_document(text)
    return select_strategy(profile), profile


def run_tier(tier: StrategyTier, text: str, cfg: SplitterConfig, profile: DocProfile | None) -> list[Chunk] | None:
    """将单层切分委托给当前作用域内生效的 ``SplitterBackend``，并隔离可变配置副本。"""
    return current_splitter_backend().run_tier(tier, text, copy_splitter_config(cfg), profile)


def ensure_defaults(cfg: SplitterConfig) -> SplitterConfig:
    """规范化配置并叠加运行期安全收紧：若 ``token_limit`` 对应字符预算更小则下调块大小，且重叠不超过块大小的一半。"""
    cfg = normalize_splitter_config(cfg)
    if cfg.token_limit > 0:
        budget = token_rune_budget(cfg)
        if 0 < budget < cfg.chunk_size:
            cfg.chunk_size = budget
    if cfg.chunk_size > 0 and cfg.chunk_overlap > cfg.chunk_size // 2:
        cfg.chunk_overlap = cfg.chunk_size // 2
    return cfg


def default_chunk_size_and_overlap(cfg: SplitterConfig) -> SplitterConfig:
    """为未设置的 ``chunk_size`` 及负值（或同未设置大小时的 0）``chunk_overlap`` 填充默认值。"""
    cfg = copy_splitter_config(cfg)
    size_unset = cfg.chunk_size <= 0
    if size_unset:
        cfg.chunk_size = DEFAULT_CHUNK_SIZE
    if cfg.chunk_overlap < 0 or (cfg.chunk_overlap == 0 and size_unset):
        cfg.chunk_overlap = DEFAULT_CHUNK_OVERLAP
    return cfg


def merge_breadcrumbs(parent: str, child: str) -> str:
    """拼接父块与子块的 Markdown 章节面包屑路径，并在衔接处去重完全一致的首尾标题行。"""
    if not parent:
        return child
    if not child:
        return parent
    parent_last = parent.rsplit("\n", 1)[-1]
    child_first, newline, rest = child.partition("\n")
    if parent_last.strip(TRIM_SPACE) == child_first.strip(TRIM_SPACE):
        if not newline:
            return parent
        child = rest
    return parent + "\n" + child


# ---------------------------------------------------------------------------
# 内部编排实现与兼容导出别名
# ---------------------------------------------------------------------------


def _split(text: str, cfg: SplitterConfig, diag: Diagnostics | None) -> list[Chunk]:
    """按候选链逐层尝试切分、执行预算裁剪与质量校验，全部驳回时采用末层非空结果或兜底递归切分。"""
    if not text:
        return []
    cfg = ensure_defaults(cfg)
    chain, profile = resolve_chain_with_profile(text, cfg)
    total_chars = len(text)
    budget = token_rune_budget(cfg)
    if diag is not None:
        diag.tier_chain = chain
        diag.profile = profile

    last_out: list[Chunk] | None = None
    for i, tier in enumerate(chain):
        chunks = run_tier(tier, text, cfg, profile)
        if budget > 0 and chunks is not None:
            chunks = enforce_chunk_budget(chunks, budget)
        validation = validate_chunks(chunks, total_chars, cfg.chunk_size)
        if validation.ok and chunks is not None:
            if diag is not None:
                diag.selected_tier = tier
            return chunks
        if diag is not None:
            diag.rejected.append(TierRejection(tier, validation.reason))
        _logger.debug("chunker: tier %s rejected: %s", tier, validation.reason)
        if tier == StrategyTier.LEGACY and i == len(chain) - 1:
            last_out = chunks
    if last_out is not None:
        # 末层 LEGACY 返回了非 None 列表（含空列表 []）时直接采用，不再触发防御性二次 SplitText 调用。
        if diag is not None:
            diag.selected_tier = StrategyTier.LEGACY
        return last_out
    return split_text(text, cfg)


def _split_parent_child(
    text: str,
    parent_cfg: SplitterConfig,
    child_cfg: SplitterConfig,
    *,
    with_diagnostics: bool,
) -> tuple[ParentChildResult, Diagnostics | None]:
    """先用父配置切分全文，再对每个父块正文独立运行 ``split`` 产出子块并合并章节面包屑。"""
    parent_cfg = ensure_defaults(parent_cfg)
    child_cfg = ensure_defaults(child_cfg)
    if with_diagnostics:
        parents, diag = split_with_diagnostics(text, parent_cfg)
    else:
        parents, diag = split(text, parent_cfg), None
    # 子块切分始终在单个父块正文上独立调用 split（包括 auto 策略），互不干扰。
    return assemble_parent_child(parents, child_cfg, split, merge_breadcrumbs), diag


# 保留原驼峰与首字母大写入口别名，兼容跨语言接口命名习惯的调用方。
Split = split
SplitParentChild = split_parent_child
DeriveParentChildConfigs = derive_parent_child_configs
SplitWithDiagnostics = split_with_diagnostics
SplitParentChildWithDiagnostics = split_parent_child_with_diagnostics
NormalizeSplitterConfig = normalize_splitter_config
NormalizeLineEndings = normalize_line_endings
mergeBreadcrumbs = merge_breadcrumbs
runTier = run_tier
SplitText = split_text
