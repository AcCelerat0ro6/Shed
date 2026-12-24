"""Markdown 标题层级切分引擎（Tier 1）。

面向结构规范的学术文献 Markdown（如 MinerU/Marker 转换后的论文、技术报告与综述文档），
本模块按主标题级别划分章节边界，在保留正文原始标题的前提下，于元数据 ``context_header``
中注入完整的章节面包屑路径，便于文献深度调研中的跨节溯源与精准引用。

典型执行流程：
1. 依据文档画像确定主切分标题级别（``dominant_heading_level``）；
2. 跳过围栏代码块扫描全篇，提取主级别标题作为章节切分边界；
3. 对单节容量未超限的章节整体成块；对超长章节递归委托 Tier 3 细分并按子块偏移还原当前活跃子标题面包屑；
4. 合并同一祖先标题路径下相邻的过短碎片块，避免检索粒度过于零碎。
"""

from collections.abc import Iterator
from dataclasses import replace
from typing import NamedTuple

from .fenced_code import MarkdownFence
from .heading_hierarchy import HeadingHierarchy
from .models import Chunk, SplitterConfig
from .patterns import MARKDOWN_HEADING_PATTERN
from .profiler import DocProfile, profile_document
from .splitter import split_text


class HeadingBoundary(NamedTuple):
    """章节切分边界，记录章节在原文中的字符偏移与原始标题行。

    ``line`` 为空字符串时表示位于首个主标题之前的导言区（preamble）。
    """

    rune_start: int
    line: str = ""


class SectionBreadcrumb(NamedTuple):
    """章节内部自指定相对偏移（含）起生效的标题面包屑快照。"""

    rune_start: int
    breadcrumb: str


def split_by_headings_impl(text: str, cfg: SplitterConfig, profile: DocProfile | None = None) -> list[Chunk]:
    """执行 Tier 1 Markdown 标题层级切分。

    与上游策略编排约定一致：配置默认值补全、最终向量化预算截断及输出校验均归属于
    顶层 ``split`` 编排函数；若外部直接调用本函数，可配合 ``default_config()`` 获取默认入库配置。

    Args:
        text: 待切分的文献全文。
        cfg: 切分配置（主要使用 ``chunk_size`` 及递归细分的分隔符/重叠参数）。
        profile: 可选的预计算文档画像；未提供时自动调用 ``profile_document`` 生成。

    Returns:
        携带章节面包屑（``context_header``）与精确原文偏移的文本块列表。
    """
    if not text:
        return []
    if profile is None:
        profile = profile_document(text)
    primary_level = profile.dominant_heading_level()
    if primary_level == 0:
        return split_text(text, cfg)
    bounds = find_heading_boundaries(text, primary_level)
    if len(bounds) <= 1:
        return split_text(text, cfg)

    hierarchy = HeadingHierarchy()
    out: list[Chunk] = []
    for i, boundary in enumerate(bounds):
        start = boundary.rune_start
        end = bounds[i + 1].rune_start if i + 1 < len(bounds) else len(text)
        if boundary.line:
            hierarchy.observe(boundary.line)
        # 在将实时标题栈推进至本节末尾之前，先捕获节首状态快照供本节及子块回放使用。
        breadcrumb = hierarchy.breadcrumb_with_hashes()
        section_start = hierarchy.copy()
        section = text[start:end]
        observe_sub_headings(section, primary_level, hierarchy)
        if not section:
            continue

        # 即使面包屑为空，容量判定仍预留 2 个换行分隔符字符，保持与上下文拼接格式一致。
        if len(breadcrumb) + 2 + len(section) <= cfg.chunk_size:
            out.append(Chunk(section, breadcrumb, len(out), start, end))
            continue

        # 使用完整窗口配置递归细分超长章节，再按每个子块的起始偏移还原活跃子标题面包屑；
        # 最终的向量化 Token 预算收敛由顶层策略编排器统一执行。
        entries = section_breadcrumbs(section, primary_level, section_start)
        for sub in split_text(section, cfg):
            header = breadcrumb_at_offset(entries, sub.start, breadcrumb)
            out.append(Chunk(sub.content, header, len(out), start + sub.start, start + sub.end))

    return coalesce_tiny_chunks(out, cfg.chunk_size)


def find_heading_boundaries(text: str, primary_level: int) -> list[HeadingBoundary]:
    """扫描文本并收集级别不超过 ``primary_level`` 的主标题切分边界。

    结果始终覆盖偏移 0：若首行即为合格主标题，则直接替换初始导言哨兵；
    否则保留偏移 0 的空标题哨兵以承载前置摘要或导言内容。

    Args:
        text: 文献原文。
        primary_level: 作为主切分粒度的最大标题层级（1~6）。

    Returns:
        按字符偏移升序排列的章节边界列表。
    """
    bounds = [HeadingBoundary(0)]
    if not text:
        return bounds
    for pos, level, line in _headings(text):
        if 1 <= level <= primary_level:
            if pos > 0:
                bounds.append(HeadingBoundary(pos, line))
            else:
                bounds[0] = HeadingBoundary(0, line)
    return bounds


def section_breadcrumbs(section: str, primary_level: int, seed: HeadingHierarchy) -> list[SectionBreadcrumb]:
    """基于节首标题栈副本回放章节内部的更深层子标题，构建偏移到面包屑的时间线。

    Args:
        section: 单个主章节的文本片段。
        primary_level: 主切分标题层级，仅观测严格深于该层级的子标题。
        seed: 节首时刻的标题栈快照（内部复制，不修改调用方状态）。

    Returns:
        按章节内相对偏移升序排列的 ``SectionBreadcrumb`` 列表。
    """
    hierarchy = seed.copy()
    entries = [SectionBreadcrumb(0, hierarchy.breadcrumb_with_hashes())]
    for pos, level, line in _headings(section):
        if level > primary_level:
            hierarchy.observe(line)
            entries.append(SectionBreadcrumb(pos, hierarchy.breadcrumb_with_hashes()))
    return entries


def breadcrumb_at_offset(entries: list[SectionBreadcrumb], offset: int, fallback: str) -> str:
    """查询指定章节相对偏移处生效的最新标题面包屑。

    Args:
        entries: 按 ``rune_start`` 升序排列的面包屑时间线。
        offset: 子块在当前章节内的起始字符偏移。
        fallback: 未命中任何记录时的回退面包屑文本。

    Returns:
        该偏移处对应的标题面包屑字符串。
    """
    breadcrumb = fallback
    for entry in entries:
        if entry.rune_start > offset:
            break
        breadcrumb = entry.breadcrumb
    return breadcrumb


def observe_sub_headings(section: str, primary_level: int, hierarchy: HeadingHierarchy) -> None:
    """扫描章节内的更深层子标题并推进实时标题栈状态。

    确保跨主章节切换时，标题栈已准确反映前序章节末端的层级上下文。
    """
    if not section:
        return
    for _, level, line in _headings(section):
        if level > primary_level:
            hierarchy.observe(line)


def coalesce_tiny_chunks(chunks: list[Chunk], chunk_size: int) -> list[Chunk]:
    """合并共享公共标题前缀且原文首尾紧邻的过短碎片块。

    仅合并 ``current.end == following.start`` 的严格连续区间，避免将带有重叠窗口的
    递归子块误拼导致内容重复。合并后重新分配连续序号 ``seq``。

    Args:
        chunks: 初始切分产出的文本块列表。
        chunk_size: 单块最大字符预算。

    Returns:
        碎片收敛后的文本块列表。
    """
    if len(chunks) <= 1 or chunk_size <= 0:
        return chunks
    target = max(200, chunk_size // 2)
    out: list[Chunk] = []
    current = replace(chunks[0])
    for following in chunks[1:]:
        shared = common_heading_prefix(current.context_header, following.context_header)
        if (
            shared
            and current.end == following.start
            and len(current.content) < target
            and len(current.content) + len(following.content) <= chunk_size
        ):
            current.content += following.content
            current.context_header = shared
            current.end = following.end
            continue
        out.append(current)
        current = replace(following)
    out.append(current)
    for i, chunk in enumerate(out):
        chunk.seq = i
    return out


def common_heading_prefix(a: str, b: str) -> str:
    """提取两段多行标题面包屑的最长公共祖先路径。"""
    if a == b:
        return a
    common: list[str] = []
    for left, right in zip(a.split("\n"), b.split("\n")):
        if left != right:
            break
        common.append(left)
    return "\n".join(common)


def _headings(text: str) -> Iterator[tuple[int, int, str]]:
    """逐行扫描文本中的 Markdown ATX 标题，自动跳过围栏代码块内部行。

    每次边界提取或子标题回放均初始化独立的 ``MarkdownFence`` 状态机，
    避免跨次调用污染围栏闭合状态。

    Yields:
        三元组 ``(行起始字符偏移, 标题层级 1..6, 原始行文本)``。
    """
    fence = MarkdownFence()
    pos = 0
    lines = text.split("\n")
    for i, line in enumerate(lines):
        code, _ = fence.consume(line)
        if not code and (match := MARKDOWN_HEADING_PATTERN.search(line)):
            yield pos, len(match[1]), line
        pos += len(line)
        if i < len(lines) - 1:
            pos += 1  # split("\n") 仅移除了 LF；若行尾存在前置 CR，已计入 len(line)。


# 与上游 Go 实现（heading_splitter.go）保持一致的入口绑定与兼容别名。
split_by_headings = split_by_headings_impl
splitByHeadingsImpl = split_by_headings_impl
findHeadingBoundaries = find_heading_boundaries
observeSubHeadings = observe_sub_headings
sectionBreadcrumbs = section_breadcrumbs
breadcrumbAtOffset = breadcrumb_at_offset
commonHeadingPrefix = common_heading_prefix
coalesceTinyChunks = coalesce_tiny_chunks
