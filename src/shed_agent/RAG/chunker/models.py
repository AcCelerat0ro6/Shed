"""文献多层级分块引擎共享的核心值对象与默认常量。

本模块定义所有分块策略（标题层级切分、结构启发式切分、递归保护切分以及父子双层索引切分）
共用的数据结构与坐标系约定：
- 坐标统一采用左闭右开的 Unicode 码点区间 ``[start, end)``，可直接与入库阶段的
  ``SourceIndex`` / ``SourceLocator`` 对齐，保障 PDF 页码与字符级高亮溯源不漂移；
- 跨块表格续接时注入的合成表头不占用原始源码宽度，使下游能精确分离“原文切片”与“合成前缀”。
"""

from dataclasses import dataclass, field, replace

# ---------------------------------------------------------------------------
# 默认分块超参与空白字符定义
# ---------------------------------------------------------------------------

# 默认目标分块大小（Unicode 字符数）。
DEFAULT_CHUNK_SIZE = 512
# 默认相邻分块重叠窗口大小（Unicode 字符数）。
DEFAULT_CHUNK_OVERLAP = 80
# 默认递归分隔符优先级序列（优先按空行分段，其次换行，再次中文句号）。
DEFAULT_SEPARATORS = ("\n\n", "\n", "。")

# 对齐 Unicode White_Space 语义的空白字符集合（区别于 Python 默认 strip 会额外剔除 U+001C..U+001F）。
TRIM_SPACE = " \t\n\v\f\r\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


# ---------------------------------------------------------------------------
# 分块配置与构造辅助函数
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SplitterConfig:
    """单次分块任务的参数配置（支持零值未指定语义）。

    入库前应通过 ``normalize_splitter_config`` 填充默认值，或直接从 ``default_config()``
    派生修改；``token_limit`` 若大于 0，将在最终输出前强制约束向量化输入字符预算。
    """

    chunk_size: int = 0
    chunk_overlap: int = 0
    separators: list[str] = field(default_factory=list)
    strategy: str = ""
    token_limit: int = 0
    languages: list[str] = field(default_factory=list)


def default_config() -> SplitterConfig:
    """构造填充了默认分块大小、重叠度与标准分隔符的新 ``SplitterConfig`` 实例。"""
    return SplitterConfig(DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, list(DEFAULT_SEPARATORS))


def copy_splitter_config(cfg: SplitterConfig) -> SplitterConfig:
    """浅拷贝配置并独立复制可变的 ``separators`` 与 ``languages`` 列表，防止策略尝试间互相污染。"""
    return replace(cfg, separators=list(cfg.separators), languages=list(cfg.languages))


# ---------------------------------------------------------------------------
# 分块结果、父子双层结果与最小切分单元模型
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Chunk:
    """单个文献正文分块及其原始文档偏移定位。

    源码内容占据原始文档的 ``[start, end)`` 码点区间；当表格跨块拆分注入合成表头时，
    ``content`` 长度可能大于 ``end - start``，超出部分即为零源码宽度的合成前缀。
    """

    content: str = ""
    context_header: str = ""
    seq: int = 0
    start: int = 0
    end: int = 0

    def embedding_content(self) -> str:
        """拼装用于文本向量化与语义索引的完整文本（将学术章节路径前置到去空白正文前）。"""
        body = self.content.strip(TRIM_SPACE)
        return self.context_header + "\n\n" + body if self.context_header else body


@dataclass(slots=True)
class ChildChunk(Chunk):
    """父子双层检索中的子分块（细粒度召回单元）。

    ``parent_index`` 指向 ``ParentChildResult.parents`` 中对应保留父块的下标；
    当该块独立成块而无需挂靠父块时取值为 ``-1``。
    """

    parent_index: int = -1


@dataclass(slots=True)
class ParentChildResult:
    """双层父子分块输出容器：``parents`` 为宽上下文父块，``children`` 为细粒度索引子块。"""

    parents: list[Chunk] = field(default_factory=list)
    children: list[ChildChunk] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SplitUnit:
    """递归保护切分阶段的最小不可再分（或受保护）文本单元及其源码码点范围。"""

    text: str
    start: int
    end: int
