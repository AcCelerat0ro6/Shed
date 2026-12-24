"""向量化输入字符预算控制与超限文本安全拆分模块。

文献深度调研场景中，Embedding 模型通常存在严格的上下文 Token 上限（如 512 或 8192 Token），
而切分产出的最终入库负载还可能包含章节面包屑 ``context_header``、分隔换行以及续块合成表头。
本模块负责：
1. 将显式配置的 ``token_limit`` 保守换算为字符（Unicode 码点）预算；
2. 在切分前拆解超过单块预算的超长原子单元；
3. 在最终送入向量化之前执行硬预算收敛（必要时依次降级面包屑与合成表头，并在换行或空格边界截断正文，
   同时始终维护准确的原文起止偏移）。
"""

from dataclasses import replace

from .language import LANG_MIXED
from .models import Chunk, SplitterConfig, SplitUnit
from .tokens import chars_for_token_limit


def enforce_chunk_budget(chunks: list[Chunk], budget: int) -> list[Chunk]:
    """对最终文本块集合施加硬字符预算约束，综合计入标题面包屑、换行分隔与合成表头。

    当 ``len(context_header) + 2 + len(content)`` 超出 ``budget`` 时，按以下降级顺序拆分：
    1. 优先放弃 ``context_header`` 面包屑以尽量保留正文与表头；
    2. 若仍无法容纳正文，再放弃零宽合成表头前缀；
    3. 无论是否保留合成前缀，计算子段原文偏移时均跳过虚拟前缀长度，保证溯源坐标无偏。

    Args:
        chunks: 待校验与收敛的文本块列表。
        budget: 单块允许的最大字符总数（``<= 0`` 表示不启用硬预算限制）。

    Returns:
        每个文本块连同上下文头均不超过 ``budget`` 且重新连续编号的文本块列表。
    """
    if budget <= 0 or not chunks:
        return chunks

    out: list[Chunk] = []
    for chunk in chunks:
        content = chunk.content
        header = chunk.context_header
        overhead = len(header) + 2 if header else 0
        span = chunk.end - chunk.start
        prefix_len = len(content) if span <= 0 else max(0, len(content) - span)
        if overhead + len(content) <= budget:
            out.append(replace(chunk, seq=len(out)))
            continue

        # 先丢弃章节面包屑，万不得已时再丢弃重复注入的表格表头；
        # 即便放弃合成前缀，切分正文并还原原文偏移时仍须跳过 prefix_len。
        keep_prefix = prefix_len > 0
        if overhead + prefix_len >= budget:
            header = ""
            overhead = 0
        if overhead + prefix_len >= budget:
            keep_prefix = False
        body_budget = budget - overhead
        if keep_prefix:
            body_budget -= prefix_len
        if body_budget <= 0:
            header = ""
            body_budget = budget
            if keep_prefix:
                body_budget -= prefix_len
                if body_budget <= 0:
                    keep_prefix = False
                    body_budget = budget

        body = content[prefix_len:]
        prefix = content[:prefix_len] if keep_prefix else ""
        offset = 0
        while offset < len(body):
            end = rune_split_end(body, offset, body_budget)
            piece = body[offset:end]
            if offset == 0 and prefix:
                piece = prefix + piece
            out.append(Chunk(piece, header, len(out), chunk.start + offset, chunk.start + end))
            offset = end
    return out


def split_oversize_units(units: list[SplitUnit], limit: int) -> list[SplitUnit]:
    """在单元归并前将长度超过 ``limit`` 的单个 ``SplitUnit`` 拆分为连续合规子单元。"""
    if limit <= 0:
        return units
    out: list[SplitUnit] = []
    for unit in units:
        if len(unit.text) <= limit:
            out.append(unit)
            continue
        offset = 0
        while offset < len(unit.text):
            end = rune_split_end(unit.text, offset, limit)
            out.append(SplitUnit(unit.text[offset:end], unit.start + offset, unit.start + end))
            offset = end
    return out


def token_rune_budget(cfg: SplitterConfig) -> int:
    """将配置中的 ``token_limit`` 按显式语种换算为保守字符预算上限（未启用时返回 0）。"""
    if cfg.token_limit <= 0:
        return 0
    return chars_for_token_limit(cfg.token_limit, token_budget_language(cfg))


def token_budget_language(cfg: SplitterConfig) -> str:
    """获取用于 Token 预算换算的语种标签，未显式配置时默认采用混合语种估算。"""
    # 自动语种检测结果不得覆盖用户显式指定的预算换算语种。
    return cfg.languages[0] if cfg.languages else LANG_MIXED


def rune_split_end(text: str, offset: int, limit: int, *, absolute_limit: bool = False) -> int:
    """计算从 ``offset`` 起不超过 ``limit`` 字符的安全截断终点。

    优先在末端 200 字符窗口内向前回溯寻找换行符或空格，减少英文单词或行内标记被生硬切断的概率。

    Args:
        text: 待截断文本。
        offset: 当前切片起始偏移。
        limit: 本段最大允许字符数。
        absolute_limit: 为 ``True`` 时遵循 7500 字符绝对硬限路径行为（剩余长度恰好等于上限时仍尝试回溯）；
            为 ``False`` 时遵循 Token 预算路径行为（剩余长度恰好等于上限时直接整段接受）。

    Returns:
        本次截断的结束偏移（开区间右端点）。
    """
    end = offset + limit
    # 7500 字符绝对硬限路径在剩余长度恰等于上限时仍会回溯查找边界；Token 预算路径则直接接纳完整尾片。
    if end > len(text) or (end == len(text) and not absolute_limit):
        return len(text)
    for i in range(end - 1, max(offset, end - 200), -1):
        if text[i] in "\n ":
            return i + 1
    return end
