"""自适应分块策略层的质量检验与回退驳回规则。

当某个高层策略（如 Markdown 标题切分或启发式切分）产出切分结果后，本模块按固定
优先级顺序评估切块健康度，拦截以下五类退化切分以触发向下一策略层的安全回退：
1. 空输出（``no chunks produced``）；
2. 长文仅产出一个巨块（总长 > 2 倍目标块长）；
3. 碎片过多（非末块长度 < 50 字符的极短块超过总块数 1/4 且超过 2 个）；
4. 全员过碎（最长块仍不足目标块长的 1/4 且全文超过目标块长）；
5. 严重超长块（存在超过 2 倍目标块长的单块）。
"""

from dataclasses import dataclass

from .models import Chunk


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """单次分块质量校验结论（通过标记与驳回原因说明）。"""

    ok: bool = False
    reason: str = ""


def validate_chunks(chunks: list[Chunk] | None, total_chars: int, chunk_size: int) -> ValidationResult:
    """按严格评估顺序检验候选分块列表的结构健康度，全部通过时返回 ``ValidationResult(ok=True)``。"""
    if not chunks:
        return ValidationResult(reason="no chunks produced")
    if len(chunks) == 1 and total_chars > 2 * chunk_size:
        return ValidationResult(reason="single chunk for large document")

    max_len = 0
    tiny_count = 0
    for i, chunk in enumerate(chunks):
        length = len(chunk.content)
        max_len = max(max_len, length)
        if i != len(chunks) - 1 and length < 50:
            tiny_count += 1
    if tiny_count > len(chunks) // 4 and tiny_count > 2:
        return ValidationResult(reason="too many tiny chunks")
    if max_len < chunk_size // 4 and total_chars > chunk_size:
        return ValidationResult(reason="all chunks far below target size")
    if max_len > 2 * chunk_size and chunk_size > 0:
        return ValidationResult(reason="chunk exceeds 2x target size")
    return ValidationResult(ok=True)
