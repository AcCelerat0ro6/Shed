"""面向多语种文献的保守 Token 估算与字符预算换算模块。

在不依赖具体 Embedding 分词器离线词表的前提下，基于不同语种的平均「字符/Token」比率
提供轻量级估算能力，并以 0.9 安全系数将 Token 上限转换为保守的 Unicode 字符预算，
确保送入向量模型的学术文本块（含公式与专业术语）稳定处于上下文上限之内。
"""

from .language import LANG_CHINESE, LANG_ENGLISH, LANG_MIXED

# 各语种对应的经验平均字符/Token 比率（对齐上游 tokens.go 保守系数）。
_CHARS_PER_TOKEN = {LANG_ENGLISH: 4.0, LANG_CHINESE: 1.7, LANG_MIXED: 3.0}


def approx_token_count(text: str, lang: str) -> int:
    """按语种粗略估算文本对应的 Token 数量。"""
    return approx_token_count_from_rune_len(len(text), lang)


def approx_token_count_from_rune_len(rune_len: int, lang: str) -> int:
    """根据字符长度（Unicode 码点数）与语种标签四舍五入估算 Token 数（非空最少计 1）。"""
    if rune_len <= 0:
        return 0
    ratio = _CHARS_PER_TOKEN.get(lang, _CHARS_PER_TOKEN[LANG_MIXED])
    return max(1, int(rune_len / ratio + 0.5))


def chars_for_token_limit(tokens: int, lang: str) -> int:
    """将目标 Token 上限按 0.9 保守安全裕度换算为最大允许字符数。"""
    if tokens <= 0:
        return 0
    ratio = _CHARS_PER_TOKEN.get(lang, _CHARS_PER_TOKEN[LANG_MIXED])
    return int(tokens * ratio * 0.9)
