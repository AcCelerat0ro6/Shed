"""面向学术文献分块策略的粗粒度语种检测模块。

基于中日韩文字（Han/Hangul/Hiragana/Katakana）与 ASCII 拉丁字母的字符占比，
为文档画像、句末分隔符选择、章节关键词匹配以及 Token 字符预算换算提供
``en`` / ``zh`` / ``mixed`` 三类粗粒度语种提示。
"""

import re

LANG_ENGLISH = "en"
LANG_CHINESE = "zh"
LANG_MIXED = "mixed"


def detect_language(text: str) -> str:
    """统计文本中的 CJK 与拉丁字母占比，返回英文、中文或混合语种提示。

    判定规则：
    - 文本无任何 CJK 或拉丁字母时返回 ``mixed``；
    - 两类文字占比均达到 15% 及以上时判定为双语混合文献（``mixed``）；
    - CJK 占比高于 30% 时判定为中文文献（``zh``），其余归为英文文献（``en``）。
    """
    cjk = latin = 0
    for char in text:
        if _CJK.fullmatch(char):
            cjk += 1
        elif "a" <= char <= "z" or "A" <= char <= "Z":
            latin += 1

    total = cjk + latin
    if total == 0:
        return LANG_MIXED
    cjk_ratio = cjk / total
    latin_ratio = latin / total
    if cjk_ratio >= 0.15 and latin_ratio >= 0.15:
        return LANG_MIXED
    if cjk_ratio > 0.3:
        return LANG_CHINESE
    return LANG_ENGLISH


def utf8_prefix(text: str, byte_limit: int) -> bytes:
    """截取输入文本编码为 UTF-8 后的前 ``byte_limit`` 字节（允许落在多字节字符中间）。

    用于文档画像在固定字节采样窗内快速估算全文语种，对齐上游 Go 采样截断行为。
    """
    return text[:byte_limit].encode("utf-8", errors="replace")[:byte_limit]


# 对齐 Go unicode 包的 Unicode 15.0 Script 属性（Han、Hangul、Hiragana、Katakana）。
# 公共标点符号与未分配码位区间既不计入 CJK 也不计入拉丁字母计数。
_CJK = re.compile(
    "["
    "\u2e80-\u2e99\u2e9b-\u2ef3\u2f00-\u2fd5\u3005\u3007\u3021-\u3029\u3038-\u303b"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufa6d\ufa70-\ufad9\U00016fe2-\U00016fe3\U00016ff0-\U00016ff1"
    "\U00020000-\U0002a6df\U0002a700-\U0002b739\U0002b740-\U0002b81d\U0002b820-\U0002cea1"
    "\U0002ceb0-\U0002ebe0\U0002f800-\U0002fa1d\U00030000-\U0003134a\U00031350-\U000323af"
    "\u1100-\u11ff\u302e-\u302f\u3131-\u318e\u3200-\u321e\u3260-\u327e\ua960-\ua97c"
    "\uac00-\ud7a3\ud7b0-\ud7c6\ud7cb-\ud7fb\uffa0-\uffbe\uffc2-\uffc7\uffca-\uffcf\uffd2-\uffd7\uffda-\uffdc"
    "\u3041-\u3096\u309d-\u309f\U0001b001-\U0001b11f\U0001b132\U0001b150-\U0001b152\U0001f200"
    "\u30a1-\u30fa\u30fd-\u30ff\u31f0-\u31ff\u32d0-\u32fe\u3300-\u3357\uff66-\uff6f\uff71-\uff9d"
    "\U0001aff0-\U0001aff3\U0001aff5-\U0001affb\U0001affd-\U0001affe\U0001b000\U0001b120-\U0001b122"
    "\U0001b155\U0001b164-\U0001b167"
    "]"
)
