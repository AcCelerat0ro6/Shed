"""文献检索查询参数的代码级契约校验（防止指代残缺与英文 BM25 翻译失真）。"""

from __future__ import annotations

import re

# 中日韩统一表意文字（含扩展 A 区）
_CJK_RE = re.compile(r"[\u3400-\u9fff]")
# 统一词项切分：覆盖纯字母、字母数字混合、连字符/点号/下划线/加号复合标识及纯数字
# （如 Self-RAG、bge-m3、GPT-4o、7B、70B、128K、8-bit、1e-4、Reflexion、v2.5、2026-11、4.74）
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._+-][A-Za-z0-9]+)*")
# 强技术标识特征：全大写缩写（>=2 字母）、驼峰、复合标点（- / _ / . / +）或字母数字混合
_STRONG_TECH_ID_RE = re.compile(r"[A-Z]{2}|[a-z][A-Z]|[A-Za-z0-9][._+-][A-Za-z0-9]|[A-Za-z]\d|\d[A-Za-z]")
# 首字母大写专有名词（如 Reflexion、Mamba、Whisper、Qwen、Transformer）
_TITLE_WORD_RE = re.compile(r"^[A-Z][a-z]{2,}$")
# 独立数字提取（用于拆解纯数字或纯数字日期如 2026-11 -> 2026, 11）
_PURE_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

# 英文常见功能词/指令词：避免在首字母大写专有名词检查中误拦截普通句首疑问词或动词
_COMMON_ENGLISH_WORDS = frozenset(
    {
        "the", "a", "an", "what", "why", "how", "when", "where", "which", "who",
        "is", "are", "was", "were", "do", "does", "did", "can", "could", "may",
        "might", "shall", "should", "will", "would", "please", "compare", "explain",
        "list", "show", "find", "tell", "describe", "summarize", "check", "verify",
        "in", "on", "for", "with", "about", "from", "between", "and", "or", "not",
        "this", "that", "these", "those", "it", "they", "there", "here", "all",
    }
)


class QueryContractError(ValueError):
    """检索查询参数违反契约时抛出的错误（供工具层转成可读反馈引导主 Agent 自动修正重试）。"""


def validate_retrieval_query(query: object) -> str:
    """校验语义查询 `query` 必须为非空字符串并返回去除首尾空白后的文本。"""
    if not isinstance(query, str) or not query.strip():
        raise QueryContractError("`query` must be a non-empty standalone retrieval question.")
    return query.strip()


def _extract_contract_tokens(text: str, *, has_cjk: bool) -> tuple[set[str], set[str], set[str]]:
    """一次扫描提取文本中的全部含字母词项、必须保真的专有技术标识与独立数字集合。

    返回 `(all_alpha_terms, required_identifiers, standalone_numbers)`：
    - 含字母的复合/混合词项（如 `7B`、`70B`、`128K`、`8-bit`、`1e-4`、`Self-RAG`、`bge-m3`）
      归入技术标识集合，不再重复拆进独立数字集合；
    - 中文问句中的非功能词首字母大写单词（如 `Reflexion`、`Mamba`、`Qwen`），以及纯英文问句中
      非句首的非功能词首字母大写单词，均纳入专有技术标识集合；
    - 不含字母的数字词项（如 `4.74`、`2026`、`11`、`2026-11`）拆出全部数字纳入独立数字集合。
    """
    all_alpha_terms: set[str] = set()
    required_identifiers: set[str] = set()
    standalone_numbers: set[str] = set()

    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        if re.search(r"[A-Za-z]", token):
            lowered = token.casefold()
            all_alpha_terms.add(lowered)
            if _STRONG_TECH_ID_RE.search(token):
                required_identifiers.add(lowered)
            elif _TITLE_WORD_RE.fullmatch(token) and lowered not in _COMMON_ENGLISH_WORDS:
                # 中文问句中任意位置出现的首字母大写专有名词（如 Reflexion/Mamba/Qwen）均必保真；
                # 纯英文问句中排除句首位置（index == 0），保护句中出现的模型/方法/数据集专有名词。
                if has_cjk or match.start() > 0:
                    required_identifiers.add(lowered)
        else:
            standalone_numbers.update(_PURE_NUMBER_RE.findall(token))

    return all_alpha_terms, required_identifiers, standalone_numbers


def validate_english_keyword_query(query: str, keyword_query_en: object = None) -> str:
    """校验用于英文文献 ES BM25 通道的 `keyword_query_en` 契约。

    规则：
    1. 若 `query` 不含 CJK 字符（纯英文查询）：
       - `keyword_query_en` 省略或为空时直接复用 `query`；
       - 若显式提供，仍须为不含 CJK 的有效英文，并保真原始技术标识与数字。
    2. 若 `query` 含 CJK 字符（中文/中英混合查询）：
       - `keyword_query_en` 必填且必须为纯英文（禁止残留 CJK，至少包含一个拉丁词项）；
       - 逐项保真 `query` 中的拉丁/混合技术标识（含 `Self-RAG`、`bge-m3`、`BM25`、`7B`、`70B`、
         `128K`、`8-bit`、`1e-4`、`Reflexion`、`Mamba`、`Qwen` 等），不区分大小写；
       - 严格保真 `query` 中的独立数字集合（不丢失数字日期/指标，也不凭空新增未出现的数字）。
    """
    normalized_query = validate_retrieval_query(query)
    has_cjk = bool(_CJK_RE.search(normalized_query))

    if not has_cjk:
        if keyword_query_en is None or (isinstance(keyword_query_en, str) and not keyword_query_en.strip()):
            return normalized_query
        if not isinstance(keyword_query_en, str):
            raise QueryContractError("`keyword_query_en` must be a string.")
        translated = keyword_query_en.strip()
    else:
        if not isinstance(keyword_query_en, str) or not keyword_query_en.strip():
            raise QueryContractError(
                "Chinese retrieval `query` requires a non-empty faithful English `keyword_query_en` for BM25."
            )
        translated = keyword_query_en.strip()

    _, required_ids, original_numbers = _extract_contract_tokens(normalized_query, has_cjk=has_cjk)
    translated_terms, _, translated_numbers = _extract_contract_tokens(translated, has_cjk=False)

    if _CJK_RE.search(translated) or not translated_terms:
        raise QueryContractError(
            "`keyword_query_en` must be English text containing Latin terms and no CJK characters."
        )

    missing_ids = sorted(required_ids - translated_terms)
    if missing_ids:
        raise QueryContractError(
            "`keyword_query_en` must preserve exact method/model/dataset/scale identifiers; "
            f"missing identifiers: {missing_ids}"
        )

    if original_numbers != translated_numbers:
        missing_digits = sorted(original_numbers - translated_numbers)
        added_digits = sorted(translated_numbers - original_numbers)
        raise QueryContractError(
            "`keyword_query_en` must preserve exact numbers without adding or dropping any; "
            f"missing digits: {missing_digits}, added digits: {added_digits}"
        )

    return translated
