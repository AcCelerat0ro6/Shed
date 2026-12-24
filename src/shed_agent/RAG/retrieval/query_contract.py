"""文献深度调研查询参数的代码级契约校验。

在检索请求进入混合召回引擎前，对主 Agent 提交的自然语言查询 ``query`` 与英文 BM25 关键词
``keyword_query_en`` 执行确定性硬校验，从源头拦截两类高频学术检索故障：
1. 指代残缺或空查询导致语义召回失效；
2. 中文问英文论文时，将模型名、方法缩写、数据集标识或实验数字误译/漏译/凭空篡改，
   导致 Elasticsearch BM25 关键词通道失灵或召回错篇。
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# 异常与公开校验入口
# ---------------------------------------------------------------------------


class QueryContractError(ValueError):
    """检索查询参数违反契约时抛出的错误。

    供上层工具封装（如 ``search_papers``）捕获并转化为明确的可读反馈，
    引导主 Agent 自动修正查询参数后重试。
    """


def validate_retrieval_query(query: object) -> str:
    """校验语义检索查询 ``query`` 必须为非空独立问题，并返回去除首尾空白后的文本。

    Args:
        query: 调用方传入的检索问题参数。

    Returns:
        去除首尾空白后的查询字符串。

    Raises:
        QueryContractError: ``query`` 不是字符串或仅包含空白字符。
    """
    if not isinstance(query, str) or not query.strip():
        raise QueryContractError("`query` must be a non-empty standalone retrieval question.")
    return query.strip()


def validate_english_keyword_query(query: str, keyword_query_en: object = None) -> str:
    """校验用于英文学术文献 ES BM25 关键词通道的 ``keyword_query_en`` 契约。

    核心校验规则：
        1. 若 ``query`` 不含中日韩字符（纯英文查询）：
           - ``keyword_query_en`` 省略或为空白时，直接复用规范化后的 ``query``；
           - 若显式传入，仍须为不含 CJK 的有效英文文本，且严格保真原始技术标识与独立数字。
        2. 若 ``query`` 含中日韩字符（中文或中英混合查询）：
           - ``keyword_query_en`` 必填且必须为纯英文（禁止残留 CJK，且至少包含一个拉丁词项）；
           - 逐项保真 ``query`` 中的专有技术标识（如 ``Self-RAG``、``bge-m3``、``BM25``、
             ``7B``、``70B``、``128K``、``8-bit``、``1e-4``、``Reflexion``、``Mamba``、``Qwen``），
             大小写不敏感；
           - 严格保真 ``query`` 中的独立数字集合（既不得遗漏日期/实验指标，也不得凭空新增数字）。

    Args:
        query: 主检索语义查询文本。
        keyword_query_en: 面向英文 BM25 通道的关键词查询文本（纯英文查询时可省略）。

    Returns:
        校验通过并去除首尾空白后的英文 BM25 查询文本。

    Raises:
        QueryContractError: 违反必填性、纯英文要求、专有技术标识保真或数字集合保真规则。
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


# ---------------------------------------------------------------------------
# 词法匹配常量与内部词项提取辅助函数
# ---------------------------------------------------------------------------

# 中日韩统一表意文字区间（含扩展 A 区）。
_CJK_RE = re.compile(r"[\u3400-\u9fff]")

# 统一词项切分正则：覆盖纯字母、字母数字混合、连字符/点号/下划线/加号复合标识及纯数字
# （例如 Self-RAG、bge-m3、GPT-4o、7B、70B、128K、8-bit、1e-4、Reflexion、v2.5、2026-11、4.74）。
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._+-][A-Za-z0-9]+)*")

# 强技术标识特征：连续大写缩写（>=2 字母）、驼峰命名、复合连接符（- / _ / . / +）或字母数字混合。
_STRONG_TECH_ID_RE = re.compile(r"[A-Z]{2}|[a-z][A-Z]|[A-Za-z0-9][._+-][A-Za-z0-9]|[A-Za-z]\d|\d[A-Za-z]")

# 首字母大写专有名词（如 Reflexion、Mamba、Whisper、Qwen、Transformer）。
_TITLE_WORD_RE = re.compile(r"^[A-Z][a-z]{2,}$")

# 独立数字提取正则（拆解纯数字或连字符数字日期，如 2026-11 -> 2026, 11）。
_PURE_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

# 常见英文功能词与指令动词集合：防止首字母大写专有名词检查误拦句首疑问词或常规动词。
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


def _extract_contract_tokens(text: str, *, has_cjk: bool) -> tuple[set[str], set[str], set[str]]:
    """单次扫描提取文本中的全部含字母词项、必保真技术标识集合与独立数字集合。

    Args:
        text: 待扫描的查询文本。
        has_cjk: 原查询是否包含 CJK 字符，用于决定句首首字母大写单词是否纳入专有名词保真。

    Returns:
        三元组 ``(all_alpha_terms, required_identifiers, standalone_numbers)``：
        - 含字母的复合/混合词项（如 ``7B``、``128K``、``8-bit``、``1e-4``、``Self-RAG``）
          归入技术标识集合，不再重复拆分进入独立数字集合；
        - 中文问句中任意位置、以及纯英文问句中非句首的非功能词首字母大写单词纳入技术标识集合；
        - 纯数字及日期类词项提取其中全部数值进入独立数字集合。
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
                # 中文问句中任意位置出现的首字母大写专有名词均须保真；
                # 纯英文问句则排除句首（index == 0），仅保护句中出现的模型/方法/数据集专有名词。
                if has_cjk or match.start() > 0:
                    required_identifiers.add(lowered)
        else:
            standalone_numbers.update(_PURE_NUMBER_RE.findall(token))

    return all_alpha_terms, required_identifiers, standalone_numbers
