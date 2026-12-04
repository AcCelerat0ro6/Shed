"""文献双语检索查询契约校验单元测试。"""

from __future__ import annotations

import pytest

from shed_agent.RAG import (
    QueryContractError,
    validate_english_keyword_query,
    validate_retrieval_query,
)


def test_validate_retrieval_query_rejects_empty():
    with pytest.raises(QueryContractError):
        validate_retrieval_query("   ")
    assert validate_retrieval_query("  Self-RAG 的核心贡献是什么？ ") == "Self-RAG 的核心贡献是什么？"


def test_english_query_copies_unchanged_when_keyword_omitted():
    query = "What are the limitations of Reflexion on PopQA with 70B models?"
    assert validate_english_keyword_query(query) == query
    assert validate_english_keyword_query(query, "") == query


def test_chinese_query_accepts_faithful_english_translation_with_scales_and_names():
    query = "对比 Self-RAG 和 Reflexion 在 2026-11 评测中 70B 8-bit 1e-4 学习率相比 bge-m3 提升 4.74 百分点"
    en = "Compare Self-RAG and Reflexion 70B 8-bit 1e-4 learning rate vs bge-m3 4.74 point gain in 2026 11"
    assert validate_english_keyword_query(query, en) == en


def test_mixed_leading_english_verb_does_not_false_positive():
    """验证中文夹杂句首通用英文指令词（如 Compare）不会被误拦截为专有方法名。"""
    query = "Compare Mamba 和 Qwen 128K 上下文开销"
    en = "Mamba and Qwen 128K context cost comparison"
    assert validate_english_keyword_query(query, en) == en


@pytest.mark.parametrize(
    ("query", "keyword_en", "expected_fragment"),
    [
        ("Self-RAG 的核心贡献是什么？", "", "non-empty faithful English"),
        ("Self-RAG 的核心贡献是什么？", None, "non-empty faithful English"),
        ("Self-RAG 的核心贡献是什么？", "Self-RAG 的 core contributions", "no CJK characters"),
        ("Self-RAG 和 bge-m3 的效果对比", "comparison of retrieval methods", "missing identifiers"),
        ("对比 Self-RAG 和 Reflexion 的反思机制", "Compare Self-RAG and reflection mechanisms", "missing identifiers"),
        ("Mamba 相比 Transformer 的优势", "State space model vs Transformer advantages", "missing identifiers"),
        ("Llama-3 70B 在 128K 上下文下的显存占用", "Llama-3 memory usage under long context", "missing identifiers"),
        ("8-bit 量化与 1e-4 学习率的消融实验", "Quantization and learning rate ablation", "missing identifiers"),
        ("2026 年 11 月发布了哪些 RAG 论文？", "Which RAG papers were released in November 2026?", "missing digits"),
        ("Self-RAG 在 Top-5 召回上的表现", "Self-RAG recall at Top-5 and 100 papers", "added digits"),
        ("What is LoRA rank 8 in Reflexion?", "What is adapter rank 8 in reflection?", "missing identifiers"),
    ],
)
def test_validate_english_keyword_query_rejects_contract_violations(query, keyword_en, expected_fragment):
    with pytest.raises(QueryContractError, match=expected_fragment):
        validate_english_keyword_query(query, keyword_en)
