"""从 WeKnora 的 SmartOCR、属性策略及 OCR 输出校验用例移植的离线回归。"""

import asyncio
import hashlib
from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent.RAG import (
    ImageActionsConfig, ImageMultimodalPayload, OCRValidationError, SmartOCRPipeline, SmartOCRSettings,
    TruncatedCompletionError, VLMConfig, build_image_attrs_prompt, build_vlm_ocr_prompt, decide_ocr,
    parse_image_attrs_response, sanitize_ocr_text, validate_ocr_text,
)


def payload(**params):
    return ImageMultimodalPayload(
        knowledge_id="doc", knowledge_base_id="kb", language="en-US", chunk_id="parent",
        image_url="local://images/plot.png", counter_batch="batch", image_pipeline_id="smartocr",
        image_pipeline_params=params, image_attrs_enabled=True, image_actions=ImageActionsConfig(),
        image_source_type="document", image_index=0, source_locators=(),
    )


def test_exact_weknora_prompts_and_language(monkeypatch):
    # 从本地 Go 源码的字符串常量、属性注册表、追加指令模板独立拼接所得，含末尾换行。
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    assert digest(build_vlm_ocr_prompt("")) == "539d37568fa6f5eccbe16d0dac153234412f6d900e314680a5f5c71f8feaa05f"
    assert digest(build_vlm_ocr_prompt("scanned_pdf")) == "11402c24fe2d79d97eb7835c4096b29f2036132b8b0e2a062c89f3828d54afe2"
    for geometry, plain, custom in (
        (False, "8cabec6421d776e8df22b30658a3b5f5d017e515ad98ed361291159748557bef",
         "c75a76ea316cb63e0ce478d11ef875d866b0615ff801a7d94fedce0ff74dfa29"),
        (True, "8f2768dda13187d2c452f1402620e22e4c2e67e1783d1ea9d0297efa8c90056f",
         "1cfe7ab60d7ba6e4cf003c4a75b1044efd7264262b804c7498cadfd00bf289f7"),
    ):
        assert digest(build_image_attrs_prompt(VLMConfig(), "en-US", on_demand=geometry)) == plain
        cfg = VLMConfig(description_language=" English ", custom_instructions=" XYZ ")
        assert digest(build_image_attrs_prompt(cfg, "zh-CN", on_demand=geometry)) == custom
    monkeypatch.delenv("WEKNORA_LANGUAGE", raising=False)
    assert "in Chinese (Simplified)." in build_image_attrs_prompt(VLMConfig())
    monkeypatch.setenv("WEKNORA_LANGUAGE", "ja-JP")
    assert "in Japanese." in build_image_attrs_prompt(VLMConfig())
    assert "in Chinese (Traditional)." in build_image_attrs_prompt(VLMConfig(), "zh-HK")


def test_parser_and_policy_preserve_unanswered_attributes():
    obs = parse_image_attrs_response(
        "- **CONTAIN.TEXT**: **Sparse**\n# contain-data-visual: FALSE\n"
        "layout margin: invalid\nlayout.upright: true\nDESCRIPTION: - Plot\nwith labels."
    )
    assert obs.attrs == {"contain.text": "sparse", "contain.data_visual": False, "layout.upright": True}
    assert obs.description == "Plot with labels."
    assert not decide_ocr(obs.attrs)
    assert decide_ocr({"contain.text": "sparse", "contain.data_visual": True})
    assert decide_ocr({"contain.text": "block"}, on_unobserved=False)
    assert decide_ocr({"contain.text": "none"}, ImageActionsConfig())
    assert not decide_ocr({"contain.text": "none"}, on_unobserved=False)
    custom = ImageActionsConfig.model_validate({"ocr": {"on": [{"prop": "contain.text", "is": "sparse"}]}})
    assert decide_ocr(obs.attrs, custom)
    assert not decide_ocr({"contain.text": "block"}, custom)
    assert parse_image_attrs_response("contain.text: unknown\ncontain.data_visual: yes").attrs == {}
    assert parse_image_attrs_response("Photo of a lake.").description == "Photo of a lake."


def test_settings_defaults_namespace_and_coercion():
    default = SmartOCRSettings("off", True, False, False, True)
    assert SmartOCRSettings.from_params(None) == default
    assert SmartOCRSettings.from_params({
        "ocr_on_unobserved": False, "default.ocr.thinking_enabled": True, "smartocr.preprocess.mode": None,
        "smartocr.ocr_on_unobserved": 0, "smartocr.ocr.thinking_enabled": "TRUE",
    }) == default
    assert SmartOCRSettings.from_params({
        "smartocr.preprocess.mode": "auto", "smartocr.ocr_on_unobserved": "false",
        "smartocr.ocr.thinking_enabled": "1", "smartocr.observation.thinking_enabled": "on",
        "smartocr.observation.caption_enabled": False,
    }) == SmartOCRSettings("auto", False, True, True, False)


@pytest.mark.parametrize("answer,fallback,observation,ocr_status", [
    ("contain.text: sparse\ncontain.data_visual: false", True, "all_done", "skipped_attr_policy"),
    ("contain.text: none\ncontain.data_visual: true", False, "all_done", "done"),
    ("contain.text: block", False, "partial", "done"),
    ("contain.text: sparse", False, "partial", "skipped_attr_policy"),
    ("contain.text: unknown", False, "none", "skipped_observation_failed"),
    ("A photograph", True, "none", "done"),
    ("", True, "none", "done"),
    (TimeoutError(), True, "failed", "done"),
    (TimeoutError(), False, "failed", "skipped_observation_failed"),
])
def test_observation_decides_before_ocr(answer, fallback, observation, ocr_status):
    reader = Mock(observe=AsyncMock(), ocr=AsyncMock(return_value="labels"))
    if isinstance(answer, Exception):
        reader.observe.side_effect = answer
    else:
        reader.observe.return_value = answer
    p = payload(**{"smartocr.ocr_on_unobserved": fallback})
    result = asyncio.run(SmartOCRPipeline(captioner=reader, ocrer=reader).run(p, b"raw"))
    assert result.observation_result == observation and result.ocr_result == ocr_status
    reader.observe.assert_awaited_once_with(b"raw", build_image_attrs_prompt(VLMConfig(), "en-US"), thinking=False)
    if ocr_status == "done":
        reader.ocr.assert_awaited_once_with(b"raw", build_vlm_ocr_prompt("document"), thinking=False)
        assert result.preprocess_result == "skipped_off"
        assert result.ocr_text == "labels"
    else:
        assert not result.preprocess_result
        reader.ocr.assert_not_awaited()


@pytest.mark.parametrize("mode,attributes,reply,expected", [
    ("off", "contain.text: block", None, "skipped_off"),
    ("auto", "contain.text: block", None, "skipped_no_capability"),
    ("auto", "contain.text: none", (b"fixed", False), "skipped_no_text"),
    ("auto", "contain.text: block\nlayout.margin: none", (b"fixed", False), "skipped_already_tidy"),
    ("auto", "contain.text: sparse\nlayout.margin: small\nlayout.upright: false", (b"fixed", False), "done"),
    ("auto", "contain.text: block\nlayout.margin: large", (b"fixed", False), "done"),
    ("auto", "contain.text: block", (b"fixed", False), "done"),
    ("always", "contain.text: none", (b"fixed", False), "done"),
    ("always", "contain.text: block", (b"fixed", True), "skipped_declined"),
    ("always", "contain.text: block", (b"", False), "skipped_declined"),
    ("always", "contain.text: block", OSError(), "failed"),
    ("always", "contain.text: block", "timeout", "failed"),
])
def test_preprocess_modes_and_fallback(mode, attributes, reply, expected):
    async def blocked(_):
        await asyncio.Event().wait()

    reader = Mock(observe=AsyncMock(return_value=attributes + "\ncontain.data_visual: true\nDESCRIPTION: Caption"),
                  ocr=AsyncMock(return_value="text"))
    prep = Mock(preprocess_image=AsyncMock(return_value=reply))
    if isinstance(reply, Exception):
        prep.preprocess_image.side_effect = reply
    elif reply == "timeout":
        prep.preprocess_image.side_effect = blocked
    pipeline = SmartOCRPipeline(captioner=reader, ocrer=reader, preprocessor=prep if reply else None, preprocess_timeout=0.02)
    p = payload(**{"smartocr.preprocess.mode": mode, "smartocr.observation.thinking_enabled": True,
                   "smartocr.ocr.thinking_enabled": False, "smartocr.observation.caption_enabled": False})
    result = asyncio.run(pipeline.run(p, b"original"))
    assert result.preprocess_result == expected and result.ocr_text == "text" and not result.caption
    reader.observe.assert_awaited_once_with(
        b"original", build_image_attrs_prompt(VLMConfig(), "en-US", on_demand=mode == "auto"), thinking=True,
    )
    if expected in ("done", "failed", "skipped_declined"):
        prep.preprocess_image.assert_awaited_once_with(b"original")
    else:
        prep.preprocess_image.assert_not_awaited()
    reader.ocr.assert_awaited_once_with(
        b"fixed" if expected == "done" else b"original", build_vlm_ocr_prompt(""), thinking=False,
    )


@pytest.mark.parametrize("stage", ["observe", "preprocess_image", "ocr"])
def test_external_cancellation_is_not_a_model_failure(stage):
    reader = Mock(observe=AsyncMock(return_value="contain.text: block\nDESCRIPTION: chart"),
                  preprocess_image=AsyncMock(return_value=(b"", True)), ocr=AsyncMock(return_value="labels"))
    getattr(reader, stage).side_effect = asyncio.CancelledError
    p = payload(**{"smartocr.preprocess.mode": "always"})
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(SmartOCRPipeline(captioner=reader, ocrer=reader, preprocessor=reader).run(p, b"original"))


def test_truncated_ocr_keeps_caption():
    reader = Mock(observe=AsyncMock(return_value="contain.text: block\nDESCRIPTION: chart"),
                  ocr=AsyncMock(side_effect=TruncatedCompletionError()))
    result = asyncio.run(SmartOCRPipeline(captioner=reader, ocrer=reader).run(payload(), b"raw"))
    assert result.ocr_error_code == "OCR_TRUNCATED" and result.caption == "chart" and not result.ocr_text


@pytest.mark.parametrize("text,reason", [
    ("", "empty_content"), ("<html><body><img/></body></html>", "empty_content"),
    ("| --- | --- |\n| | |", "no_readable_content"), ("|   " * 2500, "no_readable_content"),
    ("传球按钮 " * 200, "repetitive_content"), ("传球\n" + "|  " * 2500, "repetitive_content"),
    ("| " * 600 + "传球\n" + "取消施法 " * 240, "repetitive_content"),
    ("开始\n锁定目标\n" * 100, "repetitive_content"),
])
def test_invalid_ocr_is_not_a_no_text_reply(text, reason):
    with pytest.raises(OCRValidationError, match=reason):
        validate_ocr_text(text)
    assert sanitize_ocr_text(text) == ""


def test_ocr_normalization():
    for text in ("No text content.", "无文字内容", "无法识别。", "<p><strong>No text content.</strong></p>",
                 "<p>No text content&#46;</p>", "```html\n<p>empty</p>\n```", "图片中没有可识别的文字！"):
        assert validate_ocr_text(text) == ""
    table = "| 项目 | 数值 |\n|---|---|\n" + "".join(f"| 项目{i} | {i} |\n" for i in range(100))
    for text in ("A", "3", "±", "0:0\n58.29\n取消施法", "$x^2 + y^2 = z^2$", table, table + "X" * 600):
        assert validate_ocr_text(text) == text.strip()
    assert validate_ocr_text("```markdown\n# Title\n\n\nText\n```") == "# Title\n\nText"
    assert validate_ocr_text("<html><body><h1>标题</h1><p>正文内容</p></body></html>") == "# 标题\n\n正文内容"
    raw = "<table><tr><th>指标</th><th>值</th></tr><tr><td>营收</td><td>10亿</td></tr></table>"
    assert validate_ocr_text("# 报告\n\n" + raw + "\n\n结尾") == "# 报告\n\n| 指标 | 值 |\n|---|---|\n| 营收 | 10亿 |\n\n结尾"
    merged = raw.replace("<th>", '<th style="width: 1px" colspan="2">')
    output = validate_ocr_text(merged)
    assert "style=" not in output and 'colspan="2"' in output and output.count("\n<tr>") == 2
    assert raw in validate_ocr_text("example\n```html\n" + raw + "\n```\nend")
