"""图注与 OCR 离线契约、任务策略和容器接线。"""

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from shed_agent.RAG import (
    ElasticsearchRetrieveRepository, ImageModelAPIError, ImageModelSettings, ImageMultimodalPayload,
    KnowledgeBase, RagContainer, RagSettings, TruncatedCompletionError, VLMConfig, build_image_attrs_prompt,
    is_permanent_vlm_failure, open_image_pipeline, open_rag_container,
)
from shed_agent.RAG.multimodal.image_task_errors import image_failure_summary

CONFIG = ImageModelSettings(caption_api_key="caption-secret", ocr_api_key="ocr-secret", timeout_sec=12)
PAYLOAD = ImageMultimodalPayload(
    knowledge_id="doc", knowledge_base_id="kb", language="zh-CN", chunk_id="parent", image_url="local://plot.png",
)
OBSERVATION = "contain.text: block\ncontain.data_visual: true\nDESCRIPTION: 销量随时间变化。"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def png():
    data = BytesIO()
    Image.new("RGB", (80, 80), "white").save(data, format="PNG")
    return data.getvalue()


def _reply(text, finish="stop"):
    message = {"content": text, "reasoning_content": "private reasoning"}
    return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": message}]})


def test_settings(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("OCR_API_KEY=ocr-secret\nCAPTION_API_KEY=local\nIMAGE_MODEL_TIMEOUT_SEC=12\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHED_RAG_ENV_FILE", raising=False)
    monkeypatch.setenv("CAPTION_API_KEY", "caption-secret")
    monkeypatch.delenv("OCR_API_KEY", raising=False)
    monkeypatch.delenv("IMAGE_MODEL_TIMEOUT_SEC", raising=False)
    assert ImageModelSettings.from_env() == CONFIG
    assert RagSettings.from_env({"CAPTION_API_KEY": "caption-secret"}, env_file=path).image_models == CONFIG
    assert ImageModelSettings.from_env({}) == ImageModelSettings()
    assert "secret" not in repr(CONFIG)
    assert "pk-private" not in image_failure_summary(ValueError("error pk-private"))


@pytest.mark.parametrize("key,value", [
    ("CAPTION_BASE_URL", "https://dashscope.aliyuncs.com@other.com/compatible-mode/v1"),
    ("OCR_BASE_URL", "http://api.siliconflow.cn/v1"), ("OCR_API_KEY", "bad\nheader"),
    ("CAPTION_MODEL", "other"), ("OCR_MODEL", "other"), ("IMAGE_MODEL_TIMEOUT_SEC", "nan"),
    ("IMAGE_MODEL_TIMEOUT_SEC", "no"), ("IMAGE_MODEL_TIMEOUT_SEC", "0"),
])
def test_bad_settings(key, value):
    with pytest.raises(ValueError, match=key):
        ImageModelSettings.from_env({key: value})


@pytest.mark.anyio
async def test_image_service_generates_both_children(tmp_path, png):
    @asynccontextmanager
    async def database(settings):
        yield Mock()

    calls = []

    def respond(request):
        calls.append(request)
        return _reply(OBSERVATION if len(calls) == 1 else "2025: 120\n2026: 340")

    def elastic(request):
        return httpx.Response(200, json={"version": {"number": "8.16.0"}})

    async with open_rag_container(
        RagSettings(image_models=CONFIG), open_database=database, engine_factory=ElasticsearchRetrieveRepository,
        transport=httpx.MockTransport(elastic), image_transport=httpx.MockTransport(respond),
    ) as rag:
        service = rag.create_image_multimodal_service(storage_root=tmp_path)
        assert service.pipeline is rag.image_pipeline
        custom = Mock()
        assert rag.create_image_multimodal_service(pipeline=custom, storage_root=tmp_path).pipeline is custom
        assert rag.create_image_multimodal_service(resolve_pipeline=AsyncMock(), storage_root=tmp_path).pipeline is None
        repo = AsyncMock()
        service = replace(service, chunk_repo=repo)
        url = await service.file_service.save_bytes(png, "plot.png")
        cfg = VLMConfig(enabled=True, model_id=CONFIG.caption_model, custom_instructions="保留图例")
        kb = KnowledgeBase(id="kb", vlm_config=cfg, keyword_enabled=False, vector_enabled=False)
        # 单篇模型未注册时，沿用项目约定回退到知识库模型和知识库提示词。
        override = VLMConfig(enabled=True, model_id="unregistered", custom_instructions="unused")
        result = await service.process_image(replace(PAYLOAD, image_url=url), kb, vlm_config=override)
        repo.create_chunks.assert_awaited_once_with(result.text_chunks)
        assert [(row.chunk_type, row.content) for row in result.text_chunks] == [
            ("image_ocr", "2025: 120\n2026: 340"), ("image_caption", "销量随时间变化。"),
        ]
        assert result.extraction.observation_result == "all_done"
        assert result.extraction.ocr_result == "done"
    assert service.pipeline.captioner.client.is_closed
    assert len(calls) == 2
    for i, request in enumerate(calls):
        assert str(request.url) == (CONFIG.caption_base_url, CONFIG.ocr_base_url)[i] + "/chat/completions"
        assert request.headers["Authorization"] == "Bearer " + (CONFIG.caption_api_key, CONFIG.ocr_api_key)[i]
        assert request.extensions["timeout"]["read"] == 12
        body = json.loads(request.content)
        assert body["model"] == ("qwen4-35b-a3b", "PaddlePaddle/PaddleOCR-VL-1.5")[i]
        assert body["stream"] is False
        assert body.get("enable_thinking") is (False if i == 0 else None)
        assert body["messages"] == [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            {"type": "text", "text": (build_image_attrs_prompt(cfg, "zh-CN"), "OCR:")[i]},
        ]}]


@pytest.mark.anyio
async def test_default_pipeline_respects_knowledge_base_model(tmp_path):
    container = RagContainer(Mock(), Mock(), Mock(), Mock())
    unconfigured = container.create_image_multimodal_service(storage_root=tmp_path)
    assert unconfigured.pipeline is None and unconfigured.resolve_pipeline is None
    respond = Mock()
    async with open_image_pipeline(CONFIG, transport=httpx.MockTransport(respond)) as pipeline:
        container = replace(container, image_pipeline=pipeline)
        service = container.create_image_multimodal_service(storage_root=tmp_path)
        for cfg in (
            VLMConfig(),
            VLMConfig(enabled=True, model_id="different-model"),
            VLMConfig(model_name=CONFIG.caption_model, base_url="https://example.com/v1", api_key="other"),
        ):
            with pytest.raises(LookupError):
                await service.process_image(PAYLOAD, KnowledgeBase(id="kb", vlm_config=cfg))
        respond.assert_not_called()
        custom = container.create_image_multimodal_service(pipeline=pipeline, storage_root=tmp_path)
        assert custom.resolve_pipeline is None


@pytest.mark.anyio
async def test_skip_ocr_or_forward_specialized_prompt(png):
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return _reply("contain.text: none\ncontain.data_visual: false\nDESCRIPTION: 海面。")

    async with open_image_pipeline(CONFIG, transport=httpx.MockTransport(respond)) as pipeline:
        payload = replace(PAYLOAD, image_pipeline_params={"smartocr.observation.thinking_enabled": True})
        result = await pipeline.run(payload, png)
        assert result.ocr_result == "skipped_attr_policy" and result.caption == "海面。"
        assert len(calls) == 1 and calls[0]["enable_thinking"] is True
        await pipeline.ocrer.ocr(png, "Formula Recognition:", thinking=True)
        assert calls[1]["messages"][0]["content"][1]["text"] == "Formula Recognition:"
        assert "enable_thinking" not in calls[1]


@pytest.mark.anyio
async def test_fallback_and_missing_credentials(png):
    respond = Mock(return_value=_reply("scanned text"))
    async with open_image_pipeline(replace(CONFIG, caption_api_key=""), transport=httpx.MockTransport(respond)) as p:
        result = await p.run(replace(PAYLOAD, image_source_type="scanned_pdf"), png)
        assert result.ocr_text == "scanned text" and result.observation_result == "failed"
        assert "CAPTION_API_KEY" in str(result.error)
        request = respond.call_args.args[0]
        assert json.loads(request.content)["messages"][0]["content"][1]["text"] == "OCR:"
    async with open_image_pipeline(replace(CONFIG, ocr_api_key=""), transport=httpx.MockTransport(respond)) as p:
        with pytest.raises(ImageModelAPIError, match="OCR_API_KEY"):
            await p.ocrer.ocr(png, "OCR:", thinking=False)
        with pytest.raises(ValueError):
            await p.captioner.observe(b"bad", "prompt", thinking=False)
    assert respond.call_count == 1


@pytest.mark.anyio
async def test_truncated_output_never_indexed(png):
    respond = Mock(side_effect=[_reply(OBSERVATION), _reply("partial", "length"), _reply("partial", "length")])
    async with open_image_pipeline(CONFIG, transport=httpx.MockTransport(respond)) as pipeline:
        result = await pipeline.run(PAYLOAD, png)
        assert result.caption and not result.ocr_text and result.ocr_error_code == "OCR_TRUNCATED"
        with pytest.raises(TruncatedCompletionError):
            await pipeline.captioner.observe(png, "prompt", thinking=False)


@pytest.mark.anyio
@pytest.mark.parametrize("response,permanent", [
    (httpx.Response(401, text="secret"), True), (httpx.Response(429, text="secret"), False),
    (httpx.Response(503, text="secret"), False), (httpx.Response(200, text="secret"), False),
    (httpx.Response(200, json={"error": "secret"}), False), (_reply(None), False),
    (_reply("secret", "content_filter"), False), (_reply("  "), False),
    (httpx.Response(307, headers={"location": "https://example.org/"}), False),
    (httpx.ConnectError("secret"), True), (httpx.ReadTimeout("secret"), False),
])
async def test_safe_failure_and_queue_policy(png, response, permanent):
    respond = Mock(side_effect=[response])
    async with open_image_pipeline(CONFIG, transport=httpx.MockTransport(respond)) as pipeline:
        with pytest.raises((ImageModelAPIError, httpx.RequestError)) as error:
            await pipeline.captioner.observe(png, "secret", thinking=False)
    assert is_permanent_vlm_failure(error.value) is permanent
    assert "secret" not in str(error.value) + image_failure_summary(error.value)
    assert respond.call_count == 1


@pytest.mark.anyio
async def test_cancellation(png):
    async with open_image_pipeline(CONFIG, transport=httpx.MockTransport(Mock(side_effect=asyncio.CancelledError))) as p:
        with pytest.raises(asyncio.CancelledError):
            await p.run(PAYLOAD, png)
