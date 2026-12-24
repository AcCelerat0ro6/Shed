"""SmartOCR 云端视觉模型适配器（阿里云百炼 Qwen 图注 + 硅基流动 PaddleOCR-VL）。

本模块通过共享 ``httpx.AsyncClient`` 连接池以 OpenAI 兼容 ``/chat/completions`` 接口对接
两路专用视觉服务，并在每次请求中按目标供应商独立注入鉴权头，防范跨供应商凭据串用：
1. **管线上下文工厂**（``open_image_pipeline``）：既支持脚本独立联调，也由 ``RagContainer``
   在写入模式下统一托管生命周期；
2. **百炼图注观察器**（``BailianCaptioner``）：面向 ``qwen4-35b-a3b``，单次观察同步产出
   SmartOCR 属性行与语义图注，并支持按需切换 ``enable_thinking`` 与输出预算；
3. **硅基流动 OCR 转录器**（``SiliconFlowOCRer``）：面向 ``PaddlePaddle/PaddleOCR-VL-1.5``，
   自动将管线内置通用转录提示词映射为模型专用的 ``"OCR:"`` 任务指令，同时保留显式传入的
   表格/公式专用指令。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field

import httpx

from ..retrieval.imageprep import ImageLimits, prepare_image
from ..settings import ImageModelSettings
from .image_attrs import VLM_OCR_PROMPT, VLM_OCR_SCANNED_PDF_PROMPT
from .image_pipeline_smartocr import SmartOCRPipeline, TruncatedCompletionError


# ---------------------------------------------------------------------------
# 1. 管线上下文工厂与异常定义
# ---------------------------------------------------------------------------
@asynccontextmanager
async def open_image_pipeline(
    settings: ImageModelSettings | None = None, *, transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[SmartOCRPipeline]:
    """创建并托管共享 HTTP 连接池的 ``SmartOCRPipeline``（支持独立运行或由 ``RagContainer`` 托管）。"""
    config = settings if settings is not None else ImageModelSettings.from_env()
    async with httpx.AsyncClient(transport=transport) as client:
        yield SmartOCRPipeline(captioner=BailianCaptioner(config, client), ocrer=SiliconFlowOCRer(config, client))


class ImageModelAPIError(RuntimeError):
    """脱敏的云端视觉接口异常：仅保留 HTTP 状态码供队列重试判定，不携带响应体、图片或鉴权头。"""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# 2. 视觉客户端基类与两路模型适配器
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _VisionClient:
    """OpenAI 兼容多模态聊天补全底层客户端，支持可选信号量限流与禁用重定向。"""

    settings: ImageModelSettings
    client: httpx.AsyncClient = field(repr=False)
    limiter: asyncio.Semaphore | None = field(default=None, repr=False, compare=False)

    async def _complete(
        self, image: bytes, prompt: str, *, base_url: str, model: str, key: str, **options: object,
    ) -> str:
        if not prompt.strip():
            raise ValueError("image model prompt is empty")
        url = await asyncio.to_thread(_image_url, image)
        content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]
        try:
            async with self.limiter or nullcontext():
                response = await self.client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model, "messages": [{"role": "user", "content": content}], "stream": False, **options},
                    timeout=self.settings.timeout_sec, follow_redirects=False,
                )
        except httpx.RequestError as exc:
            # 保留连接错误与读取超时的类型，供图片任务判断是否重试。
            raise type(exc)(f"{model} request failed ({type(exc).__name__})") from None
        return _completion_text(response, model)


class BailianCaptioner(_VisionClient):
    """阿里云百炼多模态观察适配器：一次请求同时产出 SmartOCR 所需的属性与论文图表描述。"""

    async def observe(self, image: bytes, prompt: str, *, thinking: bool = False) -> str:
        """发送观察请求并返回非空响应文本；开启思考模式时自动放宽 ``max_tokens`` 预算。"""
        cfg = self.settings
        if not cfg.caption_api_key:
            raise ImageModelAPIError("CAPTION_API_KEY is required")
        text = await self._complete(
            image, prompt, base_url=cfg.caption_base_url, model=cfg.caption_model, key=cfg.caption_api_key,
            enable_thinking=thinking, max_tokens=8192 if thinking else 1024,
        )
        if not text.strip():
            raise ImageModelAPIError("empty caption observation")
        return text


class SiliconFlowOCRer(_VisionClient):
    """硅基流动 PaddleOCR-VL 转录适配器（基于任务指令驱动，不支持通用 VLM 思考开关）。"""

    async def ocr(self, image: bytes, prompt: str = "OCR:", *, thinking: bool = False) -> str:
        """以零温度执行高精度版面/文字转录；自动映射通用提示词为 ``"OCR:"`` 任务指令。"""
        cfg = self.settings
        if not cfg.ocr_api_key:
            raise ImageModelAPIError("OCR_API_KEY is required")
        # 仅替换管线内置的通用转录提示，保留直接指定的表格、公式等专用指令。
        if prompt in (VLM_OCR_PROMPT, VLM_OCR_SCANNED_PDF_PROMPT):
            prompt = "OCR:"
        return await self._complete(
            image, prompt, base_url=cfg.ocr_base_url, model=cfg.ocr_model, key=cfg.ocr_api_key,
            temperature=0, max_tokens=4096,
        )


# ---------------------------------------------------------------------------
# 3. 内部图像编码限制与补全响应校验辅助
# ---------------------------------------------------------------------------
# 为 Base64 编码膨胀及提示词预留空间，优先透传原始图表。
_IMAGE_LIMITS = ImageLimits(max_bytes=7_000_000, mime_types=("image/png", "image/jpeg", "image/webp"))


def _image_url(image: bytes) -> str:
    """按安全字节上限与允许格式预处理原图并编码为 ``data:`` URI。"""
    return prepare_image(image, _IMAGE_LIMITS).data_uri()


def _completion_text(response: httpx.Response, model: str) -> str:
    """严格校验 OpenAI 兼容响应，识别 ``finish_reason == "length"`` 截断与拒答情形。"""
    if not response.is_success:
        raise ImageModelAPIError(f"{model} HTTP {response.status_code}", response.status_code)
    try:
        body = response.json()
    except ValueError:
        raise ImageModelAPIError(f"{model} returned invalid JSON") from None
    choices = body.get("choices") if isinstance(body, dict) and not body.get("error") else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ImageModelAPIError(f"{model} returned no completion")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise TruncatedCompletionError(f"{model} reached its output limit")
    message = choice.get("message")
    if choice.get("finish_reason") != "stop" or not isinstance(message, dict) or message.get("refusal"):
        raise ImageModelAPIError(f"{model} did not complete normally")
    content = message.get("content")
    if not isinstance(content, str):
        raise ImageModelAPIError(f"{model} returned invalid content")
    return content
