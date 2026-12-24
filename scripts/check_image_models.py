"""联调两路图片模型。各发一次合成测试图，不读文献或数据库。"""

import asyncio
from io import BytesIO

import httpx
from PIL import Image, ImageDraw, ImageFont

from shed_agent.RAG import (
    ImageModelAPIError, TruncatedCompletionError, VLMConfig, build_image_attrs_prompt, build_vlm_ocr_prompt,
    open_image_pipeline, parse_image_attrs_response, validate_ocr_text,
)


def _fixture() -> bytes:
    image = Image.new("RGB", (640, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 40), "SHED 2026", fill="black", font=ImageFont.load_default(size=64))
    draw.text((48, 148), "Sample A     120     340", fill="black", font=ImageFont.load_default(size=38))
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


async def main() -> int:
    image = _fixture()
    failed = False
    async with open_image_pipeline() as pipeline:
        try:
            prompt = build_image_attrs_prompt(VLMConfig(), "zh-CN")
            observation = parse_image_attrs_response(await pipeline.captioner.observe(image, prompt, thinking=False))
            if not observation.description or len(observation.attrs) < 2:
                raise ImageModelAPIError("missing description or image attributes")
            print("Caption OK (description and image attributes)")
        except (ImageModelAPIError, TruncatedCompletionError, httpx.RequestError) as exc:
            print(f"Caption failed: {exc}")
            failed = True

        # 独立验证 OCR，避免测试图因文字稀疏被日常管线跳过。
        try:
            raw = await pipeline.ocrer.ocr(image, build_vlm_ocr_prompt(""), thinking=False)
            text = validate_ocr_text(raw)
            if "SHED2026" not in "".join(text.upper().split()):
                raise ImageModelAPIError("expected sample text missing")
            print("OCR OK (SHED 2026)")
        except (ImageModelAPIError, TruncatedCompletionError, httpx.RequestError, ValueError) as exc:
            print(f"OCR failed: {exc}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
