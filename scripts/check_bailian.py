"""手动联调百炼北京地域。仅发送固定示例和内存里的测试图，会消耗 API 额度。"""

import asyncio
from io import BytesIO
from pathlib import Path

from PIL import Image

from shed_agent.RAG import BailianAPIError, BailianSettings, open_bailian_models, prepare_image
from shed_agent.RAG.retrieval.embedder import embed_query


async def main() -> int:
    config = BailianSettings.from_env(env_file=Path(__file__).resolve().parents[1] / ".env")
    data = BytesIO()
    Image.new("RGB", (128, 128), "red").save(data, format="PNG")
    query = "Which item is red?"
    documents = ["A blue circle.", "A red square."]
    failures = 0
    async with open_bailian_models(config) as models:
        embedder, reranker = models.embedder, models.reranker
        picture = prepare_image(data.getvalue(), embedder.image_limits())
        checks = [
            ("query embedding", embed_query, (embedder, query)),
            ("document embedding", embedder.batch_embed, (documents,)),
            ("image embedding", embedder.batch_embed_images, ([picture],)),
            ("text rerank", reranker.rerank, (query, documents)),
            ("image rerank", reranker.rerank_images, (query, [picture])),
        ]
        for name, operation, args in checks:
            try:
                result = await operation(*args)
            except (BailianAPIError, ValueError) as error:
                failures += 1
                print(f"{name} failed: {error}")
                continue
            if name.endswith("embedding"):
                print(f"{name} OK ({embedder.get_dimensions()} dimensions)")
            else:
                print(f"{name} OK (indices: {[row.index for row in result]})")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
