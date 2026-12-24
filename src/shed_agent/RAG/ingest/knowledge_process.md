# 文档转换

`KnowledgeService.convert` 是 Shed 文献入库链路中的文档转换阶段。每次调用读取一份原件，返回标准化的 `ReadResult`，支持 `.pdf`、`.md` 与 `.markdown` 扩展名。PDF 默认通过 `PDFDocReader.read` 调用 MinerU Cloud 解析（凭据由 `MINERU_API_TOKEN` 提供），也可按规则或环境变量切换至本地 PyMuPDF；Markdown 直接在本地解码，不调用云端。

## 本地调用

```python
from pathlib import Path

from shed_agent.RAG import (
    DocumentProcessPayload, Knowledge, KnowledgeBase, KnowledgeService,
    resolve_file_import_process_config,
)


async def convert_paper(path: Path):
    kb = KnowledgeBase(id="papers")
    paper = Knowledge(id="paper-1", knowledge_base_id=kb.id, file_path=path, title=path.stem)
    config = resolve_file_import_process_config(kb, path.suffix, paper.process_overrides())
    payload = DocumentProcessPayload.from_knowledge(paper, config)
    service = KnowledgeService()
    result = await service.convert(payload, kb, paper, config)
    if result is None and paper.error_message:
        raise ValueError(paper.error_message)
    return await service.resolve_images(result) if result is not None else None
```

传入普通路径可直接读取。传入 `local://` 或 `originals/` 路径时，服务会在 `storage_root` 对应的托管目录中查找原件。文件直链可填入任务的 `file_url`，下载复用现有的地址和大小检查。已下载的任务优先使用 `file_path`。

## 配置与重试

- 新建知识库默认采用分块大小 512、重叠 50；显式传入空 `ChunkingConfig()` 时由分块器补齐为 512、80；父子块默认大小为 4096 和 384。
- `KnowledgeService` 和 Worker 共用 `PDFParserSettings`。默认使用 MinerU Cloud 的 `vlm`，不指定语言，不强制 OCR，开启公式与表格识别。每 2 秒轮询一次，MinerU 超时为 600 秒，外层 DocReader 调用上限仍为 1800 秒。通过 `PDF_PARSER_BACKEND=pymupdf` 可切换到本地解析。
- 用 `apply_knowledge_process_overrides(kb, paper, overrides)` 校验并更新内存中的文档元数据。文档级 `parser_engine_overrides` 优先于服务级同名参数。重解析前可调用 `service.preflight_reparse_engine(paper, config)` 检查路由和参数，此操作不会检查云端可用性。
- 默认只更新内存中的 `Knowledge`。已有文档行可使用 `repo = PostgresKnowledgeRepository(pool)`、`paper = await repo.get_knowledge_by_id(id)` 和 `KnowledgeService(repo=repo)`。旧任务在写失败状态时会核对知识库、路径、哈希和当前状态。
- 解析器明确拒绝文档时，转换返回 `None` 并记录失败。已取消、已完成或原件已替换的任务也返回 `None`，保留当前状态。读取或调用异常会抛出 `DocReaderError`。直接调用默认是最后一次，队列重试时传 `is_last_retry=False` 并复用相同的 `attempt`，到最后一次再传 `True`（默认文件任务最多重试 3 次）。

## 图片解析与本地存储

`convert()` 保留原有的 `ReadResult` 返回值。分块前调用 `await service.resolve_images(result)`，它会返回 `ResolvedDocument`。传给分块器的是 `markdown_content`，原件定位使用同一对象的 `source_index` 和 `source_blocks`。所有已保存图片在 `images`，OCR 和图注任务只使用 `multimodal_images`。

已有 `ReadResult` 的调用方也可以直接调用 `ImageResolver.resolve_and_store` 完成内联图片解析与落盘：

```python
from shed_agent.RAG import ImageResolver, LocalFileService


async def resolve(result, storage_root):
    store = LocalFileService(storage_root)
    return await ImageResolver().resolve_and_store(result, store)  # (markdown, images)
```

- 先解开图片外层链接，再依次处理 Markdown data URI、内嵌 HTML 的 data URI、裸 data URI、裸 `base64,` 和 `ImageRef`。代码示例、未提供字节的未知相对路径及 HTTP(S) 图片保持原样。不会根据 Markdown 路径读取本机其他文件。
- 每张内联图片最多 10 MiB，每篇最多 1,000 张且累计最多 100 MiB。四种内联语法各自前 30 张进入多模态处理。光栅图最多 16,777,216 像素，GIF 额外限制为 256 帧和累计 33,554,432 像素。可读尺寸的图标需要两轴都小于 64 像素，无法读取尺寸时按 512 字节和图元文件边界判断。
- 本地文件服务将新图片写入 `local://exports/`。MinerU 已存的 `local://images/` 图表直接复用，保留图注、页码和坐标。单独使用 PDF 解析器时仍会拒绝残留的图片载荷，走 `PDFDocReader` 时将这项检查推迟到图片解析后。
- 超额或损坏的内联图片替换为 `[image omitted]`，图标直接移除。折行边界不明时抛出 `AmbiguousInlineImageError`，分块前仍有载荷时抛出 `UnresolvedInlineImageError`。这些异常、内联写入失败及任务取消都会触发最长 5 秒的回滚，只清理本次写入的文件。单个普通附件写入失败时保留该引用并继续。

## 下游衔接

原始 `ReadResult` 的 `image_refs` 保留解析器引用，PDF 的 `prepared_document` 还保留解析阶段的图片与索引。Markdown 仅在清洗后的 UTF-8 字节与原件一致时生成精确定位。解析器会随每批图片改写同步调整码点范围。后续若再次改写正文，可用 `ingest.build_source_index` 将位置映射到最终文本。

转换阶段独立于召回通道。知识库沿用 `QAKnowledgeBase.additional_capabilities`，检索侧可通过已有的 `RagContainer.create_document_search` 接入扩展通道和权重。
