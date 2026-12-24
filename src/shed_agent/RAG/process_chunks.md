# PDF 和 Markdown 分块入库

常驻消费使用 [shed-rag-worker](../../../docs/research_worker.md)。下文的 `consume_one()` 示例适合单步调试和自定义宿主。升级时再次运行 `install_chunk_schema()` 可为 `rag_tasks` 安装通知触发器。

从 `shed_agent.RAG` 导入写入侧的 `Knowledge`、`KnowledgeService`、`PostgresKnowledgeRepository` 和 `ElasticsearchRetrieveRepository`。这些类继承已有转换或检索类，子包中的原类仍可单独使用。

## 首次初始化

使用项目的 `rag` 可选依赖，在目标 PostgreSQL 数据库中运行一次 `await install_chunk_schema(container.database)`。该函数先应用 `sql/search_result_schema.sql`，再应用 `chunk_schema.sql`，可重复执行。连接池的 `search_path` 决定安装位置。ES 8 的索引名沿用 `ELASTICSEARCH_INDEX`，默认 `xwrag_default`，第一次写入向量时检查或创建 `embedding` 映射。同一索引的向量维度必须一致。

旧版已有表也应重新执行 `install_chunk_schema`。升级会把图片计数器的 `counter_batch` 从 UUID 转成文本，保留现有批次和待处理数量，并为 `chunks` 补上默认值为 1 的 `flags` 推荐标记。

## 按 ID 批量读取知识库

升级时，`install_chunk_schema` 会为 `rag_knowledge_bases` 补上可空的 `deleted_at` 列。原有配置和生成的描述保持不变。

```python
from shed_agent.RAG import PostgresKnowledgeBaseRepository


async def load_libraries(container, kb_ids):
    repo = PostgresKnowledgeBaseRepository(container.database)
    libraries = await repo.get_knowledge_bases_by_ids(kb_ids)
    return {kb.id: kb for kb in libraries}
```

空列表直接返回 `[]`。非空列表只发起一次 PostgreSQL 查询，包含按 ID 指定的临时库，跳过不存在或已软删除的库。重复 ID 只返回一条记录，结果顺序由数据库决定。数据库或配置解析错误会传递给调用方。

仓储读取配置时统一解析通道开关。旧记录缺少 `indexing_strategy` 或其中没有设置任何布尔开关时，沿用顶层字段，缺省开启向量和关键词通道。显式关闭两路的知识库不参与这两路召回，也不会用于生成共享查询向量。旧库若从未保存图片存储绑定，需用完整配置重新调用 `save_knowledge_base`。

## 通过任务队列导入

首次部署和旧库升级都需执行 `install_chunk_schema`。入库服务会使用新增的 `document_dispatched_attempt` 判断同一轮是否已移交，并通过 `rag_document_images` 保存图片归属。已有知识库请用完整配置重新调用一次 `save_knowledge_base`，让后台任务可以读到原先未保存的分块和视觉配置。

```python
from shed_agent.RAG import PostgresKnowledgeBaseRepository


async def submit(container, kb, path, models):
    await PostgresKnowledgeBaseRepository(container.database).save_knowledge_base(kb)
    writer = container.create_knowledge_service(models=models)
    paper = await writer.import_document(kb.id, path)
    return paper.id


async def process_ready_documents(container, models):
    worker = container.create_knowledge_service(models=models)
    while await worker.consume_one():
        pass
```

`import_document` 将本地文件复制到托管目录，以 SHA-256 在同一知识库内去重。重复提交返回已有记录。文件直链使用 `await writer.import_document(kb.id, file_url=link, file_type="pdf")`，入队时按 URL 去重，首次下载成功后保存实际文件哈希和本地路径。直链最多 10 MiB，下载超时 60 秒。只支持 PDF、MD、Markdown 文件，不抓取网页。内部已分好的 Markdown 段落可由 `DocumentProcessPayload.passages` 传入，不和文件路径混用。

文档消费者只领取 `default` 队列中的 `document:process`。任务默认超时 2 小时，最多重试 3 次，单次 DocReader 调用默认超时 30 分钟。可通过 `WEKNORA_DOCUMENT_PROCESS_TIMEOUT` 和 `WEKNORA_DOCREADER_CALL_TIMEOUT` 指定如 `1h30m` 的时长。宿主可直接调用 `await worker.process_document(payload)` 按 ID 加载处理，或用 `await worker.handle(task, retry_count=n)` 接入外部执行器。调度器负责反复领取到期任务并运行下文的图片和后处理消费者。

PDF 默认使用 MinerU Cloud。离线处理可在 `ChunkingConfig.parser_engine_rules` 设置 `(ParserEngineRule(file_types=("pdf",), engine="pymupdf"),)`。文档中的简单表格转成 Markdown，合并单元格等复杂表格保留分行 HTML。正文远程图片通过安全下载器写入本地，Markdown 和 HTML 图片各最多成功处理 30 张，每张上限 10 MiB，超时 15 秒。失败时保留原引用。使用自定义 `storage_root` 时，文档和图片消费者应配置同一根目录。

## 直接处理已有的本地文件

```python
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

from shed_agent.RAG import (
    DocumentProcessPayload, Knowledge, KnowledgeBase, PostgresKnowledgeBaseRepository, PostgresKnowledgeRepository,
    open_rag_container, resolve_file_import_process_config,
)


async def import_file(path: Path, kb: KnowledgeBase, models):
    path = path.resolve(strict=True)
    config = resolve_file_import_process_config(kb, path.suffix)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    paper = Knowledge(
        id=str(uuid4()), knowledge_base_id=kb.id, title=path.stem,
        file_name=path.name, file_type=path.suffix[1:].lower(), file_path=path,
        file_size=path.stat().st_size, file_hash=digest, embedding_model_id=kb.embedding_model_id,
    )
    async with open_rag_container() as container:
        # 使用默认后处理仓储时，在创建或更新知识库时注册一次配置。
        await PostgresKnowledgeBaseRepository(container.database).save_knowledge_base(kb)
        repo = PostgresKnowledgeRepository(container.database)
        await repo.create_knowledge(paper)
        service = container.create_knowledge_service(models=models)
        task = DocumentProcessPayload.from_knowledge(paper, config)
        chunks = await service.process_document(task, kb, paper)
        if paper.parse_status == "failed":
            raise RuntimeError(paper.error_message)
        return paper, chunks
```

示例直接引用本地原件，调用方负责保留文件。可通过 `document_reader` 注入已有阅读器。

已有解析结果时直接调用 `await service.process_chunks(kb, paper, parts, options, payload=task)`。`parts` 是 `ParsedChunk` 序列，写入后各非空块的 `chunk_id` 会填入实际 UUID。`ProcessChunksOptions.parent_chunks` 中父块按数组位置与 `parent_index` 对应；`-1` 表示独立块。`split_document` 可将现有 `ResolvedDocument` 和 `ChunkingConfig` 转成这两组块及需发送的图片。

## 状态、重试和队列

- `build_document_task` 将缺省的 `attempt` 设为 1。直接调用时零代次只能认领尚未启动的记录。转换、分块、追踪及下游消息使用同一正代次。
- 重新处理同一文献使用原 ID，可从 `repo.get_knowledge_by_id` 加载记录。新一轮任务递增 `attempt`，同轮重试沿用相同值。`completed`、`finalizing`、`cancelled`、`deleting` 会阻止处理。重新解析已完成文献前，由发起方显式将对应记录恢复为 `pending` 并更新代次。
- 启用向量索引时，百炼适配器在 ES 映射预检和 PostgreSQL 分块替换前，检查密钥是否已配置，并逐窗口校验整篇文献。校验使用拼入标题、章节路径并清理内嵌图片数据后的实际输入。缺少密钥、输入为空或单条超过 32,000 个 UTF-8 字节时，任务直接标记为 `failed`，保留旧分块和旧索引，不发送模型请求，也不退避重试。纯关键词入库跳过向量预检。本地预检无法确认远端鉴权是否通过。
- PostgreSQL 在单个事务中替换分块，单批 500 条。ES 只索引正文，标题和章节路径仅拼入索引内容。维度冲突直接记录失败。`is_last_retry=False` 时，映射预检的网络、限流或服务端故障及可重试的批量索引错误会继续抛出，最后一次失败写入 `failed`。已记录终态失败或任务已过期时返回 `None`。
- PostgreSQL 与 ES 没有分布式事务。索引写入失败或协程中断时，会尝试清理本轮分块及索引。默认 PostgreSQL 队列在一个事务中提交文献状态、图片归属、计数器和下游消息。其他队列逐张发送，部分发送后只释放未发送的名额。
- 只有启用向量通道时才解析 `models.get_embedding_model`。纯关键词入库无需 Embedding 密钥，正文、图片文本、摘要和派生问题都向索引写入器传入 `embedder=None`，清理索引时维度为 0。自定义写入路由通过 `resolve_index_engine(store_id)` 提供 `CompositeIndexEngine`。共享路由按知识库通道开关筛选，同一写入实例的通道合并为一次写入。
- 入库成功后文献可检索。有可用图片且开启多模态时，先登记 `rag_multimodal_pending`，再发送 `image:multimodal`。没有图片任务或全部发送失败时直接发送 `knowledge:post_process`。
- 有正文或待处理图片时，状态保留 `processing`。只有两者都为空时直接置为 `completed`。图片消费完成后仅发送后处理任务，后续的摘要、派生问题和文献完成状态仍由后处理消费者负责。

## 异步后处理

默认的 `PostgresKnowledgeBaseRepository` 保存文档、图片和后处理所需配置，不保存视觉模型的接口密钥。对已软删除的知识库调用 `save_knowledge_base` 会抛出 `KnowledgeBaseNotFoundError`，原配置和删除标记保持不变。若已有知识库目录，可在创建服务时传入 `kb_repo`，由其实现 `get_knowledge_base_by_id`。开启知识库描述时还需实现 `get_generated_profile` 和 `update_generated_profile`。

```python
from shed_agent.RAG import ShedPostProcessModels


async def consume_ready_tasks(container, kb, llm, embeddings):
    # llm 是已配置默认模型的 shed_llm.LLM，embeddings 是已有的嵌入模型目录。
    # 若问题或知识库描述单独指定了模型，将对应 ID 与客户端也加入 chats。
    models = ShedPostProcessModels(chats={kb.summary_model_id: llm}, embeddings=embeddings)
    worker = container.create_knowledge_post_process_service(models=models)
    while await worker.consume_one():
        pass
```

每次 `consume_one()` 领取一条到期消息，返回 `False` 表示此刻没有可领取的任务。常驻宿主需继续轮询，才能消费延迟重试和知识库描述。传入 `queue="postprocess"`、`"summary"` 或 `"question"` 可以分开部署。图片仍由图片消费者领取。外部调度器可调用 `await worker.handle(task, retry_count=n)` 并自行确认和重试。使用 `LocalTaskQueue` 时，各生产者和消费者应共用同一实例。

- 文献进入 `processing` 后，同一解析代次只允许一次状态交接。无子任务时直接完成。否则进入 `finalizing`，摘要占一个名额，每批问题占一个。默认 PG 队列将交接与入队原子提交。其他队列发送失败时逐项释放未发送的名额。最后一个子任务成功或耗尽重试后，文献转为 `completed`，摘要结果另看 `summary_status`。请从仓储重读文献状态。
- 摘要默认开启，单篇可用 `KnowledgeProcessOverrides(summary_enabled=False)` 覆盖。使用知识库的 `summary_model_id`。正文按位置重建，摘要输入默认 8192 字符、输出预算 1024 token。未配置模型、无正文或内容不足时标记 `failed`。模型生成重试耗尽时保存首个正文块前 500 个字符用于展示。只有成功摘要才会生成检索块。
- 问题默认关闭。开启 `QuestionGenerationConfig(enabled=True)` 且启用向量或关键词任一路时，每 20 个有效正文块发送一批。每块默认 3 问，最多 10 问。每批只发送 ID，消费时回读正文、相邻块和图片信息。模型默认继承摘要模型。输出预算由 `GENERATE_QUESTIONS_MAX_TOKENS` 设置，默认 2048。
- 摘要和问题任务默认 30 分钟超时，最多重试 3 次。模型由宿主通过 `PostProcessModelService` 提供。聊天实例的 `chat` 接收 `ChatMessage` 序列及 `temperature`、`max_tokens`、`thinking`，返回 `ChatResponse`。显式指定问题模型时还会通过 `get_model_by_id` 验证模型类型和启用状态。索引复用原有 `get_embedding_model` 与 ES 写入服务。
- 可选的知识库描述使用 `PostProcessKnowledgeBase` 和 `KnowledgeBaseProfileConfig(enabled=True)`。它仅汇总可用文献的标题、类型、已有画像和 `custom_metadata` 中的 `tags` 与 `folder_path`。任务按知识库和 30 秒时间窗去重，不计入文献待完成数量。输出预算 `KNOWLEDGE_BASE_PROFILE_MAX_TOKENS` 默认 2048，超时 5 分钟，最多重试 2 次。

## 异步图片消费

已有数据库先重新执行一次 `await install_chunk_schema(container.database)`。升级会为 `rag_tasks` 增加领取标识、可用时间、重试次数和失败类型，为 `rag_multimodal_pending` 增加已结算的图片序号。已有任务保留。

由宿主在容器存活期间显式调度。下例处理当前到期的所有图片，遇到空队列或仅剩延迟任务就返回。常驻服务需周期性再次调用，或启动多个协程并行领取。导入函数本身不会启动后台任务。

```python
from shed_agent.RAG import SmartOCRPipeline


async def consume_due_images(container, libraries, captioner, ocrer, models, storage_root):
    service = container.create_image_multimodal_service(
        kb_repo=libraries,
        pipeline=SmartOCRPipeline(captioner=captioner, ocrer=ocrer),
        models=models,
        storage_root=storage_root,
    )
    while await service.consume_one():
        pass
```

- `libraries.get_knowledge_base_by_id(kb_id)` 异步返回写入侧的 `KnowledgeBase`，缺失时返回 `None` 或抛出 `KnowledgeBaseNotFoundError`。VLM 配置需启用。单模型场景可直接注入上面的固定管线。多模型场景传入 `resolve_pipeline`，由该异步函数接收生效的 `VLMConfig` 并返回 `SmartOCRPipeline`。解析单篇指定的模型失败时，若知识库配置了另一个可用模型，会用知识库配置再试一次。
- `consume_one()` 每次只领取一个到期的 `image:multimodal`，负责确认、延迟重试和归档。返回值表示是否领到了任务。默认使用 PostgreSQL，领取期间不占用长事务。内存模式需向导入和消费传入同一个 `LocalTaskQueue`。宿主取消协程会归还任务，不增加重试次数。
- 使用外部调度器时可直接 `await service.handle(task, retry_count=n)`，其中 `task` 是生产端的 `QueuedTask`，外部调度器负责领取和确认。单次处理成功返回 `ImageProcessResult`，忽略旧任务或孤立任务时返回 `None`。`SkipImageRetry` 表示永久失败，其他异常按预算重试。默认每次超时 30 分钟，首次执行后最多重试 3 次，内置队列依次延迟 5、10、15 秒。最终失败记录在 `rag_tasks.failure` 或 `LocalTaskQueue.failed_images`。
- `attempt` 表示文献解析代次，正数必须等于文献当前代次，0 兼容未标记代次的旧任务。`retry_count` 只跟踪当前图片的投递。取消、删除、永久失败和重试耗尽仍结算本批次的图片。最后一张结算后发送 `knowledge:post_process`。发送暂时失败时仅重试收尾，不重新执行模型。
- 当 `timeout_seconds <= 0` 时不限制单次执行时长。内置 PostgreSQL 消费者每 10 分钟续租一次，租期为 30 分钟加 30 秒。回收失联任务的租约会消耗一次重试预算，最后一次执行仍失联时只结算和归档。宿主主动取消时最多等待 10 秒归还任务，归还失败仍向调用方传播取消信号。
- PostgreSQL 以文献、批次号和已完成序号判断计数器归属。`expires_at` 记录 24 小时空闲时间，积压超过该时间的当前批次仍可写入和结算。成功递减计数后续期，收尾时原子地删除计数器并写入后处理任务。
- 模型适配器应传递带 `status_code` 或 `response.status_code` 的异常，或保留原始异常链。HTTP 4xx 除 408 和 429 外不重试。读取超时、限流和服务端故障保留重试机会。无法解码的消息直接归档，不使用未校验的字段释放名额。
- ES 的单条和批量写入均用 `source_id` 作为文档 `_id`。同批次重投图片时，PG 和 ES 复用每类子块的 ID。升级前由 ES 自动分配 ID 的存量文档不会自动合并，已有重复记录的文献可通过重新解析重建索引。

## 单图 SmartOCR

启用文献多模态处理后，PDF 和 Markdown 的图片均使用 `smartocr`，无需选择管线。旧记录的管线名、观察开关及 `default.*` 手动参数不会改变调度。单篇文献可通过 `KnowledgeProcessOverrides.image_pipeline_params` 整组覆盖知识库的 SmartOCR 参数。图片向量开关独立生效。

直接调用时传入已构造的 `ImageMultimodalPayload`。可用 `build_image_multimodal_payloads(knowledge, kb, images, chunks, metadata, task)` 为选中的 `StoredImage` 生成与入队相同的配置快照，其中 `chunks` 为已填入正文块 ID 的 `ParsedChunk` 序列。下例中 `captioner` 与 `ocrer` 是宿主已选定的模型，可以由同一个对象提供两种能力。单图处理不读取队列、不释放图片计数器、不启动后处理。

```python
from shed_agent.RAG import SmartOCRPipeline, resolve_process_config


async def process_one(container, kb, knowledge, payload, captioner, ocrer, models, storage_root):
    effective = resolve_process_config(kb, knowledge.process_overrides())
    service = container.create_image_multimodal_service(
        pipeline=SmartOCRPipeline(captioner=captioner, ocrer=ocrer),
        models=models, storage_root=storage_root,
    )
    return await service.process_image(payload, kb, vlm_config=effective.vlm_config)
```

图片须为与导入时相同存储根目录下的 `local://` 资产。观察和描述合用一次请求，图注自定义指令只进入该请求。默认在大段文字、数据图或策略依赖的属性未回答时执行 OCR。仅以下列带命名空间的参数控制 SmartOCR。

| `image_pipeline_params` 键 | 默认值 | 作用 |
| --- | --- | --- |
| `smartocr.preprocess.mode` | `off` | `auto` 按文字、边距和方向决定纠偏，`always` 在每次 OCR 前尝试纠偏 |
| `smartocr.ocr_on_unobserved` | `true` | 没有规则命中且属性缺失时仍执行 OCR |
| `smartocr.observation.thinking_enabled` | `false` | 观察请求的思考开关 |
| `smartocr.ocr.thinking_enabled` | `false` | 转录请求的思考开关 |
| `smartocr.observation.caption_enabled` | `true` | 是否保留观察得到的图注 |

可将文档阅读器的纠偏能力传给 `SmartOCRPipeline(preprocessor=..., captioner=..., ocrer=...)`。没有该能力、拒绝处理、失败或 60 秒超时时使用原图。纠偏只影响 OCR。SHA-256 和图片向量均使用原始字节。扫描页使用专用 OCR 提示词并跳过图片向量。

OCR 与图注子块携带父块、定位和同一份 `image_info`。观察失败仍可保留 OCR，OCR 失败且图注有效时返回 `partial_failure`。提取失败且没有内容时抛出 `ImageExtractionError`，真正无内容时返回 `skipped_no_content`。文本先入 PostgreSQL 再写索引，成功后仅将 `status` 更新为 2。索引失败保留原记录，`indexed` 表示文本索引结果，`image_vector` 单独报告图片向量状态。

图片向量开关默认关闭。开启后仍要求知识库允许向量检索，且注入的嵌入模型实现 `ImageEmbedder` 并支持图片。向量子块沿用图注，缺失时沿用 OCR，位置保存在 `image_info` 中。自定义向量写入器可通过 `PrecomputedVectorWriter.batch_index_vectors` 接收按序配对的索引行和预计算向量。纯关键词与其他扩展通道只接收文本。
