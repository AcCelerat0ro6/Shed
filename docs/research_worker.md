# 文献入库后台 Worker

调用方在 [`import_document()`](../src/shed_agent/RAG/indexing/knowledge_process.py) 返回后即可退出。独立的 `shed-rag-worker` 进程负责解析、索引、图片处理、摘要、问题和知识库画像。`shed --profile research` 仍使用只读检索容器。切换或关闭聊天会话不会停止 Worker。

## 启动与升级

1. 在项目根目录执行 `uv sync --locked --extra rag`。需要 Python 3.11 及以上、PostgreSQL 和 Elasticsearch 8。只查状态时仅连接 PostgreSQL。
2. 将 [`.env.example`](../.env.example) 复制到自己的配置文件。导入、Worker 和检索要指向同一个数据库、schema、ES 索引和托管目录。推荐给 `LOCAL_STORAGE_BASE_DIR` 指定绝对路径。跨机器部署时要共享这份文件存储。
3. 首次建库时依次执行 [search_result_schema.sql](../src/shed_agent/RAG/sql/search_result_schema.sql) 和 [chunk_schema.sql](../src/shed_agent/RAG/chunk_schema.sql)，也可以调用 `await install_chunk_schema(container.database)`。**从旧版本升级时重新执行第二个脚本**，安装 `shed_rag_task_ready` 触发器。脚本可重复执行。Worker 启动只检查核心表和字段，不自动变更表结构。
4. 确认需要消费的队列、模型绑定和解析配置后启动。下面的完整模式假定知识库使用 `summary_model_id="paper"`，问题和画像复用它。请换成自己的模型 ID、提供商和模型名。

```powershell
uv run --extra rag shed-rag-worker status --env-file .env
uv run --extra rag shed-rag-worker run --env-file .env --chat-model paper=openai/gpt-4o-mini
```

可在已安装项目的环境中用 `python -m shed_agent.rag_worker` 代替 `shed-rag-worker`。`--storage-root` 优先于 `LOCAL_STORAGE_BASE_DIR`。未配置时使用 [`local_storage_root()`](../src/shed_agent/paths.py) 的默认值。

## 配置文件与进程环境

Windows 下可在项目目录执行以下 PowerShell 命令。用户环境只保存可信配置文件的绝对路径，`MINERU_API_TOKEN` 仅写入本地 `.env`。

```powershell
$env:SHED_RAG_ENV_FILE = (Resolve-Path -LiteralPath .env).Path
[Environment]::SetEnvironmentVariable('SHED_RAG_ENV_FILE', $env:SHED_RAG_ENV_FILE, 'User')
uv run --extra rag shed-rag-worker status
```

已打开的其他终端和 IDE 需要重启才能继承用户环境。配置文件内容变更后需重新创建服务或重启 Worker。显式 `--env-file` 或 Python 的 `env_file` 优先于 `SHED_RAG_ENV_FILE`，只加载选中的一份文件，进程中已有的同名配置优先。指定文件不可读时启动报错。两者都未设置时，Worker CLI 仅读取进程环境，直接调用 `KnowledgeService()` 或 `RagSettings.from_env()` 仍会查找项目 `.env`。只读检索宿主保留[工作区信任规则](research_runtime_design.md#51-只读配置与信任隔离)。

`run` 和 `drain` 会将选定配置文件中的以下设置临时补入进程环境，供直接调用 `os.getenv()` 的下游模块读取。已有环境变量保持不变，退出时清理本次补入的值。嵌入 API `build_rag_worker()` 不修改宿主环境。

| 用途 | 支持的环境变量 |
| --- | --- |
| 文件和目录 | `MY_AGENT_HOME`、`MAX_FILE_SIZE_MB` |
| 文献处理 | `WEKNORA_LANGUAGE`、`WEKNORA_DOCREADER_CALL_TIMEOUT`、`WEKNORA_DOCUMENT_PROCESS_TIMEOUT` |
| 模型输出 | `GENERATE_QUESTIONS_MAX_TOKENS`、`KNOWLEDGE_BASE_PROFILE_MAX_TOKENS` |

文档任务的超时和语言可能已在入队时写入载荷。要调整这些值，还需在导入进程中配置相应变量。全空白的 `LOCAL_STORAGE_BASE_DIR` 视为未设置。

| 子命令 | 用途 | 退出行为 |
| --- | --- | --- |
| `run` | 常驻消费，接收数据库通知，周期性处理延迟消息和失效租约 | 接收停机信号后等待在途任务清理 |
| `drain` | 单协程逐轮消费，每轮每个已选队列最多领取一次 | 整轮未领取任务即返回 JSON，`claimed` 是领取次数，包含失败和重试 |
| `status` | 只读输出触发器状态、各队列计数和疑似停滞文献数 | 不启动消费者，不打开 ES 和模型客户端 |

`drain` 适合本地验证。它不会等待将来的到期时间，也不会等待其他 Worker 的在途任务。并发导入时可能持续有任务可领。返回零退出码表示命令执行完成，业务结果仍需核对文献状态和归档计数。

命令参数、配置文件或配置值错误返回 `2`，运行期故障返回 `1`。故障日志记录异常类型、代码位置和可用的 SQLSTATE、HTTP 状态码或系统错误码，避免打印原始异常和凭据。启动阶段按 Ctrl+C 会中断建连或检查，返回 `130`。`drain` 收到停机信号后会等当前消费结束，返回 `130` 并在已领取计数旁标记 `"interrupted": true`。连续两次信号可立即取消，此时可能没有 JSON 输出。

## 首次离线验证

使用独立的开发库和索引。以下例子只使用 Markdown 和关键词索引，不请求云端模型。先在项目根目录保存并运行下面的 Python 脚本。示例中的配置文件路径和存储路径要和后面的命令一致。

```python
import asyncio
from pathlib import Path

from shed_agent.RAG import (
    KnowledgeBase, KnowledgeProcessOverrides, PostgresKnowledgeBaseRepository,
    RagSettings, open_rag_container,
)


async def submit():
    settings = RagSettings.from_env(env_file=Path(".env"))
    async with open_rag_container(settings) as container:
        kb = KnowledgeBase(id="worker-demo", keyword_enabled=True, vector_enabled=False)
        directory = PostgresKnowledgeBaseRepository(container.database)
        if await directory.get_knowledge_base_by_id(kb.id) is None:
            await directory.save_knowledge_base(kb)
        service = container.create_knowledge_service(storage_root=Path(".demo-storage").resolve())
        doc = await service.import_document(
            kb.id, Path("README.md"),
            overrides=KnowledgeProcessOverrides(summary_enabled=False, enable_multimodel=False),
        )
        print(doc.id, doc.parse_status)


asyncio.run(submit())
```

```powershell
uv run --extra rag shed-rag-worker drain --env-file .env --storage-root .demo-storage --queues default,postprocess
uv run --extra rag shed-rag-worker status --env-file .env
```

在空测试库中首次提交成功时，通常会看到 `{"claimed": {"default": 1, "postprocess": 1}}`。重复导入相同内容可能直接返回已有文献。可按提交时打印的 ID 查询 `knowledges.parse_status`，正常完成后为 `completed`。要验证本地 PDF，可改用 `PaperTest/single_arXiv_1706_03762_Attention_Is_All_You_Need.pdf`，并配置 `PDF_PARSER_BACKEND=pymupdf`。

## 队列、模型和并发

[入口和服务装配](../src/shed_agent/rag_worker.py) 为选中的队列共享同一个 `PostgresTaskQueue`、数据库池和写容器。[协程池](../src/shed_agent/RAG/worker/pool.py) 按队列隔离，空闲时等待，繁忙时每个协程一次只领取一条。一个长时间的问题生成批次不会占用文档或后处理的消费协程。

| `--queues` 名称 | 消息 | 消费服务 | 默认协程数 |
| --- | --- | --- | ---: |
| `default` | `document:process` | `KnowledgeService` | 1 |
| `multimodal` | `image:multimodal` | `ImageMultimodalService` | 2 |
| `postprocess` | `knowledge:post_process` | `KnowledgePostProcessService` | 1 |
| `summary` | `summary:generation`、`kb:profile` | 同上 | 1 |
| `question` | `question:generation` | 同上 | 1 |

默认启用全部队列。`--queues` 接受逗号分隔的名称，`run` 支持重复传入 `--concurrency 队列=正整数`。例如在两个终端分别运行以下两条命令，将图片处理独立部署。

```powershell
uv run --extra rag shed-rag-worker run --env-file .env --queues default,postprocess,summary,question --chat-model paper=openai/gpt-4o-mini --concurrency question=2
uv run --extra rag shed-rag-worker run --env-file .env --queues multimodal --concurrency multimodal=3 --caption-limit 2 --ocr-limit 2
```

**队列选择对同一 schema 下的所有知识库生效。** `SHED_RESEARCH_KB_IDS` 只限制检索。上游仍会根据知识库和单篇配置投递下游任务。只运行部分队列时，需另有进程处理其余已启用功能，否则相应文献会持续等待。

| 能力 | 配置和默认限制 |
| --- | --- |
| PDF | 优先使用单篇或知识库的显式解析规则。否则使用 `PDF_PARSER_BACKEND`，默认 `mineru` 配合 `MINERU_MODEL_VERSION=vlm`，需 `MINERU_API_TOKEN`。本地解析用 `pymupdf`。 |
| 向量索引 | 启用向量的知识库需配置 `EMBEDDING_API_KEY`，并正确绑定 `embedding_model_id` 和维度。`--embedding-limit 4` 限制真实批次请求，覆盖文档、图片和增强索引。入库不依赖 Rerank。 |
| SmartOCR | 启用 `multimodal` 时，CLI 和嵌入 API 均在领取前检查内置图注、OCR 适配器所需的 `CAPTION_API_KEY` 和 `OCR_API_KEY`。自定义适配器自行管理凭据。知识库启用 VLM，并让 `vlm_config.model_id` 匹配 `CAPTION_MODEL`。`--caption-limit 2` 与 `--ocr-limit 2` 分开控制请求数。 |
| 摘要、问题、画像 | 启用 `summary` 或 `question` 时至少提供一个 `--chat-model ID=provider/model`。`--chat-limit 3` 由各对话模型共享。 |

`--chat-model` 可以重复传入，ID 必须唯一。支持 `openai`、`deepseek` 和 `anthropic`，分别读取 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY`、`ANTHROPIC_API_KEY` 和对应可选的 `*_BASE_URL`。请通过环境或可信文件提供凭据。问题模型和画像模型未单独指定时回退到摘要模型。若 `question_generation_config.model_id="qa"`，需要额外传入如 `--chat-model qa=deepseek/deepseek-chat`。

启动检查覆盖已选队列的基础依赖，不会遍历每个知识库、预先发送计费请求或检查远端额度。启用摘要的知识库需绑定已注册的 ID。上述限额按单个 Worker 实例计算，多进程部署时应合计并发量。自行注入的模型适配器负责自身的限流。

## 事务、唤醒和故障恢复

1. 导入事务写入文献和首条任务。文档服务完成正文索引后，[`finalize_and_dispatch`](../src/shed_agent/RAG/indexing/document_repository.py) 原子保存文献状态、图片归属、计数和下游消息。没有待处理图片时直接投递后处理。
2. 每张图按批次和图片序号结算。最后一张通过 [`enqueue_after_images`](../src/shed_agent/RAG/indexing/chunk_tasks.py) 在一次数据库操作中删除归零的计数器并入队。PostgreSQL 计数器异常交给消费者重试，避免提前生成摘要。
3. [后处理服务](../src/shed_agent/RAG/post_process/knowledge_post_process.py) 在具备索引通道且启用问题生成时，每批最多选 20 个可提问的正文块。例如 43 块加一条摘要会产生四个子任务。投递和登记 `rag_post_process_slots` 在同一事务内完成。每个槽位按文献、解析代次和槽位名结算一次，最后一个结算后文献进入 `completed`。知识库画像按 30 秒窗口合并，独立于文献完成条件。
4. [触发器](../src/shed_agent/RAG/chunk_schema.sql) 只通知已到期、无租约且未归档的消息。立即归还任务会在提交后唤醒消费者，延迟重试和延迟画像由到期后的轮询领取。事务回滚不会产生通知。通知只含队列名，同一事务的同名通知可以合并。消费者继续从 `rag_tasks` 用 `FOR UPDATE SKIP LOCKED` 领取消息。**已经安装旧触发器的库也要重跑 `chunk_schema.sql`**，才能更新函数逻辑。
5. [监听器](../src/shed_agent/RAG/worker/postgres.py) 占用池中一条会话连接。连接池应为普通查询保留容量，建议直连 PostgreSQL 或使用会话池。连接池上限为 1 时只轮询。监听中断后按 1 至 30 秒退避重连，每次注册成功后补扫所有已启用队列。跨 schema 收到同名通知至多触发一次额外查表。
6. `--poll-seconds 5` 为默认空闲轮询间隔，覆盖延迟任务、重试、通知丢失和租约过期。缺少通知触发器时仍可轮询。短暂的数据库连接或事务冲突会退避重试。未知异常会由协程组上抛并使进程非零退出。

[业务消费者](../src/shed_agent/RAG/indexing/document_tasks.py) 保留各自的超时、确认、重试和归档策略。交付语义为至少一次。PostgreSQL 与 ES 的写入之间没有分布式事务，模型调用也可能因崩溃或重试而重复。更多细节见[分块入库说明](../src/shed_agent/RAG/process_chunks.md)。

进入消费阶段后，第一次 Ctrl+C 或 SIGTERM 停止新一轮领取并唤醒空闲协程。`run` 默认等待 60 秒，可用 `--shutdown-seconds` 调整。超时后取消在途消费者，等待归还租约、回滚和心跳清理，再关闭容器。监听连接的获取、注册、取消监听和归还各有 10 秒超时。取消监听失败时丢弃连接，停机期间清理报错也不会触发重连。硬退出后由下一个 Worker 回收过期租约，默认文档租约最长可达 2 小时加 30 秒。不要在启动时批量清除租约。

## 状态和排障

`status` 返回 `notify_trigger`、`queues` 和 `possibly_stalled_documents`。`notify_trigger` 只表示数据库已启用触发器。没有任务的队列不出现在数组中。`run` 每 300 秒巡检一次，可用 `--check-seconds` 修改。巡检只读，发现归档、过期租约或疑似停滞文献时记录警告。

| 字段 | 解释 |
| --- | --- |
| `ready` / `delayed` | 未领取且已到期 / 尚未到期 |
| `leased` / `expired` | 有效租约 / 已过期、等待回收的租约 |
| `failed` | 已归档的任务，不再自动领取 |
| `retried` | 曾重试且未归档的任务，与其他计数重叠 |
| `oldest_due_seconds` | 到期未处理或租约过期的最长秒数，没有时为空 |
| `possibly_stalled_documents` | 超过两小时未更新、还在等待或处理、且没有匹配活动消息的文献数。检查会考虑延迟任务、租约、旧格式消息和首次入队的代次差异。 |

当 `ready` 持续增长时，先检查对应队列是否有进程消费，再看连接池和模型延迟。文献停留在 `processing` 时核对 `rag_multimodal_pending`。停留在 `finalizing` 时核对 `rag_post_process_slots` 和归档任务。`completed` 允许部分增强失败，摘要需另看 `summary_status`。队列为空无法证明所有增强都成功。以下查询不读取原文和任务载荷。

```sql
SELECT id, parse_status, parse_attempt, summary_status, pending_subtasks_count, updated_at
FROM knowledges
WHERE deleted_at IS NULL AND parse_status IN ('pending', 'processing', 'finalizing')
ORDER BY updated_at LIMIT 20;

SELECT id, queue, task_type, retry_count, available_at
FROM rag_tasks WHERE failure IS NOT NULL ORDER BY id DESC LIMIT 20;
```

## 测试和嵌入

[Worker 测试](../tests/rag/test_rag_worker.py) 使用独立 PostgreSQL schema。指定 `RAG_TEST_POSTGRES_DSN` 后会运行事务回滚、连接重建、取消归还、无触发器轮询和五队列交接。图文模型和索引 HTTP 使用测试替身。PDF 样例存在时会实际运行 PyMuPDF。另提供独立的 Elasticsearch 8 测试服务并设置 `RAG_TEST_ELASTICSEARCH_ADDR`，可运行[真实关键词索引与引文回归](../tests/rag/test_research_runtime.py)。测试会创建并清理临时 schema 和索引，请使用专用测试环境。

```powershell
uv run --extra rag pytest tests/rag/test_rag_worker.py tests/rag/test_rag_worker_failures.py tests/rag/test_research_runtime.py
```

### PostgreSQL 与 Elasticsearch 8 联调

先将 `RAG_TEST_POSTGRES_DSN` 设为测试数据库连接串，再将 `RAG_TEST_ELASTICSEARCH_ADDR` 设为测试集群地址，例如本机的 `http://127.0.0.1:9200`。启用基本认证时，通过进程环境传入 `RAG_TEST_ELASTICSEARCH_USERNAME` 和 `RAG_TEST_ELASTICSEARCH_PASSWORD`。地址中不要包含用户名和密码。用例不会自动取用业务库的凭据或索引名。

以下命令运行五项真实双存储测试，覆盖文档写入、关键词和向量召回、取消清理、图片重投以及论文第 8 页表 2 的引文定位。模型响应由测试替身提供。每项测试使用随机 `rag_test_<UUID>` 索引，写入与检索使用同一组测试凭据。

```powershell
uv run --extra rag pytest -v -k "test_live_" tests/rag/test_research_runtime.py src/shed_agent/RAG/tests/test_process_document.py src/shed_agent/RAG/tests/test_process_chunks.py src/shed_agent/RAG/tests/test_image_multimodal.py src/shed_agent/RAG/tests/test_image_task_handler.py
```

### 嵌入其他宿主

其他宿主可调用 `build_rag_worker`，传入已打开的写容器、`chats`、`storage_root`、`pdf_parser=settings.pdf_parser` 和 `WorkerOptions`，然后使用 `await worker.run(stop)` 或 `await worker.drain_ready()`。`stop` 是宿主创建的 `asyncio.Event`。容器和外部对话客户端由调用方在 Worker 退出后关闭。
