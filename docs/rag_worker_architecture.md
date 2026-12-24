# 文献入库后台 Worker 架构与五队列异步调度设计文档

本文档阐述 Shed 独立文献入库后台守护进程（`shed-rag-worker`）及其内核调度包（`src/shed_agent/RAG/worker/`、`src/shed_agent/rag_worker.py`）的架构设计，涵盖进程解耦边界、五队列隔离协程池、PostgreSQL `LISTEN/NOTIFY` 与轮询双轨唤醒、四路模型并发限流及优雅停机故障恢复机制。运维命令与部署排障参见 [`docs/research_worker.md`](research_worker.md)。

---

## 1. 进程边界与解耦原则

学术文献入库（MinerU 云端解析、百炼向量化、SmartOCR 多模态图注/OCR、LLM 摘要与批量派生问题生成）属于分钟级乃至小时级的重 I/O 长任务，必须与交互式终端会话（`shed --profile research`）彻底解耦：

1. **进程级读写分离**：
   - 交互检索侧通过 `open_rag_container(read_only=True)` 仅读已就绪的 PostgreSQL 与 Elasticsearch 8 索引；切换、恢复或关闭聊天会话绝不影响后台入库进度；
   - 独立入口 `shed-rag-worker`（在 `pyproject.toml` 注册为 `[project.scripts]`，也可通过 `python -m shed_agent.rag_worker` 启动）以写容器运行，直接避开 TUI 启动器，支持单进程多协程与多进程按队列拆分部署。
2. **调度层与业务层职责零重叠**：
   - `RAG/worker/pool.py` 的 `RagWorker` 仅接受抽象 `Consumer = Callable[[], Awaitable[bool]]` 消费函数，不直接操作 `claim_task()`、`handle()` 或 `settle_task()`；
   - 业务超时、租约续期、重试退避、失败归档与解析代次隔离继续归属各业务服务（`KnowledgeService`、`ImageMultimodalService`、`KnowledgePostProcessService`）。
3. **支持嵌入式宿主复用**：
   - `build_rag_worker(container, *, chats, storage_root, options, pdf_parser)` 借用外部打开的写容器与对话模型客户端，且绝不篡改宿主 `os.environ`，便于集成测试或未来 Web 后台直接嵌入。

```mermaid
flowchart TB
    CLI["shed-rag-worker CLI (rag_worker.py)<br/>run / drain / status + 信号处理 + 脱敏错误日志"] --> ASM["build_rag_worker()<br/>前置依赖校验 + _limited_container 四路 Semaphore 限流"]

    ASM --> POOL["RagWorker 固定协程池 (worker/pool.py)<br/>asyncio.TaskGroup 托管"]
    ASM --> PGW["PostgreSQL 监听与巡检 (worker/postgres.py)<br/>LISTEN shed_rag_tasks + check_schema + monitor"]

    PGW -. "wake(queue) 精准唤醒" .-> POOL

    POOL --> Q1["default (默认 1 协程)<br/>KnowledgeService.consume_one"]
    POOL --> Q2["multimodal (默认 2 协程)<br/>ImageMultimodalService.consume_one"]
    POOL --> Q3["postprocess (默认 1 协程)<br/>KnowledgePostProcessService (postprocess)"]
    POOL --> Q4["summary (默认 1 协程)<br/>KnowledgePostProcessService (summary)"]
    POOL --> Q5["question (默认 1 协程)<br/>KnowledgePostProcessService (question)"]

    Q1 & Q2 & Q3 & Q4 & Q5 --> DB[("PostgreSQL rag_tasks<br/>FOR UPDATE SKIP LOCKED<br/>+ AFTER INSERT/UPDATE 触发器")]
```

---

## 2. 五队列隔离协程池与模型并发预算

### 2.1 按队列隔离防止长尾任务饿死

[`WorkerOptions`](../src/shed_agent/RAG/worker/pool.py) 将五条业务队列（`DEFAULT_CONCURRENCY`：`default=1`、`multimodal=2`、`postprocess=1`、`summary=1`、`question=1`）分配至互不干扰的协程槽位：
- 每个协程完成一次 `consume_one()` 后才领取下一条，杜绝预取空占租约；
- 慢速的 20 块派生问题批次或长尾 PDF 解析不会阻塞 `postprocess` 分发与 `summary` 摘要生成；
- 支持 `--queues` 按需子集部署（如独立 GPU/高并发网络节点专跑 `multimodal` 队列）及 `--concurrency QUEUE=N` 覆盖单队列并发数。

### 2.2 四路模型信号量限流（`_limited_container`）

队列并发数与外部模型 API 并发数解耦控制：[`_limited_container()`](../src/shed_agent/rag_worker.py) 通过 `dataclasses.replace()` 为共享容器中的四路外部模型适配器分别注入独立 `asyncio.Semaphore`，所有服务仍共用同一底层 HTTP 连接池与 PostgreSQL 连接池：

| 参数 | 默认上限 | 保护目标 |
| :--- | :---: | :--- |
| `--embedding-limit` | `4` | `BailianEmbedder` 真实批次编码并发（覆盖正文、图片与增强索引） |
| `--caption-limit` | `2` | `BailianCaptioner` 图注与视觉属性观察并发 |
| `--ocr-limit` | `2` | `SiliconFlowOCRer` PaddleOCR-VL 转录并发 |
| `--chat-limit` | `3` | `ShedPostProcessModels` 对话模型（摘要、派生问题、知识库画像共享） |

对于摘要与派生问题所需的对话模型，CLI 通过 `--chat-model ID=provider/model` 绑定至 `shed_llm.LLM`（支持 `openai`、`deepseek`、`anthropic`），并在 [`src/shed_llm/client.py`](../src/shed_llm/client.py) 补齐 `LLM.aclose()`，由 `AsyncExitStack` 在 Worker 退出时统一释放异步与同步 SDK 连接池。

---

## 3. `LISTEN/NOTIFY` 低延迟唤醒与轮询双轨机制

[`src/shed_agent/RAG/worker/postgres.py`](../src/shed_agent/RAG/worker/postgres.py) 与 `chunk_schema.sql` 的 `shed_rag_task_ready` 触发器配合实现亚秒级任务响应，同时严守**“任务表是唯一投递事实来源”**原则：

1. **精准触发与零丢唤醒**：
   - PostgreSQL 触发器仅在 `NEW.failure IS NULL AND NEW.lease_id IS NULL AND NEW.available_at <= CURRENT_TIMESTAMP` 提交成功时发送 `pg_notify('shed_rag_tasks', NEW.queue)`；事务回滚不触发通知，未来延迟重试任务也不提前唤醒；
   - 消费者在调用 `consume()` **之前**清零 `wake` 事件（`wake.clear()`），保证查询数据库期间新提交的并发通知保留给下一轮等待，不发生竞态丢唤醒。
2. **连接池自保护与断连自动退避**：
   - `listen()` 独占一条会话连接监听频道；若连接池最大连接数 `< 2`，自动降级为纯轮询防止占满普通查询连接；
   - 监听连接获取、注册、注销与归还均设 10 秒超时；若在 `add_listener` 注册期间被取消，直接 `conn.terminate()` 避免带脏状态连接回池；
   - 断连或代理不支持 `LISTEN` 时按 `1s -> 2s -> ... -> 30s` 指数退避重连，每次注册成功后执行 `wake(None)` 广播补扫断连期间积压的全部队列；
   - 兜底空闲轮询（默认 `--poll-seconds 5`）持续覆盖延迟重试、通知丢失与过期租约回收。

---

## 4. 启动校验、只读巡检、异常分类与优雅停机

1. **前置启动自检与零凭据日志**：
   - 启动消费前执行 `check_schema()` 校验五张核心表与关键列存在性，并检测 `shed_rag_task_ready` 触发器状态（缺失时告警降级轮询）；
   - 校验已选队列必需的模型依赖（如启用 `multimodal` 校验 `CAPTION_API_KEY` 与 `OCR_API_KEY`，启用 `summary`/`question` 校验 `--chat-model`），配置错误直接以退出码 `2` 返回；
   - `_log_failure()` 仅记录异常类名、源码位置与合法 `SQLSTATE` / HTTP 状态码 / `errno`，绝不打印原始 SQL、正文或密钥。
2. **只读观测与停滞检测（`status` / `monitor`）**：
   - `read_status()` 只读汇总每个队列的 `ready`、`delayed`、`leased`、`expired`、`failed`、`retried`、`oldest_due_seconds`，并统计超过 2 小时未更新且无匹配活跃任务的 `possibly_stalled_documents`；
   - `run` 模式周期性（默认 300 秒）运行 `monitor()`，出现失败、过期租约或疑似停滞文献时升级为 `WARNING` 日志，绝不自动重置状态或重放计费任务。
3. **跨平台瞬态故障退避（`is_transient`）**：
   - 精准识别网络错误（含 POSIX `errno` 与 Windows Winsock 错误码 `10050–10065`）、PostgreSQL 瞬态 `SQLSTATE`（`08*`、`40001`、`40P01`、`53200`/`53300`、`57014`/`57P01–03`）及 `asyncpg` 断连错误并按 `1s..30s` 退避；编程错误与连接池关闭直接上抛触发非零退出。
4. **两段式优雅停机与确定性排空（`drain`）**：
   - 消费期间首次 `SIGINT`/`SIGTERM` 触发 `stop.set()` 并唤醒全部空闲协程，在 `--shutdown-seconds`（默认 60 秒）宽限期内等待在途任务结算；超时后取消剩余消费者触发各业务层限时归还租约；第二次信号立即取消主任务（退出码 `130`）；
   - `drain` 子命令调用 `RagWorker.drain_ready()` 逐轮遍历各队列直至整轮零领取，输出 JSON 领取统计，专为离线验收与集成测试设计。

---

## 5. 验证与回归覆盖

| 测试文件 | 核心验证内容 |
| :--- | :--- |
| `tests/rag/test_rag_worker.py` | `drain_ready` 轮询收敛、查询期间并发唤醒零丢失、队列隔离与四路模型信号量限流、CLI 参数解析与配置隔离、真实 PostgreSQL 事务通知与五队列端到端交接 |
| `tests/rag/test_rag_worker_failures.py` | `LISTEN` 取消/清理失败不进重连死循环、单连接池降级轮询、跨平台瞬态异常与编程错误分类、停机宽限期超时取消归还、CLI 退出码（`0`/`1`/`2`/`130`）与日志脱敏 |
