# 研究模式内置检索运行时工厂与会话生命周期设计文档

本文档阐述 Shed 学术研究模式（`shed --profile research` / `ShedAgent.create_research_agent` / stdio RPC）的内置检索运行时工厂与跨会话资源托管架构，覆盖 [`src/shed_agent/research_runtime.py`](../src/shed_agent/research_runtime.py)、[`src/shed_agent/agent.py`](../src/shed_agent/agent.py)、[`src/shed_agent/rpc_server.py`](../src/shed_agent/rpc_server.py) 与 [`src/shed_agent/rpc/session_handlers.py`](../src/shed_agent/rpc/session_handlers.py)。

---

## 1. 分层资源模型与职责边界

设计核心原则：**同一个工作区共享只读数据库连接与 HTTP 连接池，每个 Agent 会话独立绑定工具与引文表，每次检索调用独立冻结范围快照；同时 `RAG` 子包始终零依赖 `ShedAgent`、`tools` 与 `RpcServer`**。

```mermaid
flowchart TB
    subgraph Host["宿主层（RpcServer / 独立 Python 宿主）"]
        RB["ResearchBackend<br/>每工作区持有一个只读连接栈<br/>trust.json 校验 + 30s 首开超时 + 在途引用计数 use()"]
        CTR["open_rag_container(read_only=True)<br/>PG Pool + ES 8 只读映射 + BailianModels"]
        RB --> CTR
    end

    subgraph Agent["会话级 Agent（new / resume / fork / clone 各自重建）"]
        LAZY["LazySearchPapersRuntime<br/>先验双语契约 + 冻结范围快照<br/>外置工厂优先 -> 内置 ResearchBackend"]
        RT["build_search_papers_runtime()<br/>单份 PostgresSearchResultRepository 共享三处回查"]
        REG["CitationRegistry<br/>会话内单调递增句柄 + 回合级活跃/过期隔离"]
        HOOK["PaperScopeHook<br/>@论文 / #专题 / ReaderContext"]
        LAZY -->|"首次有效检索按需装配"| RT
        RT -->|"ToolResult.meta['citations']"| REG
    end

    CTR -. "借用容器（不转移关闭权）" .-> RT
```

内置工厂只接通本地只读检索：建表、建索引、导入文献、启动队列消费者与外部联网搜索均保留各自独立入口，工厂不发起任何额外的 LLM 调用。

---

## 2. 最小装配接口（`build_search_papers_runtime`）

[`build_search_papers_runtime()`](../src/shed_agent/research_runtime.py) 接收已打开的 `RagContainer`，构造单份 `PostgresSearchResultRepository` 供检索服务与工具三处回查共享；容器的关闭权保留给调用宿主：

```python
from shed_agent.RAG import RagSettings, open_rag_container
from shed_agent.citations import CitationRegistry
from shed_agent.research_runtime import build_search_papers_runtime
from shed_agent.tools.search_papers import SearchPapersConfig


async def lookup(settings: RagSettings, kb_id: str):
    async with open_rag_container(settings, read_only=True) as container:
        runtime = build_search_papers_runtime(
            container,
            config=SearchPapersConfig(default_kb_ids=(kb_id,)),
            citation_registry=CitationRegistry(),
        )
        return await runtime.execute(query="Transformer base big BLEU English to German")
```

### 装配依赖说明

| 装配项 | 职责与边界 |
| :--- | :--- |
| `results=records` | 按 ES 命中的 ID 从 PostgreSQL 回查文献、正文、修订号与 `source_locators`。 |
| `knowledge_repo=records` | 解析仅传 `paper_ids` 的请求，执行文献归属核验、库范围交集、标签与年份筛选。 |
| `chunk_repo=records` | 在合并阶段回查父块、邻块与图表子块，恢复每条可引用原文。 |
| `repo` 与 `kb_repo` 缺省 | 由容器默认提供 `PostgresKnowledgeBaseRepository`，重排插件自动继承知识库通道与阈值配置。 |
| `rerank_models` 与 `image_reader` 缺省 | 复用容器托管的重排适配器及 `local://` 图片读取器；召回阶段清空重排参数，由 `CHUNK_RERANK` 集中执行（显式 `rerank_threshold=0.0` 与 `enable_rerank=False` 完整保留）。 |
| `default_kb_id` 留空 | 由工具层按每次调用动态生成 `SearchTarget`，避免共享服务固化错误默认库。 |

---

## 3. 默认入口选择优先级与作用域快照

`RpcServer._resolve_research_runtime()` 与 `ShedAgent` 在初始化时同步注册 `search_papers` 工具。**启动、恢复会话、纯概念问答以及未通过双语契约校验的调用均不触发数据库连接**。

### 3.1 后端解析顺序

1. RPC 优先采用显式注入的 `search_papers_runtime`，其次调用同步 `research_runtime_factory(workspace, settings, params)`；返回 `None` 时回落默认路径。
2. `create_default_research_runtime()` 创建 `LazySearchPapersRuntime`：传入宿主 `backend` 时借用其工作区后端，否则由 `Lazy` 自行创建并托管 `ResearchBackend`。
3. `LazySearchPapersRuntime._resolve_delegate()` 在首次有效调用时优先尝试显式 `loader`，其次解析进程环境变量 `SHED_RESEARCH_RUNTIME_FACTORY`（支持同步或异步、0–3 个位置参数的工厂函数）。若显式外部工厂报错、返回空值或无效对象，直接返回 `configuration_error`，不静默回落内置库。
4. 未指定外部工厂时，经 `ResearchBackend.runtime_for()` 获取当前会话专属的 `SearchPapersRuntime`，绑定当前 `CitationRegistry` 并仅缓存成功装配的结果。

### 3.2 选库优先级与空范围拦截

```text
工具显式 kb_ids > 本轮 ReaderContext.default_kb_ids > SearchPapersConfig.default_kb_ids
默认库来源：RPC 初始化参数 > settings.json researchKbIds > 进程环境变量 SHED_RESEARCH_KB_IDS
```

- `LazySearchPapersRuntime` 在首个 `await` 之前即解析并冻结本轮阅读器默认库快照，防止异步切换会话或排队追问污染本次检索范围。
- 仅传入 `paper_ids` 时允许连接 PostgreSQL 反查文献所属知识库；当进入内置路径且 `kb_ids` 与 `paper_ids` 均为空时，在打开容器前直接返回 `error_code="missing_scope"`，零网络连接。
- 显式范围求交得到空集时短路返回 `no_matches`，严格遵守“底层空 `knowledge_ids` 表示不限文献”的契约，杜绝误发全库召回。

---

## 4. 容器生命周期、并发切换与资源回收

### 4.1 工作区级后端与会话级对象归属

| 对象 | 创建与回收策略 |
| :--- | :--- |
| RPC `ResearchBackend` | 每次成功 `initialize` 绑定一个工作区实例；同工作区内的 `new`、`resume`、`fork`、`clone` 共用底层容器；重新 `initialize`、`shutdown`、stdio EOF 或异常退出时幂等释放。 |
| 独立 Python 宿主默认后端 | 由 `ShedAgent` 持有的默认 `LazySearchPapersRuntime` 托管，通过 `async with ShedAgent.create_research_agent(...)` 或 `await agent.aclose()` 回收。 |
| 外部注入的容器或工厂产物 | 归原调用宿主关闭；`ShedAgent.aclose()` 仅关闭自身创建或明确移交所有权的运行时。 |
| `SearchPapersRuntime` 与 `CitationRegistry` | 每次重建 Agent 时独立新建，恢复会话时通过 `sync_from_messages()` 同步历史已用句柄。 |

### 4.2 并发首开、在途保护与串行会话切换

1. **安全首开与失败重试**：`ResearchBackend` 在临时 `AsyncExitStack` 中打开 `open_rag_container(settings, read_only=True)`（默认首开超时 30 秒）。仅在装配成功且后端未关闭时移交所有权；超时、异常或取消均立即关闭已开连接并允许后续调用重试。初始化锁仅保护首开，正常检索不持锁。
2. **在途引用计数（`backend.use()`）**：每次内置检索在 `with backend.use():` 中登记活跃计数；`aclose()` 先拒绝新调用、等待 `_idle` 事件归零后再于锁外关闭 `AsyncExitStack`，重复调用共享同一清理任务并以 `asyncio.shield` 防止单个取消中断清理。
3. **RPC 串行切换与代次隔离**：`initialize`、`session_new`、`session_resume`、`session_fork` 与 `session_clone` 全部经 `RpcServer._switch_session()` 在 `_switch_lock` 下串行执行，并统一经 `_build_agent()` 装配研究模式工具与 Hook：
   - 切换前递增 `_generation` 并中止在途 prompt，等待锁的旧请求检测到代次变化后立即取消退出；
   - 目标会话构造失败时完整回滚并保留旧会话；
   - 单独 `abort` 仅取消当前回合而不销毁工作区后端；`shutdown` 与 stdio 主循环退出均调用同一个幂等 `RpcServer.aclose()`。

---

## 5. 工作区信任边界与结构化错误契约

### 5.1 只读配置与信任隔离

- `ResearchBackend._open_default()` 优先读取进程环境变量；默认全局 `projectTrust="ask"`，按 `trust.json` 最近目录优先规则判断工作区信任状态——仅受信工作区才额外加载工作区根目录 `.env`，且显式禁用向上扫描父目录 `.env`。
- 内置容器固定传入 `read_only=True`：执行 ES 8 版本握手与映射读取，跳过自动建索引、跳过 PG 建表及入库视觉客户端初始化。

### 5.2 脱敏错误分类（`ResearchError`）

所有初始化与后端执行故障统一由 `ResearchError.from_exception()` 归一化为脱敏结构化诊断，写入 `ToolResult.meta["diagnostics"]`（包含稳定 `error_code` 与 `retryable` 标记，且 `citations={}`），绝不向模型暴露连接串、SQL、密钥或驱动响应原文：

| `error_code` | 触发场景 | `retryable` | 预期行为 |
| :--- | :--- | :---: | :--- |
| `missing_scope` | 内置路径未提供 `kb_ids` 与 `paper_ids` | `False` | 不连库，提示选择知识库或指定论文 ID |
| `index_not_ready` | ES 索引缺失或映射未就绪 | `False` | 提示先完成索引初始化与文献入库 |
| `configuration_error` | 依赖缺失、配置非法、外部工厂无效 | `False` | 返回缺失项说明，不静默回落 |
| `backend_unavailable` | PostgreSQL / ES 连接超时或瞬态中断 | `True` | 提示后端暂不可用，允许后续重试，绝不伪装为零命中 |
| `runtime_closed` | 后端或运行时已关闭后收到新调用 | `False` | 明确拒绝执行 |

此外，工具层调用 `build_search_targets(..., strict=True)`，明确区分“指定文献不存在”与“底层仓储读取失败”。

---

## 6. 验证与回归覆盖

```powershell
uv run --extra rag pytest tests/rag/test_research_runtime.py tests/coding/test_search_papers.py
```

[`tests/rag/test_research_runtime.py`](../tests/rag/test_research_runtime.py) 覆盖三层验证：
- **模拟真实管线**：使用模拟 PG 连接与 ES/百炼 HTTP 响应跑通双语检索（1 次 Embedding、2 路 ES 召回、1 次 Rerank、PG 原文与坐标回查）；
- **生命周期与边界**：零范围零连接、外部工厂优先、并发首开、超时/取消重试、`trust.json` 信任隔离、RPC 会话切换/fork/clone/shutdown/EOF 幂等回收；
- **真实双存储验收**（需专用测试环境 `RAG_TEST_POSTGRES_DSN` 与 `RAG_TEST_ELASTICSEARCH_ADDR`）：隔离临时 PG schema 与 ES 索引，基于本地 PDF 导入、BM25 检索与脚本化主模型验证跨会话命中与有效引文渲染。
