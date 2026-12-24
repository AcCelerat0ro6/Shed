# `search_papers` 检索工具与研究模式接入设计文档

本文档阐述 Shed 文献阅读助手中 **`search_papers` 工具** 与 **多模态 RAG 检索核** 的集成架构，涵盖职责切分边界、5 阶段纯检索流水线接入、双语混合检索、提示词意图路由与查询契约，以及面向 Agent 主循环的三大原生接合点。

---

## 1. 总体架构与职责切分

Shed 按照“**对话与规划归 Harness，纯检索与证据归 RAG**”的职责零重叠原则，将检索流水线在 `FILTER_TOP_K` 处收口，由主 Agent 通过工具调用驱动多轮取证：

- **Shed Agent Harness（`shed_core` + `shed_agent`）**：统一管理多轮树形会话（`Session`）、Append-Only 保 KV-Cache 上下文预算（`ContextManager`）、长期记忆（`MemoryStore`）、ReAct 多轮规划（含一步指代消解、双语改写、意图路由与低召回补搜）、MCP 扩展、Hook 门禁与流式输出。
- **多模态 RAG 检索核（`src/shed_agent/RAG/`）**：保持无状态，通过 `build_retrieval_pipeline()` + `EventManager` + `PipelinePlugins` 执行核心 5 阶段纯检索，返回高质量图文证据、重排诊断信号与 `SourceLocator` 页码/坐标信息。

```mermaid
flowchart TB
    U["用户输入（含 @论文 / #专题 / 划词）"] --> H1["接合点 ③ UserInputHook<br/>PaperScopeHook 注入 &lt;reader_scope&gt;"]
    H1 --> A["Shed 主 Agent（ReAct 决策循环）<br/>一步完成：意图路由 + 指代消解 + 双语查询构造"]
    A -- "search_papers(query, keyword_query_en, ...)" --> T["SearchPapersRuntime<br/>1. query_contract 双语契约校验<br/>2. 原语言查询向量预计算<br/>3. kb_ids / paper_ids / tags / year_range 作用域收敛"]
    T --> P["RAG 5 阶段纯检索核<br/>CHUNK_SEARCH_PARALLEL → CHUNK_RERANK<br/>→ [WEB_FETCH] → CHUNK_MERGE → FILTER_TOP_K"]
    P --> IMG["接合点 ① 多模态 ToolResult<br/>短句柄原文证据 [c1][c2] + 最多 3 张命中图表原图"]
    P --> META["接合点 ② 侧信道 ToolResult.meta['citations']<br/>完整 chunk_id / paper_id / SourceLocator(page, bbox)"]
    IMG --> A
    META --> H2["ToolResultHook → CitationRegistry<br/>回合级登记 + 前端实时推送"]
    A -- "带 [cN] 句柄的流式回答" --> V["StreamingCitationRenderer / validate_and_render()<br/>确定性校验、剥离非法句柄、按序渲染为 [1][2]"]
```

---

## 2. 检索核核心模块接入清单

`search_papers` 工具直接复用 `src/shed_agent/RAG/` 下的检索与编排子包，刻意跳过独立的 `QUERY_UNDERSTAND`、`LOAD_HISTORY`、`INTO_CHAT_MESSAGE` 与 `CHAT_COMPLETION_STREAM` 阶段，避免与主 Agent 重复维护会话或触发多余 LLM 调用：

| 所属子包与模块 | 核心符号 | 在 `search_papers` 中的作用 |
| :--- | :--- | :--- |
| [`RAG/type/chatmanage.py`](../src/shed_agent/RAG/type/chatmanage.py) | `build_retrieval_pipeline`、`ChatManage`、`PipelineRequest`、`PipelineState`、`EventType` | 生成标准 5 阶段检索序列并承载各阶段状态与截断记录 |
| [`RAG/chat_pipeline/`](../src/shed_agent/RAG/chat_pipeline/__init__.py) | `EventManager`、`PipelinePlugins`、`PluginSearch`、`PluginSearchParallel`、`PluginRerank`、`PluginMerge`、`PluginFilterTopK`、`ERR_SEARCH_NOTHING` | 驱动多库并发召回、图文精排、PG 父子/邻块去重叠合并与 Top-K 预算裁剪 |
| [`RAG/chat_pipeline/qa_resolution.py`](../src/shed_agent/RAG/chat_pipeline/qa_resolution.py) | `build_search_targets`、`unique_ids` | 将 `kb_ids` / `paper_ids` 解析为标准 `SearchTarget`（显式指定论文时仅构造文档级目标） |
| [`RAG/retrieval/query_contract.py`](../src/shed_agent/RAG/retrieval/query_contract.py) | `validate_retrieval_query`、`validate_english_keyword_query`、`QueryContractError` | 入口强校验双语查询契约（保真 `Self-RAG`/`70B`/`1e-4` 等专有标识与数字集合），违规时转软错误 `ToolResult(ok=False)` 引导主 Agent 自修正重试 |
| [`RAG/retrieval/image_evidence.py`](../src/shed_agent/RAG/retrieval/image_evidence.py) | `context_images`、`enrich_content_with_image_info_for_chat`、`MAX_CONTEXT_IMAGES` | 提取最多 3 张高相关图表原图并向辅助视图补充图像识别信息 |
| [`RAG/retrieval/knowledge_image_reader.py`](../src/shed_agent/RAG/retrieval/knowledge_image_reader.py) | `KnowledgeImageReader` | 作为默认图像读取器从本地托管存储加载 `local://` 原图字节 |
| [`RAG/retrieval/search.py`](../src/shed_agent/RAG/retrieval/search.py) | `SearchParams`、`SearchResult.citable_sources`、`SourceLocator` | 承载预计算查询向量与每个可引用子块的来源定位坐标 |
| [`RAG/type/rerank.py`](../src/shed_agent/RAG/type/rerank.py) | `RerankDiagnostics`、`RerankOutcome`、`PipelineRerankOptions` | 输出 `THRESHOLD_DEGRADED`、`ALL_BELOW_THRESHOLD`、`FALLBACK_TOP1` 等信号供主 Agent 决定是否补搜 |

---

## 3. 双语混合检索与作用域收敛

### 3.1 中英跨语种混合检索

针对“中文语义提问 + 英文论文语料 ES BM25 词法失配”场景，`SearchPapersRuntime._maybe_precompute_semantic_embedding()` 采用两步协同机制：

1. 当 `query` 与英文关键词直译 `keyword_query_en` 不同且检索服务支持 `get_query_embedding` 时，预先使用**用户原始语言问题 `query`** 计算语义向量 `query_embedding`；
2. 构造 `SearchParams(query_text=keyword_query_en, query_embedding=precomputed_embedding, ...)` 送入检索流水线：
   - **向量召回通道（`VECTOR`）**：复用预计算的跨语种查询向量，不重复编码；
   - **词法召回通道（`KEYWORDS`）**：使用忠实英文转写 `keyword_query_en` 执行 ES BM25 词法匹配；
   - **重排阶段（`CHUNK_RERANK`）**：集中使用英文 `keyword_query_en` 对英文论文候选块与图表精排（召回阶段清空重排参数以避免重复调用）；
   - 若向量预计算异常，捕获告警并回退至检索流水线原生降级路径，保证关键词通道可用。

### 3.2 严格作用域收敛与 Fail-Closed 语义

- **选库优先级**：`显式工具参数 kb_ids > 本轮阅读器 ReaderContext.default_kb_ids > 运行时默认库 default_kb_ids`。
- **严格交集防越库**：同时指定 `kb_ids` 与 `paper_ids` 时，先通过知识仓储校验文献归属并严格取交集，越界 ID 记入诊断 `out_of_scope_paper_ids`；交集为空时直接在工具层短路返回 `ok=True, hit_count=0, filter_status="no_matches"`，不触发向量化或 ES 请求。
- **标签与年份 Fail-Closed**：`tags` 与 `year_range` 在库内完全缺少对应元数据能力时返回 `ok=False` 与 `filter_status="unsupported"`（列出 `unsupported_filters`），不静默降级为无过滤宽搜；存在元数据但无匹配文献时返回 `filter_status="no_matches"`。年份筛选前置至重排、合并与 Top-K 之前执行，避免高分旧年份候选挤掉目标年份文献；当 `use_web=true` 且指定 `year_range` 时，网页结果严格按自身发布时间字段过滤，缺年份网页直接排除。

---

## 4. 提示词意图路由与查询契约设计

由于主 Agent 掌握完整多轮对话历史与多模态附件视野，系统将查询理解逻辑融入 **系统提示词 + 工具说明 + 参数 JSON Schema + 代码契约校验** 四层（见 [`src/shed_agent/prompt.py`](../src/shed_agent/prompt.py)）：

1. **9 类意图路由优先级（`RESEARCH_PREAMBLE`）**：
   - **直接作答（不调用 `search_papers`）**：寒暄闲聊、总结**当前对话本身**、稳定通用基础常识、仅基于对话中已有要点或前轮已描述附件的纯推理展开、仅要求解释或翻译**本轮已附带**图片/文档的请求。
   - **必须先检索（调用 `search_papers`）**：论文具体实验数值与论断、可能有论文专属定义的术语、**整理/提取文献库数据**（与对话总结严格区分）、无本轮附件却追问某张图或某份文档、带附件但要求在文献库中匹配对比、以及意图存在歧义时的默认取证。
   - **外网检索边界**：仅当明确需要库外最新或实时资料时使用外部检索，严禁将本地私有论文正文发送至外部搜索服务。
2. **一步指代消解与双语改写（`SEARCH_PAPERS_TOOL_DESCRIPTION` + `SEARCH_PAPERS_PARAM_DESCRIPTIONS`）**：
   - `query`：保持用户原语言，完成代词与省略消解、证据追问双还原（同时补全论文对象与待核实论断关键词）、保留否定/比较方向/精确数字约束；在广义库整理场景保留类型、标签与核心描述词；携带图像附件匹配文献库时将图中可见术语与文字线索融入查询；
   - `keyword_query_en`：忠实英文直译供 BM25 与精排使用，由 `query_contract.py` 执行确定性保真校验。
3. **并行拆分与有界补搜（`SEARCH_PAPERS_PROMPT_GUIDELINES`）**：
   - 跨篇对比或多维度提问拆分为多条聚焦的并行 `search_papers` 调用（`is_parallel_safe=True`）；
   - 收到 `Retrieval notices` 降级提示时，最多执行 1–2 轮有界换词补搜；证据仍不足时如实说明缺口，禁止编造数值或引用。

---

## 5. 三大原生接合点与核心模块

1. **多模态检索工具与证据序列化（[`src/shed_agent/tools/search_papers.py`](../src/shed_agent/tools/search_papers.py)）**：
   - `SearchPapersArgs`（Pydantic `extra="forbid"`）生成严格参数 Schema；`search_papers` 在 [`permissions.py`](../src/shed_agent/permissions.py) 中归属 `READONLY_TOOLS`，在只读与审查模式下自动免批放行。
   - 复用 `context_images()` 抽取最多 3 张命中图表原图，以多模态块 `{"type": "image", ...}`（附带来源标签 `label`）随文本证据返回；OpenAI Chat Completions 适配器（[`src/shed_llm/providers/openai.py`](../src/shed_llm/providers/openai.py)）在连续并行 `tool` 批次结束后自动追加携带图表的临时 `user` 视图消息，同时在 `Session` 持久化中保留原始多模态 `tool` 消息。
   - 配合 [`src/shed_core/context.py`](../src/shed_core/context.py) 的多模态免费压缩层，模型首次看到图表前严格保护未阅图像块不被提前卸载或被摘要切点截断；成为历史后超预算文本与图片自动落盘外存并替换为紧凑预览，且展示用引文元数据不计入上下文预算。
2. **侧信道引文登记、证据预算与流式校验渲染（[`src/shed_agent/citations.py`](../src/shed_agent/citations.py)、[`src/shed_agent/tools/search_papers.py`](../src/shed_agent/tools/search_papers.py)）**：
   - **原文与辅助材料严格分流**：单块与合并结果中的每个原始子块均执行一致准入核验——仅当 `knowledge_base_id`、`knowledge_id`、`chunk_id` 与正文完整且来源为原始正文（含作者自撰摘要与图注）时允许分配引文句柄；派生问题命中正文时回查原始正文块；新生成的文献摘要保留文献归属与幂等键且不再绑定正文首段 `parent_chunk_id`；生成摘要、OCR、模型图注、网页结果、FAQ、表列等非原文内容按类型归入独立**辅助材料区（Auxiliary context）**并去重，不发放 `[cN]` 句柄；仅有辅助材料而无可引用原文时显式提示主 Agent 换词补搜。
   - **附图无歧义归属**：附带原图须具备一致的知识库归属并核对 `image_info` 或正文图片地址；仅按图片地址回溯时，在截断前的全候选集中须恰好唯一匹配单个合格正文块，多块引用同图或原图加载失败时绝不伪造附图引用。
   - **先排版预算、后登记引文**：沿用 `shed_core` 的 `50 KiB`（UTF-8 字节）与 `2000` 行工具输出上限，单条范围提示限长 256 字符（完整越界 ID 保留在 `meta.diagnostics.out_of_scope_paper_ids`）；预先为图片映射行、告警与截断说明保留空间，正文按完整子块原子装入、剩余预算装入辅助区；`CitationRegistry.reserve_handle()` 仅推进单调计数器而不登记，只有最终成功保留在序列化输出中的原文与附图才写入 `ToolResult.meta["citations"]` 并经 `ToolResultHook` 正式登记。
   - **会话级防撞号与严格 `verified` 契约**：`CitationEntry.verified` 默认 `False`，反序列化仅接受显式布尔真 `is True`；`CitationRegistry` 维护单调递增计数器、`_previous_turn_max` 与过期集 `_expired_handles`，拒绝绑定过期或未验证句柄，并在恢复会话时通过 `sync_from_messages()` 避让历史句柄。
   - **逐字节一致的流式与终态渲染**：`StreamingCitationRenderer` 以局部空白结算状态机实时将本轮活跃且 `verified is True` 的 `[cN]` 渲染为按首次出现顺序排列的 `[1]`、`[2]`，剥离非法句柄，保证流式输出与终态 `validate_and_render()` 逐字节一致，并同步回写 `Session` 持久化 `metadata["citations"]`。
3. **阅读器作用域与排队快照隔离（[`src/shed_agent/paper_reference.py`](../src/shed_agent/paper_reference.py)）**：
   - `PaperScopeHook`（`UserInputHook`）解析用户输入中的 `@论文名`、`#专题`（跳过邮箱与源码文件路径）并结合 `ReaderContext`（聚焦论文、当前页码、划词文本与阅读器默认库）注入紧凑的 `<reader_scope>` 上下文块。
   - 结合 `ShedAgent` 的轮次快照锁定（`_pinned_reader_context`）与 `MessageQueue` 的作用域分批出队，确保排队追问或 `steer` 消息不会篡改在途检索的阅读器范围。

---

## 6. 标准装配示例

```python
from shed_core.hooks import ToolCallHook, ToolResultHook, UserInputHook
from shed_agent import (
    CitationRegistry,
    PaperScopeHook,
    PermissionGate,
    ReaderContext,
    SearchPapersConfig,
    build_research_prompt,
    make_search_papers_tool,
)

# 1. 创建回合级引文注册表与阅读器作用域钩子
citation_registry = CitationRegistry(on_citations=push_citations_to_ui)
scope_hook = PaperScopeHook(
    paper_aliases={"Self-RAG": "paper-self-rag"},
    tag_aliases={"ICLR-2024": "tag-iclr24"},
    reader_context=lambda: current_reader_context(),
)

# 2. 构建复用 RAG 5 阶段检索核的 search_papers 工具
search_tool = make_search_papers_tool(
    search_service=hybrid_search_service,
    chunk_repo=pg_chunk_repo,
    knowledge_repo=pg_knowledge_repo,
    kb_repo=kb_repo,
    rerank_models=rerank_model_service,
    citation_registry=citation_registry,
    config=SearchPapersConfig(
        default_kb_ids=("default_papers",),
        rerank_model_id="qwen3-vl-rerank",
        rerank_top_k=6,
    ),
)

# 3. 生成学术研究系统提示词并注册三大 Hook
system_prompt = build_research_prompt(tools=[search_tool], language="zh-CN")
agent.hooks.register(ToolCallHook, PermissionGate(mode="review"))
agent.hooks.register(UserInputHook, citation_registry.as_turn_reset_hook())
agent.hooks.register(UserInputHook, scope_hook)
agent.hooks.register(ToolResultHook, citation_registry.as_tool_result_hook())

# 4. 对回答执行确定性引文校验与展示重编号（流式场景使用 StreamingCitationRenderer）
rendered = citation_registry.validate_and_render(final_answer)
```
