# `search_papers` 工具与 Shed × WeKnora 检索核融合实现笔记

> 本文记录本次“**Shed 大脑 + WeKnora 纯检索核**”架构落地的核心设计、代码复用方式、提示词与意图路由设计，以及三大原生接合点的实现细节。

---

## 一、总体架构与职责切分

按照“职责零重叠”原则，将 WeKnora 原先的完整问答流水线在 `FILTER_TOP_K` 处拦腰切分：

- **Shed Harness（`shed_core` + `shed_agent`）**：接管多轮会话树（`Session`）、Append-Only KV-Cache 上下文管理（`ContextManager`）、长期记忆（`MemoryStore`）、ReAct 多轮规划（含一步指代消解/改写/意图路由与低召回补搜）、MCP 扩展、Hook 门禁与流式输出。
- **WeKnora 纯检索核（`src/shed_agent/RAG`）**：保持无状态、零改动，通过既有 `build_retrieval_pipeline()` + `EventManager` + `PipelinePlugins` 专注跑好核心 5 阶段纯检索并输出高质量图文证据与 `SourceLocator` 坐标。

```mermaid
flowchart TB
    U["用户输入（含 @论文 / #专题 / 划词）"] --> H1["接合点 ③ UserInputHook<br/>PaperScopeHook 注入 &lt;reader_scope&gt;"]
    H1 --> A["Shed 主 Agent（ReAct 大脑）<br/>一步完成：9 类意图路由 + 指代消解 + 双语改写"]
    A -- "search_papers(query, keyword_query_en, ...)" --> T["SearchPapersRuntime<br/>1. query_contract 契约校验<br/>2. 零改动双语预算向量<br/>3. tags / year_range 作用域收敛"]
    T --> P["WeKnora 纯 5 阶段检索核（零改动复用）<br/>CHUNK_SEARCH_PARALLEL → CHUNK_RERANK<br/>→ [WEB_FETCH] → CHUNK_MERGE → FILTER_TOP_K"]
    P --> IMG["接合点 ① 多模态 ToolResult<br/>文本短句柄 [c1][c2] + context_images() 最多 3 张原图"]
    P --> META["接合点 ② 侧信道 ToolResult.meta['citations']<br/>完整 chunk_id / paper_id / SourceLocator(page, bbox)"]
    IMG --> A
    META --> H2["ToolResultHook → CitationRegistry<br/>回合级登记 + 前端实时推送"]
    A -- "带 [cN] 的回答" --> V["CitationRegistry.validate_and_render()<br/>确定性校验、剥离编造句柄、重排为 [1][2]"]
```

---

## 二、既有 RAG 代码的 100% 零改动复用清单

本次实现**未修改 `src/shed_agent/RAG/` 目录下的任何文件**（`git status src/shed_agent/RAG` 为空），完整复用了已实现模块：

| 复用模块 | 复用符号 | 在 `search_papers` 中的作用 |
| :--- | :--- | :--- |
| `RAG/type/chatmanage.py` | `build_retrieval_pipeline`, `ChatManage`, `PipelineRequest`, `PipelineState`, `EventType` | 生成标准检索阶段序列并承载各阶段状态与截断记录 |
| `RAG/chat_pipeline/` | `EventManager`, `PipelinePlugins`, `PluginSearch`, `PluginSearchParallel`, `PluginRerank`, `PluginMerge`, `PluginFilterTopK`, `ERR_SEARCH_NOTHING` | 直接驱动召回、精排、PG 父子/邻近合并与 Top-K 裁剪；刻意不注册 `PluginQueryUnderstand` / `LoadHistory` / `IntoChatMessage` / `ChatCompletionStream` |
| `RAG/qa_resolution.py` | `build_search_targets`, `unique_ids` | 将 `kb_ids` / `paper_ids` 解析为标准 `SearchTarget`（显式传 `paper_ids` 时仅以文档目标构造，避免被整库目标覆盖） |
| `RAG/query_contract.py` | `validate_retrieval_query`, `validate_english_keyword_query`, `QueryContractError` | 入口硬校验双语查询契约（保真 `Self-RAG`/`70B`/`1e-4`/`Reflexion` 与数字集合），违规时转软错误 `ToolResult(ok=False)` 引导主 Agent 自修正重试 |
| `RAG/image_evidence.py` | `context_images`, `enrich_content_with_image_info_for_chat`, `MAX_CONTEXT_IMAGES` | 提取最多 3 张高相关图表原图并向正文注入 OCR/Caption 注释 |
| `RAG/knowledge_image_reader.py` | `KnowledgeImageReader` | 作为默认 `ImageLoader` 回退读取分块图片字节 |
| `RAG/search.py` | `SearchParams`, `SearchResult.citable_sources`, `SourceLocator` | 复用 `query_embedding` 预计算入口与已核实子块引用来源 |
| `RAG/type/rerank.py` | `RerankDiagnostics`, `RerankOutcome`, `PipelineRerankOptions` | 提取 `THRESHOLD_DEGRADED` / `ALL_BELOW_THRESHOLD` / `FALLBACK_TOP1` 等信号反馈主 Agent 做 Reflect 补搜 |

---

## 三、零改动双语混合检索的实现机制

为在不改动 `HybridSearch` 与 `SearchParams` 的前提下同时解决“中文语义提问 + 英文论文库 ES BM25 词法失灵”问题，`SearchPapersRuntime._maybe_precompute_semantic_embedding()` 采用如下两步法：

1. 当 `query` 含中文（即 `keyword_query_en != query`）且后端实现了 `TargetSearchService.get_query_embedding` 时，在工具层预先用**用户原始中文语义 `query`** 计算 `query_embedding`；
2. 构造 `SearchParams(query_text=keyword_query_en, query_embedding=precomputed_embedding, ...)` 送入既有 `PluginSearch`：
   - **向量召回通道（`VECTOR`）**：既有 `PluginSearch` 与 `HybridSearchRecall` 检测到 `query_embedding` 非空后自动跳过重算，直接使用中文语义向量；
   - **词法召回通道（`KEYWORDS`）**：既有 `ElasticsearchRetrieveRepository` 使用 `query_text`（忠实英文直译 `keyword_query_en`）跑 ES BM25，精准命中英文论文正文；
   - **Rerank 精排**：使用英文 `keyword_query_en` 对英文论文候选块精排（英对英无跨语言打分衰减）；
   - 若 `get_query_embedding` 异常，捕获并记录告警后交回 `PluginSearch` 原生降级路径（保持关键词兜底可用性）。

---

## 四、无实体 `QUERY_UNDERSTAND` 时的提示词与工具契约设计

由于主 Agent 已掌控完整多轮对话与多模态附件视野，本方案移除了独立的 `QUERY_UNDERSTAND` LLM 调用，并将仓库内 WeKnora 的 `prompt_templates/rewrite.yaml` 与 `intent_prompts.yaml` 的核心逻辑系统性地融入了 **系统提示词 + 工具说明 + 参数 JSON Schema + 代码契约校验** 四层：

1. **9 类意图路由优先级（[prompt.py](file:///G:/GoCode/Shed/src/shed_agent/prompt.py) `RESEARCH_PREAMBLE`）**：
   - **直答（不调用 `search_papers`）**：纯寒暄/闲聊（`greeting`/`chitchat`）、总结**对话本身**（`summarize`）、稳定基础常识、仅基于对话历史中已有要点或前轮已描述附件的纯推理展开（`follow_up`）、仅要求理解/翻译**本轮已附带**图片或文档的请求（`image_only`/`doc_only`）。
   - **先检索（调用 `search_papers`）**：任何论文具体论断、可能有论文专属定义的术语、**整理/提取文献库数据**（严禁误判为对话总结）、无本轮附件却询问某张图/某份文档（严禁误判为 `image_only`/`doc_only`）、带附件但要求在库中匹配/对比相关论文、以及意图有歧义或不确定时（`clarification` / 默认检索优先）。
   - **外网边界（`web_search`）**：仅当明确需要库外最新或实时资料时调用外部工具，且严禁将用户私有本地论文正文发往外部搜索。
2. **一步指代消解与查询改写（`SEARCH_PAPERS_TOOL_DESCRIPTION` + `SEARCH_PAPERS_PARAM_DESCRIPTIONS`）**：
   - `query`：保留用户原语言、消解代词与省略、证据追问（如“哪段支持刚才第 2 点”）双消解（同时还原论文名与上文具体论点关键词）、保留否定/比较/数字约束、剥离“在库里查找”等元指令；
   - 吸收 WeKnora `rewrite.yaml` 的**广义库整理例外**（无窄关键词时保留内容类型/标签/关键描述词，不误剥离）与 **Task 3 多模态线索融合**（带图匹配论文库时，将图中可见术语与 OCR 文本直接融入 `query` 和 `keyword_query_en`）；
   - `keyword_query_en`：忠实英文直译供 BM25 使用，由 `query_contract.py` 做代码级确定性校验。
3. **高阶检索策略与 Reflect 预算（`SEARCH_PAPERS_PROMPT_GUIDELINES`）**：
   - 多论文对比/多维度提问并行拆分为多条聚焦 `search_papers` 调用（`is_parallel_safe=True`）；
   - 跨话题回溯与库内盘点路由目录工具；
   - 结合工具返回的 `Retrieval notices`（如 `Relevance degraded (fallback_top1, top_score=...)`），限定至多 1–2 轮有界补充检索。

---

## 五、三大原生接合点与核心文件改动清单

### 新增文件
1. **`src/shed_agent/tools/search_papers.py`（接合点 ①）**
   - `SearchPapersArgs`（Pydantic `extra="forbid"` 模型，直接复用 `SEARCH_PAPERS_PARAM_DESCRIPTIONS` 生成 OpenAI JSON Schema）；
   - `SearchPapersConfig`、`SearchPapersRuntime`、`make_search_papers_tool()`；
   - 复用 `context_images()` 提取最多 3 张图表原图，转成 Shed 原生多模态块 `{"type": "image", "data": ..., "mime_type": ...}` 与低 Token 文本证据一并返回，并注明 `Figure k corresponds to [cN]`；
   - 文本中完全隐藏原始 `chunk_id` 与本地路径，完整 `SourceLocator` 坐标下沉到 `ToolResult.meta["citations"]`；
   - 在不侵入底层检索引擎的前提下支持 `paper_ids`、`tags`（外部 `tag_resolver` 或文档元数据过滤）与 `year_range` 收敛。
2. **`src/shed_agent/citations.py`（接合点 ②）**
   - `CitationEntry`、`CitationRegistry`、`RenderedCitation`、`RenderedCitations`；
   - 线程安全的回合级句柄分配器 `reserve_handle()`（确保同轮并行 `search_papers` 分配互不冲突的 `c1, c2, ...`，同分块自动去重复用同一句柄）；
   - `as_tool_result_hook()` 监听 `ToolResultHook.meta["citations"]` 自动登记并触发 `on_citations` 回调推送前端；`as_turn_reset_hook()` 在新回合清空过期句柄；
   - `validate_and_render()` 确定性校验回答中的 `[cN]`，按首次出现顺序重排为 `[1]`、`[2]`，并剥离模型编造的非法句柄（记录至 `invalid_handles`）。
3. **`src/shed_agent/paper_reference.py`（接合点 ③）**
   - `ReaderContext`、`ResolvedPaperScope`、`PaperReferenceParser`、`PaperScopeHook`；
   - 复用 `UserInputHook` 模式解析 `@论文名` / `#专题`（自动跳过邮箱与 `.py`/`.md` 等源码文件，兼容现有 `FileReferenceParser`），并结合阅读器当前聚焦论文、页码与划词文本注入紧凑的 `<reader_scope>` 提示块。
4. **`tests/coding/test_search_papers.py`**
   - 覆盖 Schema 与 `PermissionGate` 只读免批、双语契约软错误拦截、零改动双语预计算向量 + 5 阶段管线合并 + Rerank 降级提示、多模态图表 `ToolResult`、`paper_ids`/`tags`/`year_range` 作用域收敛、`run_agent_loop` 并行侧信道引文登记与确定性校验渲染、`PaperScopeHook` 解析与取消信号处理。

### 修改文件
- **`src/shed_core/hooks.py` & `src/shed_core/loop.py`**：向后兼容地为 `ToolResultHook` 新增默认空字典字段 `meta`，并在 `_execute_tools_turn` 中透传 `dict(res.meta)`，打通侧信道（共 4 行增量改动）。
- **`src/shed_agent/permissions.py`**：将 `"search_papers"` 加入 `READONLY_TOOLS`，使其在 `review` / `readonly` 模式下自动免批放行。
- **`src/shed_agent/prompt.py`**：补齐 WeKnora 9 类意图路由、广义整理例外、多模态附件线索融入、`SEARCH_PAPERS_TOOL_DESCRIPTION` 与 `year_range` 参数描述（完整系统提示词仍控制在 ~931 Token）。
- **`src/shed_agent/tools/__init__.py` & `src/shed_agent/__init__.py`**：导出新增工具、引文注册表与阅读作用域 API。
- **`tests/coding/test_prompt.py`**：补充 WeKnora 意图路由与工具说明断言并更新长度预算阈值。

---

## 六、标准装配示例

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

# 2. 构建复用既有 RAG 5 阶段检索核的 search_papers 工具
search_tool = make_search_papers_tool(
    search_service=hybrid_search_service,
    chunk_repo=pg_chunk_repo,
    knowledge_repo=pg_knowledge_repo,
    kb_repo=kb_repo,
    rerank_models=rerank_model_service,
    citation_registry=citation_registry,
    config=SearchPapersConfig(
        default_kb_ids=("default_papers",),
        rerank_model_id="bge-reranker-v2-m3",
        rerank_top_k=6,
    ),
)

# 3. 生成精炼的文献助手系统提示词并注册三大 Hook
system_prompt = build_research_prompt(tools=[search_tool], language="zh-CN")
agent.hooks.register(ToolCallHook, PermissionGate(mode="review"))
agent.hooks.register(UserInputHook, citation_registry.as_turn_reset_hook())
agent.hooks.register(UserInputHook, scope_hook)
agent.hooks.register(ToolResultHook, citation_registry.as_tool_result_hook())

# 4. 对模型最终回答做确定性引文校验与展示重编号
rendered = citation_registry.validate_and_render(final_answer)
```

---

## 七、验证摘要

- **单元测试与集成测试**：143 项用例全部通过（覆盖 `test_search_papers.py`、`test_prompt.py`、`test_tool_prompt_formatter.py`、`test_agent_loop_pure.py`、`test_agent.py`、`test_permissions.py`、`test_query_contract.py`、`test_knowledge_qa.py`）。
- **代码静态检查**：`ruff check` 全部涉及文件零告警通过。
- **零侵入核验**：`src/shed_agent/RAG/` 下既有检索过程与字段零改动。
