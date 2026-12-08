# `search_papers` 链路 6 类缺陷修复报告

> 本文档记录针对 `search_papers` 集成与运行链路中复现的 6 类高优先级缺陷的根因分析、工程修复方案、改动文件清单与回归测试验证结果。全部修复过程**未改动 `src/shed_agent/RAG/` 原有检索逻辑与字段定义**。

---

## 一、修复总览

| # | 缺陷描述 | 核心根因 | 修复要点 | 回归用例 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | 默认 Shed 入口缺少文献装配与流式/终态引用渲染 | `ShedAgent`、`RpcServer` 与 TUI 启动入口固定走编码模式，且 `run()` / `run_stream()` 未接入引用渲染 | 支持 `agent_profile="research"`（含 `--profile research`、RPC `initialize`/`prompt` 与 `ShedAgent.create_research_agent`），自动装配 `search_papers`、研究提示词、`PaperScopeHook`、`CitationRegistry`（含 `citations_updated` 侧信道推送），并引入 `StreamingCitationRenderer` 跑通流式与终态引用渲染 | `test_shed_agent_and_rpc_research_profile_end_to_end_streaming_citations` |
| **2** | 范围过滤返回范围外证据且无法区分无结果与无法执行 | `_resolve_targets` 未对 `kb_ids ∩ paper_ids` 取交集；`tags`/`year_range` 缺元数据时降级跑宽范围召回 | 召回前严格对 `kb_ids ∩ paper_ids` 取交集（二次防护过滤 `SearchTarget`）；`tags`/`year_range` 改为 fail-closed，统一输出 `filter_status`（`applied` / `no_matches` / `unsupported`）与 `unsupported_filters` | `test_scope_filtering_rejects_cross_kb_and_distinguishes_no_matches_vs_unsupported` |
| **3** | OpenAI 路径丢弃工具返回的图表 | `OpenAIProvider._convert_messages()` 对 `role="tool"` 仅发 `msg.text_content` | 严格限定在 OpenAI 适配器层：连续保留整批并行 `tool` 消息文本与 `tool_call_id`，批次结束后追加一条仅用于本次 API 请求的 `role="user"` 消息，交替放入图表来源标签与 `image_url` 块；Session 仍保存原始多模态结果 | `test_openai_provider_appends_user_image_message_after_parallel_tool_batch` |
| **4** | 跨轮复用句柄错绑引用；`verified=False` 被编号 | `CitationRegistry.reset()` 将 `_counter` 清零导致新回合重用 `c1`；校验未检查 `entry.verified` | 会话内计数器单调递增永不回退（`reset`/`begin_turn` 仅失效活跃映射并把旧句柄归入 `_expired_handles`）；新增 `sync_from_messages()` 避让历史会话旧句柄（跳过 system 示例）；校验严格拒绝过期、未登记与 `verified=False` 条目 | `test_citation_registry_prevents_cross_turn_misbinding_and_blocks_unverified` |
| **5** | 合并正文超出句柄对应的原文范围 | 单可引用子块时句柄绑子块，正文却取合并后的 `row.content`；无已核实子块时仍分配句柄 | 单块 `[cN]` 严格展示 `citable[0].content` 与其定位，与 `CitationEntry.text` / `SourceLocator` 1:1 对齐；无已核实子块的重写行标注 `[Unverified Context — do not cite]`，不暴露可引用句柄 | `test_merged_single_citable_source_strictly_matches_handle_body` |
| **6** | 多模态工具结果绕过免费压缩层 | `budget_tool_results()` 用 `not isinstance(m.content, str)` 直接跳过列表消息 | 扩展 `budget_tool_results()` 支持多模态列表消息：按纯文本长度或图文等效字符数（`_msg_chars`）触发落盘，文本写 `.txt`、内联图片写 `_img_<n>.<ext>` 并替换为 `<persisted-output>` 预览 | `test_multimodal_tool_result_offloaded_by_free_budget_layer` |

---

## 二、逐项根因与修复细节

### 缺陷 1：默认 Shed 入口缺少文献工具装配与引用渲染

- **改动文件**：
  - [src/shed_agent/settings.py](file:///G:/GoCode/Shed/src/shed_agent/settings.py)
  - [src/shed_agent/agent.py](file:///G:/GoCode/Shed/src/shed_agent/agent.py)
  - [src/shed_agent/rpc_server.py](file:///G:/GoCode/Shed/src/shed_agent/rpc_server.py)
  - [src/shed_agent/citations.py](file:///G:/GoCode/Shed/src/shed_agent/citations.py)
  - [shed-tui/bin/shed.js](file:///G:/GoCode/Shed/shed-tui/bin/shed.js)、[shed-tui/src/app.ts](file:///G:/GoCode/Shed/shed-tui/src/app.ts)、[shed-tui/src/client.ts](file:///G:/GoCode/Shed/shed-tui/src/client.ts)
- **修复内容**：
  1. **`ShedAgent` 原生双模式装配**：新增 `agent_profile: Literal["coding", "research"] = "coding"` 与便捷工厂 `ShedAgent.create_research_agent(...)`。在 `research` 模式下自动装配 `search_papers` 工具（绑定共享 `CitationRegistry`）、研究模式系统提示词（`build_research_prompt`）、`PaperScopeHook`（`UserInputHook`）与 `CitationRegistry`（`UserInputHook` 换轮 + `ToolResultHook` 侧信道登记 + 会话恢复历史句柄同步），并默认不混入编码工具。
  2. **流式与终态引用渲染全链路闭环**：
     - 在 `citations.py` 中新增 `StreamingCitationRenderer`，通过末尾前缀正则 `[ \t]*\[(?:c\d*)?$` 暂存跨分片拆断的 `[cN]`（连同紧邻前置空白一并缓冲，确保剥离无效句柄后不残留多余空格），流式输出增量拼接结果与终态 `validate_and_render()` 严格字节级一致；
     - `ShedAgent.run()` 与 `ShedAgent.run_stream()` 自动对助手输出执行引用渲染，在 `MessageUpdate` 实时产出 `[1]`/`[2]`，并在 `MessageEnd.message.metadata["citations"]` 与 `AgentEnd.final_text` 交付最终已校验文本与结构化引用。
  3. **CLI / TUI / RPC 产品入口打通**：
     - `shed-tui` 与 `rpc_server.py` 支持 `--profile research` 参数（以及 `Settings.default_agent_profile` / 环境变量 `SHED_AGENT_PROFILE`）；
     - `RpcServer` 支持注入 `search_papers_runtime` 或 `research_runtime_factory`，在 `initialize` 返回 `profile` 与激活的 `tools` 列表；`prompt` 参数支持每轮传入 `readerContext` 动态更新阅读器聚焦状态；`CitationRegistry` 通过 `on_citations` 实时发射 `{"type": "citations_updated", ...}` 事件通知，并在 `agent_end` 附带 `citations` 与 `invalidCitations`。

---

### 缺陷 2：范围过滤可能返回范围外证据

- **改动文件**：[src/shed_agent/tools/search_papers.py](file:///G:/GoCode/Shed/src/shed_agent/tools/search_papers.py)
- **修复内容**：
  1. **严格作用域交集（杜绝跨库泄漏）**：
     - 在 `_narrow_paper_scope()` 中，当同时存在 `kb_ids` 与 `paper_ids` 且配置了 `knowledge_repo` 时，先查文档归属并仅保留 `knowledge_base_id in set(kb_ids)` 的论文，越界论文记入 `out_of_scope_paper_ids`；交集为空时直接短路返回 `ok=True, hit_count=0, filter_status="no_matches"`，绝不触达外库；
     - 若外部 `tag_resolver` 返回的 `paper_id` 越出 `kb_ids`，同样在交集阶段剔除；
     - 在 `_resolve_targets()` 末尾再次用 `allowed_kbs` 过滤 `SearchTarget` 做纵深防御。
  2. **失败关闭（Fail-Closed）与清晰状态区分**：
     - `tags`：无 `tag_resolver` 且库内文档无任何标签元数据时，不再放行宽范围查询，而是返回 `ToolResult(ok=False)` 与 `diagnostics={"filter_status": "unsupported", "unsupported_filters": ["tags"]}`；当库有标签元数据但查无匹配时，返回 `ToolResult(ok=True, hit_count=0)` 与 `filter_status="no_matches"`。
     - `year_range`：前置或后置均未检测到任何可解析年份元数据时，同样 fail-closed 返回 `ok=False, filter_status="unsupported", unsupported_filters=["year_range"]`，绝不返回未过滤的宽范围命中。

---

### 缺陷 3：OpenAI Chat Completions 路径丢弃工具返回的图表

- **改动文件**：
  - [src/shed_llm/providers/openai.py](file:///G:/GoCode/Shed/src/shed_llm/providers/openai.py)
  - [src/shed_llm/models.py](file:///G:/GoCode/Shed/src/shed_llm/models.py)
  - [src/shed_core/session/jsonl.py](file:///G:/GoCode/Shed/src/shed_core/session/jsonl.py)、[src/shed_core/session/session.py](file:///G:/GoCode/Shed/src/shed_core/session/session.py)
  - [src/shed_agent/tools/search_papers.py](file:///G:/GoCode/Shed/src/shed_agent/tools/search_papers.py)
- **修复内容**：
  1. 在 `ImageContent` 及 Session 资产落盘/回填中向后兼容地保留可选 `label` 字段；`search_papers` 为每张提取的图表写入来源标签（如 `检索图表，对应 [c1]（Self-RAG）`），同时 `OpenAIProvider` 也支持从 `msg.text_content` 的 `Figure N corresponds to ...` 自动兜底提取标签。
  2. 改造 `OpenAIProvider._convert_messages()`：
     - 连续遇到 `role="tool"` 消息时，先逐条按原 `tool_call_id` 输出其 `msg.text_content`，并把其中的图片按「`text` 标签块 + `image_url` 图片块」交替收集到 `pending_tool_images`；
     - 在连续工具批次结束时（遇到下一条非 `tool` 消息或列表末尾），追加一条仅用于本次 API 请求的 `{"role": "user", "content": pending_tool_images}` 补图消息；
     - 保证出站载荷顺序严格为：`assistant(tool_calls)` → `tool A` → `tool B` → `user(图表)`，既遵守 Chat Completions `role="tool"` 纯文本协议，又保持工具调用与结果连续、图像与 `[cN]` 精准对应。
  3. 补图逻辑完全封装在 OpenAI 适配器内部；`Session` 持久化仍保留原始多模态 `tool` 消息，`ToolResult.meta` 仍独立承载引文坐标（后续切换至 OpenAI Responses API 时，可直接在 `function_call_output.output` 合并 `input_text` 与 `input_image`，无需改动上层工具与 Session）。

---

### 缺陷 4：跨轮复用句柄错绑引用与 `verified=False` 条目被编号

- **改动文件**：[src/shed_agent/citations.py](file:///G:/GoCode/Shed/src/shed_agent/citations.py)
- **修复内容**：
  1. **会话级单调计数器 + 过期集**：`CitationRegistry.begin_turn()` / `reset()` 清空当前回合活跃映射并将旧句柄移入 `_expired_handles`，**不再将 `_counter` 归零**。第 1 轮论文 A 分配 `c1`，第 2 轮论文 B 从 `c2` 起分配；即使模型在下一轮误用旧 `[c1]`，也会被明确拦截并记入 `invalid_handles` 与 `expired_handles`。
  2. **会话恢复历史句柄同步**：新增 `sync_from_messages(messages)`，自动扫描历史对话中非 `system`/`developer` 消息里已出现的 `[cN]`（跳过系统提示词中的 `(e.g. [c1])` 示例），将其加入 `_expired_handles` 并推进 `_counter`，确保重启恢复会话后同样不撞号。
  3. **严格核实检查**：`StreamingCitationRenderer` 与 `validate_and_render()` 同时检查 `entry is not None and entry.verified`，对 `verified=False` 条目拒绝编号，记入 `invalid_handles` 与 `unverified_handles` 并按 `strip_invalid` 剥离。

---

### 缺陷 5：合并正文超出句柄对应的原文范围

- **改动文件**：[src/shed_agent/tools/search_papers.py](file:///G:/GoCode/Shed/src/shed_agent/tools/search_papers.py)
- **修复内容**：
  1. 当 `len(citable) == 1` 时，`_format_evidence_and_citations()` 不再使用可能包含父块/邻近块外溢文字的 `row.content`，而是严格使用 `src = citable[0]` 自身的 `src.content`、`src.source_locators` 与 `src.image_info` 渲染 `[c1]` 块，确保模型在 `[c1]` 下看到的每一句文本都在 `CitationEntry.text` 与 PDF 高亮坐标覆盖范围内。
  2. 当重写结果无法回溯出任何已核实子块（`citable` 为空）时，改为输出 `[Unverified Context — do not cite]`，不再伪造或分配 `[cN]` 句柄。

---

### 缺陷 6：多模态工具结果绕过免费压缩层

- **改动文件**：[src/shed_core/context.py](file:///G:/GoCode/Shed/src/shed_core/context.py)
- **修复内容**：
  1. 改造 `budget_tool_results()`：不再直接跳过 `isinstance(m.content, list)` 的多模态 `tool` 消息；
  2. 当纯文本长度或含图等效字符数（`_msg_chars(m)`，每图折算 `IMAGE_EQUIVALENT_CHARS = 4800`）超过 `max_chars`（默认 20,000）时：
     - 将完整文本（含落盘图片清单）写入 `<results_dir>/<tool_call_id>.txt`；
     - 将内联 Base64 图片解码落盘为 `<results_dir>/<tool_call_id>_img_<n>.<ext>`（若为 `asset_path` 则保留原资产路径引用）；
     - 在发送视图副本中替换为紧凑纯文本 `<persisted-output>` 预览（含 `Full` 路径、`Images offloaded` 摘要及 2,000 字符头尾预览），原消息对象与 Session 记录保持不变。

---

## 三、验证结果

- **Python 回归测试**：**214 passed（0 failed）**，覆盖：
  - `tests/coding/test_search_papers.py`（14 项，含 6 类缺陷的全部复现与端到端回归测试）
  - `tests/coding/test_prompt.py`、`tests/coding/test_rpc_server.py`、`tests/coding/test_coding_agent_prompt_integration.py`、`tests/coding/test_permissions.py`
  - `tests/core/test_context.py`、`tests/core/test_agent_loop_pure.py`、`tests/core/test_agent.py`
  - `tests/llm/test_openai_provider.py`、`tests/llm/test_models.py`
  - `src/shed_agent/RAG/tests/test_query_contract.py`
- **静态检查**：`ruff check` 覆盖全部 19 个新增/改动 Python 文件，`All checks passed!`。
- **TUI 构建与测试**：`npm run build --prefix shed-tui` 编译通过，`npm test --prefix shed-tui` 验证通过。

---

## 四、第二批深层集成缺陷修复（缺陷 7–12）

在第一批修复后的全链路复核中，进一步复现并定位了 6 个深层集成问题，现已全部修复并补齐端到端回归测试：

| # | 缺陷描述 | 核心根因 | 修复要点 | 回归用例 |
| :---: | :--- | :--- | :--- | :--- |
| **7** | CLI 研究模式仍未装配 `search_papers`（工具列表仅 `memory`） | `rpc_server.py:main()` 仅传 `default_profile` 未注入检索运行时/工厂；`session_resume` / `session_new` 也退化为裸编码 `ShedAgent` | 新增开箱可用的懒加载检索运行时 `LazySearchPapersRuntime` 与 `create_default_research_runtime()`（支持 `SHED_RESEARCH_RUNTIME_FACTORY` / `SHED_RESEARCH_KB_IDS` / `settings.research_kb_ids`）；抽出 `RpcServer._build_agent()` 统一服务 `initialize` / `session_resume` / `session_new`，CLI `--profile research` 开箱即挂载 `search_papers` 与研究提示词指南 | `test_cli_research_profile_mounts_search_papers_without_manual_runtime` |
| **8** | 压缩在模型首次看图前移除本轮证据 | `budget_tool_results()` 无差别扫描末尾最新 `tool` 消息，导致本轮刚返回的图文证据在首次送交模型前被压成纯文本预览 | 在 `budget_tool_results(..., preserve_unseen_multimodal=True)` 中识别消息流最末连续未阅 `tool` 批次：对本轮尚未送交模型的图文消息保留全部图片块（仅当纯文本超 `max_chars` 时单独落盘文字）；模型回复使其进入历史后再按历史规则将文本与图片整体落盘 | `test_multimodal_tool_result_offloaded_by_free_budget_layer` |
| **9** | 阅读器切换知识库只改变提示词 | `readerContext.defaultKbIds` 仅写入 `<reader_scope>`，未透传给工具入参或检索运行时 | 为 `SearchPapersRuntime` / `LazySearchPapersRuntime` 增加 `default_kb_ids_provider`（由 `ShedAgent` / `RpcServer` 自动绑定至当前 `readerContext.defaultKbIds`），同时为 `SearchPapersArgs` 与工具包装器新增显式可选参数 `kb_ids`，路由优先级为：`显式 kb_ids > 阅读器 defaultKbIds > 运行时 default_kb_ids` | `test_reader_context_default_kb_ids_routes_retrieval_to_selected_kb` |
| **10** | 年份筛选晚于候选截断；标签缺少 PostgreSQL 接入 | `PostgresSearchResultRepository` 缺少按库枚举方法；缺前置元数据时年份过滤在合并与 `FILTER_TOP_K` 之后执行，导致 `K=1` 时高分旧年份候选挤掉已召回的目标年份候选 | 在 `PostgresSearchResultRepository` 纯增量补充 `list_knowledge_by_knowledge_base_id()`（满足 `QAKnowledgeRepository` 协议，未改动任何原有 SQL 与字段），全库标签与年份前置筛选直接可用；并将未前置的年份过滤提前至 `CHUNK_SEARCH_PARALLEL` / `CHUNK_SEARCH` 之后、`CHUNK_RERANK` / `CHUNK_MERGE` / `FILTER_TOP_K` 之前执行（chunk 缺年份时自动批量回查 `get_knowledge_by_ids`） | `test_year_filter_runs_before_top_k_truncation_and_postgres_tag_filter`、`test_list_knowledge_by_knowledge_base_id_queries_knowledges_table` |
| **11** | 恢复会话后丢失引用编号和定位 | `shed_core/agent.py` 在 `ShedAgent` 渲染前即落盘原始助手消息（含 `[c1]`、无 `citations`），且 `loop.py` 在 yield `MessageEnd` 之后才将原始助手消息追加到 `messages` | 在 `ShedAgent.run_stream()`（并让 `run()` 复用 `run_stream()`）完成助手引文渲染后，同步将渲染后的 `[1]` 与 `metadata["citations"]` 等写回持久化 `Session`（原子 `save()`）及内存 `self.agent.messages`（在 `MessageEnd` / `TurnEnd` / `AgentEnd` 闭环对齐）；`CitationRegistry.sync_from_messages()` 同步扫描 `metadata["citations"]` 中记录的旧句柄以防恢复后撞号 | `test_session_history_and_resume_preserve_rendered_citations_and_locators` |
| **12** | 流式增量与终态文本在特定分片下仍可能不同 | 仅在出现 `[` 时暂存前置空格，导致 `["X ", "[c99]", " Y"]` 流式拼接为 `"X  Y"` 而终态清理为 `"X Y"` | 重构 `StreamingCitationRenderer` 为局部空白结算状态机：暂存未闭合 `[c...` 前缀与待决水平空白，仅在真正剥离无效句柄的边界折叠多余空格或吞并标点/换行/行首/文末孤立空白，不在 `finalize()` 做二次改写，严格保证任意切分下流式拼接与终态逐字节一致且不误伤正文合法双空格 | `test_streaming_citation_renderer_byte_exact_parity_across_all_splits` |

### 第二批验证结果

- **Python 全量回归测试**：**220 passed, 2 skipped（0 failed）**（2 项跳过为需外部 `RAG_TEST_POSTGRES_DSN` 的实库集成用例），新增 6 项精确复现与回归测试全部通过。
- **静态检查**：`ruff check` 覆盖全部 12 个新增/改动 Python 文件，`All checks passed!`。
- **TUI 端到端测试**：`node shed-tui/test/e2e.test.js` 全绿通过。

---

## 五、第三批并发、多图绑定与预算缺陷修复（缺陷 13–17）

在第二批修复后的并发与边界审计中，进一步复现并修复了 5 个边界缺陷，并补齐完整端到端回归测试：

| # | 缺陷描述 | 核心根因 | 修复要点 | 回归用例 |
| :---: | :--- | :--- | :--- | :--- |
| **13** | 排队追问会切换正在执行的检索范围 | `RpcServer._handle_prompt` 在判断 `self._is_prompt_running` / 获取 `_prompt_lock` 前就改写共享 `_active_reader_context` | 为 `QueuedMessage` 扩展 `metadata` 与 `Agent.on_dequeue_message` 回调；`ShedAgent.run_stream()` 在轮次开始时锁定本轮阅读器上下文快照 `_pinned_reader_context`；`RpcServer` 对排队 `steer` / `followUp` 随队列项保存各自 `readerContext`，仅在真正出队生效时切换作用域并注入对应 `<reader_scope>` | `test_queued_followup_does_not_mutate_inflight_reader_scope` |
| **14** | 插入 steering 消息会让未阅图表提前被压缩 | `budget_tool_results()` 仅保护消息末尾连续的 `tool` 批次，工具后插入 `user` steering 消息时即失效 | 将未阅判定改为检查最后一条 `role="assistant"` 下标（`i > last_assistant_idx`）：尚未进入模型请求产出回复的 `tool` 图文结果（即使其后紧随 steering 用户消息）完整保留图片块，待模型回复成为历史后再按历史规则落盘 | `test_steering_message_after_tool_result_preserves_unseen_multimodal_images` |
| **15** | 首次并行检索会重复初始化后端 | `LazySearchPapersRuntime._resolve_delegate()` 无互斥锁，多个并行调用同时穿透并各自等待异步 loader | 引入按当前事件循环绑定的 `asyncio.Lock` 与双重检查锁（Double-Checked Locking），确保多个首次并行 `search_papers` 共享同一次后端初始化，绝不重复建连或覆盖实例 | `test_lazy_runtime_concurrent_parallel_calls_initialize_backend_once` |
| **16** | 同一合并结果中的多张图共用全部引用句柄 | 附图标签仅按合并行号 `row_handles[pos]` 取整组句柄，导致跨页多图被共同标注为 `[c1], [c2]` | 抽出 `_extract_context_images()` 完整保留每张图自身的原始 `chunk_id` 与 `url`；`_format_evidence_and_citations()` 按原始 `chunk_id`（次之按子块 `image_info` URL）为每张图精准一对一绑定对应单个句柄，并将精确映射记入 `meta["images"]` | `test_merged_result_multiple_figures_bind_individual_chunk_handles` |
| **17** | 用于展示的引用元数据被计入模型预算 | `_chars_of()` 将助手消息 `metadata` 中不发往模型的长证据 `citations` 一并序列化计费，导致估算虚高并误触发压缩 | 在 `context.py` 中新增 `_DISPLAY_ONLY_METADATA_KEYS`（`citations` / `invalid_citations` / `expired_citations` / `unverified_citations`）与 `_dump_message_for_budget()`，预算估算、切点定位与压缩门控全管线统一剥离纯展示用引用元数据 | `test_display_only_citation_metadata_excluded_from_context_budget` |

### 第三批验证结果

- **Python 全量回归测试**：**225 passed, 2 skipped（0 failed）**，覆盖全部 17 项缺陷的复现与端到端回归测试。
- **静态检查**：`ruff check` 全部改动文件 0 告警通过。
- **TUI 端到端测试**：`node shed-tui/test/e2e.test.js` 通过。

---

## 六、第四批极端边界缺陷修复（缺陷 18–20）

| # | 缺陷描述 | 核心根因 | 修复要点 | 回归用例 |
| :---: | :--- | :--- | :--- | :--- |
| **18** | 摘要压缩切点仍可能丢掉未阅图表 | `_find_cut()` / `_find_budget_cut()` 允许把切点推到未阅工具结果后的 `user(steering)` 消息，导致 5000 token 窗口 + 3 图下预算重试把未阅工具组切进 `llm_summary` | 在 `context.py` 新增 `_unseen_tool_group_start()` 计算尚未送交模型的最新工具调用组保护上界，在 `_find_cut()`、`_find_budget_cut()` 与 `force_compact()` 中强制执行 `cut <= protected_start` 硬不变量（并顺手修复摘要序列化与文件足迹提取对 `ToolCall` 实例对象的兼容） | `test_summary_compaction_preserves_unseen_multimodal_images_with_steering` |
| **19** | `followup_mode="all"` 下批量追问默认作用域被最后一条覆盖 | `MessageQueue.get_followup_messages()` / `get_steering_messages()` 在 `all` 模式下一次性弹出所有不同作用域的排队消息，后一条 `on_dequeue_message` 立刻覆盖前一条的默认库 | 新增 `MessageQueue._select_scope_compatible_batch()`：在 `all` 模式下按阅读器作用域边界切分连续可合批前缀；同作用域追问保持合批出队，遇到切换不同作用域的消息时截断并留待外层循环下一批激活新作用域后执行 | `test_followup_mode_all_isolates_distinct_reader_scopes_across_batched_followups` |
| **20** | 找不到图块时仍可能绑定到错误页码 | 当 `chunk_id` 与 URL 匹配均失败且合并行恰好仅有 1 个引用句柄时，兜底分支将该句柄盲目分配给了未核实图块（如第 2 页图被绑到第 1 页正文） | 删除单句柄盲目兜底分支，并将 URL 匹配收紧为**唯一命中（`len(url_hits) == 1`）**：只有通过原始 `chunk_id` 或唯一子块 URL 核实来源的图表才分配 `[cN]`，未核实图块标注 `未核实来源` 并在 `meta["images"]` 记录 `verified=False` | `test_unmatched_figure_never_binds_wrong_page_single_citation_handle` |

### 第四批验证结果

- **Python 全量回归测试**：**228 passed, 2 skipped（0 failed）**，覆盖全部 20 项缺陷的复现与端到端回归测试。
- **静态检查**：`ruff check` 全部改动文件 0 告警通过。
- **TUI 端到端测试**：`node shed-tui/test/e2e.test.js` 通过。

---

## 七、第五批压缩兜底与元数据解耦修复（缺陷 21–23）

| # | 缺陷描述 | 核心根因 | 修复要点 | 回归用例 |
| :---: | :--- | :--- | :--- | :--- |
| **21** | 保住未阅图表后因高于 60% 目标而退回超窗全历史 | 5000 token 窗口下 3 张未阅图 + 压缩历史约 3792 tokens（`<= 5000` 但 `> 3000`），原事务验收直接放弃提交并退回 >10,000 tokens 全历史 | 在 `_summarize_from_cut()` 中，仅当存在受保护未阅多模态图表导致 60% 目标不可达时，追踪并采用可安全放进窗口（`tokens_after <= budget` 且 `< tokens_before`）的最优压缩结果作为兜底提交；普通无未阅图表场景仍严格维持 60% 目标线不变 | `test_summary_compaction_preserves_unseen_multimodal_images_with_steering` |
| **22** | 未阅图表保护阻断了纯文本历史压缩（导致 `test_summary_after_free_checkpoint_does_not_skip_unsummarized_history` 失败） | `_unseen_tool_group_start()` 对最后一条 `assistant` 后的任意 `tool` 消息一概加锁，误把已落盘的纯文本日志也锁住 | 细化为 `_unseen_multimodal_tool_group_start()`，借助 `_has_image_parts()` 仅保护真正含图片块的未阅多模态工具组；纯文本与已落盘预览日志不受切点锁定，完整恢复纯文本历史摘要压缩 | `tests/core/test_free_compaction.py::test_summary_after_free_checkpoint_does_not_skip_unsummarized_history` |
| **23** | 论文标题里的 `[c1]` 会把未核实图表误标为已核实 | `execute()` 用正则从展示用 `label` 反解析 `[cN]`，导致标题含 `Paper [c1]` 时把未核实图块误标为 `verified=True` | 新增 `_FormattedImageBinding(label, handles)` 与 `_format_evidence_bundle()`，直接传递图块核实阶段得到的真实 `handles` 填充 `meta["images"]`，展示标签仅用于显示 | `test_unmatched_figure_never_binds_wrong_page_single_citation_handle` |
| **24** | 摘要重试抛错或返回空文本时丢弃已通过窗口校验的候选 | `_summarize_from_cut()` 的异常与空摘要分支直接返回 `current_view`，未检查是否已有合格的 `window_fallback` | 在 `except Exception` 与 `if not summary.strip()` 两个失败分支中优先采用已通过窗口校验（`<= budget` 且保图）的 `window_fallback` 提交，避免退回超窗原始历史 | `test_summary_compaction_preserves_unseen_multimodal_images_with_steering` |
| **25** | 首次摘要失败时丢弃已通过窗口校验的免费压缩候选 | `prepare()` 中免费层候选高于 60% 目标但已在窗口内（`<= budget`）时直接丢弃，后续首次摘要失败退回超窗原始历史 | 在 `prepare()` 中保留满足 `candidate_tokens <= budget` 且 `< tokens` 的免费压缩候选 `free_window_fallback`；若 `_do_summarize()` 未提交摘要（首次抛错/空摘要/无安全切点），则兜底提交 `kind="tool_output"` 快照并返回该安全视图 | `test_summary_compaction_preserves_unseen_multimodal_images_with_steering` |

### 第五批验证结果

- **Python 全量回归测试（含 `tests/core/test_free_compaction.py`、`tests/core/test_message_queue.py`、`tests/core/test_context.py`、`tests/coding/test_search_papers.py` 等 13 个测试文件）**：**246 passed, 2 skipped（0 failed）**。
- **静态检查**：`ruff check` 全部改动文件 0 告警通过。
