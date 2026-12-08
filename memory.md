# Shed 文献阅读管理助手改造架构备忘录

> 本文档沉淀 Shed 从“编码 / 依赖迁移 Agent”向“多模态文献阅读与知识管理助手”演进的核心架构决策、模块取舍、代码落点与实施路线，供后续迭代与新会话快速对齐上下文。

---

## 1. 目标形态与核心原则

目标是在 **Shed 底座**上融合 **WeKnora 多模态 RAG 检索引擎** 与 **PaperAgent 的学术阅读体验及防幻觉机制**，形成：

> **Shed Agent Harness（大脑 + 上下文 + 多模态/MCP 底座） + WeKnora 纯检索内核（ES 8 + PG 图文混排） + PaperAgent 阅读交互与严谨引文闭环**

### 三条铁律
1. **职责零重叠（杜绝双大脑打架）**：对话历史、KV-Cache 上下文管理、记忆、多轮规划与流式生成全部归 `shed_core`；`src/shed_agent/RAG/` 收敛为无状态、高精度的**多模态证据检索引擎**，通过 `Tool` + 多模态 `ToolResult` + `Hook` 嵌入 Harness。
2. **保留 Shed 既有优势，不做降级改造**：保留 ES 8 + PostgreSQL 增量双存储、Append-Only 保 KV-Cache 的 `ContextManager`、多模态 `ToolResult` / `image_processing.py` 与 `.mcp.json` 生态。
3. **实证驱动而非拍脑袋调参**：所有检索超参（`rrf_k`、向量/关键词权重、Rerank 阈值降级、MMR `λ`）最终须在真实文献评测集上用 Recall@K / nDCG@K 验证。

---

## 2. WeKnora 11 个阶段的取舍与归属

对照 `src/shed_agent/RAG/type/chatmanage.py` 的 `EventType` 与 `session_knowledge_qa.py`：

| 阶段 | 决策 | 归属与改造说明 |
| :--- | :---: | :--- |
| `LOAD_HISTORY` | **交还 Shed** | 由 `shed_core.Session` + `ContextManager` 统一管理，避免破坏 Prefix KV-Cache。 |
| `MEMORY_RECALL` | **改造融入 Shed** | 不另起炉灶；区分 `USER.md`（偏好）与会话/专题级“仅存已核实论文结论”的结构化记忆。 |
| `QUERY_UNDERSTAND` | **主 Agent 兼职** | 主 Agent 天然持有完整多轮历史，调用 `search_papers(query, keyword_query_en, ...)` 时一步完成指代消解与英文关键词翻译，省掉一次独立 LLM 调用；移除 `PluginExtractEntity`。 |
| `CHUNK_SEARCH` / `CHUNK_SEARCH_PARALLEL` | **核心保留** | 保留多库并发扇出、ES 向量/BM25 混合召回、图像向量召回准入与池补抽、加权归一化 RRF、联网并行召回；**精简掉 FAQ 知识库分支**。 |
| `ENTITY_SEARCH` | **砍掉 / 延后** | GraphRAG 建图烧 Token、学术术语对齐噪点多，在中小规模文献精读场景 ROI 极低。 |
| `CHUNK_RERANK` | **核心保留** | 保留文本 + 图像多模态重排、非文本纯图保底（`kept_images`）、三级阈值降级、复合打分、代码块保护清洗与 MMR 去重；**砍掉 `PluginWikiBoost`**，`PluginMemoryAffinity` 延后。 |
| `WEB_FETCH` | **按需保留** | 仅在开启联网模式且命中外部网页（OpenReview、博客、文档页等）时抓取 Top-N 正文；本地纯读库跳过。 |
| `CHUNK_MERGE` | **核心保留** | 落地 `ContextMerger`，按父块/前后邻块去重叠合并长方法/公式段落，严格保留每段原始 `citation_sources` 和 `source_locators`。 |
| `FILTER_TOP_K` | **核心保留** | 控制证据预算，保留 `top_k_keeping_kept` 保护图表命中；**移除 FAQ 直答优先逻辑**。 |
| `INTO_CHAT_MESSAGE` | **交还 Shed** | 检索证据通过多模态 `ToolResult` 追加为标准 `tool` 消息，保持上下文 Append-Only。 |
| `CHAT_COMPLETION` / `CHAT_COMPLETION_STREAM` | **交还 Shed** | 归 `shed_core.loop` 主循环；`session_knowledge_qa.py` 仅作为可选的“弱模型 / 极速单轮直出 QA API”旁路保留。 |

---

## 3. RAG 模块嵌入 Shed Harness 的三个接合点

1. **多模态检索工具（主通道）**：
   - 将 `build_retrieval_pipeline()` 精简后的 5 步纯检索管线封装为 `search_papers` 工具。
   - 直接利用 `shed_core/tools/core.py` 中 `ToolResult.serialize()` 的原生多模态能力，返回 `[{"type": "text", ...}, {"type": "image", ...}]`：文本部分为带短句柄（`[c1]`、`[c2]`）的合并证据与 `RerankDiagnostics` 状态提示；图片部分由 `image_evidence.context_images()` 注入最多 3 张命中图表原图，直接送入 VLM 视野。
   - **自然实现 Reflect 补搜**：当返回结果包含 `THRESHOLD_DEGRADED` / `ALL_BELOW_THRESHOLD` 提示时，主 Agent 自主换词二次检索或切换目录盘点。
2. **侧信道短句柄引文表（`ToolResult.meta` + `ToolResultHook`）**：
   - 冗长的 `chunk_id`、`paper_id`、`SourceLocator`（页码与 `bbox`）不塞进给模型的文本，而是写入 `ToolResult.meta`。
   - 通过 `ToolResultHook` 登记到当前回合的 `CitationRegistry`（如 `c1 -> CitationSource`）并推送给前端；模型只需在回答中输出 `[c1]`，渲染层确定性校验（拦截虚构引用）并映射为 `[1]` 及原文高亮坐标。
3. **阅读器作用域注入（`UserInputHook`）**：
   - 复用 `shed_agent/agent.py` 中 `UserInputHook` 模式，解析前端划词上下文、`@论文名`、`#专题标签`，转为当前回合默认检索范围（`paper_ids` / `tag_ids`）。

---

## 4. RAG 层待补齐的核心能力

### 4.1 DocReader 多模态文献入库管线（最高优先级）
目前下游的 `image_ocr` / `image_caption` / `image_vector` 回查与 `source_locators` 均已就绪，亟需补齐上游生产链：
- **PDF 版面解析**：引入 `pymupdf`（或 Docling/MinerU），实现双栏阅读序还原（按中轴线划分全宽/左栏/右栏，防双栏文字错行）与 NFKC 连字归一化。
- **坐标与结构提取**：提取页码、`bbox` 归一化坐标和字符偏移，填充 PostgreSQL `chunks.source_locators`；按学术章节（Abstract / Intro / Method / Experiments / Conclusion）切分并过滤 References/Appendix，写入 `parent_chunk_id`、`pre_chunk_id`、`next_chunk_id`、`context_header`。
- **多模态子块生产**：切出论文图表与关键公式图片，产出 `image_vector`、`image_ocr`、`image_caption` 子块关联至父块。
- **ES 写入与原件托管**：补齐 `ElasticsearchRetrieveRepository` 的 `save` / `batch_save` / `delete_by_knowledge_id_list`；导入时做 `SHA-256` 去重并将原件托管至应用目录，实现“导入即阅读、增量建索引”。

### 4.2 离线增强索引（派生问题 + 文档摘要）
- 落地 `prompt_templates/generate_questions.yaml` 与 `generate_summary.yaml` 的入库异步任务：
  - 为正文块生成潜在研究问题索引（盘活 ES 已有的 `_IS_GENERATED_QUESTION` 过滤脚本与重排拼接）；
  - 为每篇论文生成结构化摘要，直接支撑“全库目录选文”。

### 4.3 检索域适配与补缺
- **改造 `RetrievalScope`**：将 `src/shed_agent/RAG/retriever.py` 中面向 Python 包的 `package / from_version / to_version`（PEP 440）替换为文献元数据（`paper_ids`、`authors`、`venue`、`year_from / year_to`、`sections`、`tags`），同步更新 ES 前置过滤并补齐 `tag_ids` 实现（消除当前 `NotImplementedError`）。
- **中英跨语种 BM25**：在 `SearchParams` 新增 `keyword_query_en`（严格保留专有名词与数字的英文关键词查询），解决中文问英文论文时 BM25 失灵问题。
- **全库目录选文（Catalogue）**：在 PG 仓储新增 `list_paper_catalogues(excluded_ids)`（每篇只返回标题、元数据与摘要/开篇片段），专门处理“库里除了 A 还有哪些相关文章？”的全局盘点。
- **实体插件与合并器落地**：补齐 `chat_pipeline/plugins.py` 核心插件的具体实现与 `ContextMerger`（按修订号去重叠拼接、保留原始定位）。
- **联网文献源**：接入 arXiv Atom API（带 3 秒礼貌限流、HTTPS 域名白名单、50MB 与 `%PDF` 校验）及可插拔网页正文抓取，或通过 MCP 扩展 Zotero / Semantic Scholar。

---

## 5. Shed 上下文、记忆与 Agent 层的精准改进

### 5.1 保持不变的底层优势
`src/shed_core/context.py` 的双水位压缩（80% 触发 / 60% 目标）、Append-Only 前缀保 KV-Cache、真实 `usage` 动态锚定校准 `_ratio`、`_snap_cut_to_group` 防撕裂调用链、事务性预算修正循环明显强于 PaperAgent，**全部保留**。

### 5.2 面向文献阅读必须做的 4 项改造
1. **`budget_tool_results()` 支持多模态 `tool` 消息**（`src/shed_core/context.py`）：
   - 修复当前 `not isinstance(m.content, str)` 直接跳过多模态工具输出的盲区。
   - 对超出近期窗口（如倒数第 2 轮以前）的历史检索输出：剥离旧图 Base64 替换为轻量来源占位（如 `[image omitted: Figure 2, chunk_id=...]`，原图随时可重读），对超长 `text` 块正常落盘外存并保留预览。
2. **摘要模板与足迹提取策略化（Coding → Research）**：
   - 将 `SUMMARIZATION_PROMPT_TEMPLATE` 与 `extract_file_operations()` 抽成可注入策略。
   - 文献摘要模板强制要求保留**论文归属、精确实验数字、限定条件、否定句与未解疑问**，禁止把不确定结论升级为肯定事实。
   - 文献足迹提取改为从检索/精读工具中收集 `<discussed-papers>`（`paper_id`、标题、关键页码/引文句柄）。
3. **摘要失败冷却期（Cooldown）与出处保底校验**：
   - 借鉴 PaperAgent `memory_compression.py` 的输入指纹 + 冷却期机制，避免预算无解时每轮重复调 3 次 summarizer 烧 Token；提交摘要前确认关键论文出处未丢失。
4. **记忆职责分层 + Evidence-Only Writes**：
   - 保留 `USER.md` 存跨会话研究兴趣与输出偏好（启动冻结，不破坏 KV-Cache）。
   - 论文结论改为**会话/专题级结构化阅读记忆**，严格执行证据门禁（仅允许通过引文校验、带 `paper_id / chunk_id` 的事实写入），防止模型猜想持久化污染后续会话。

### 5.3 明确避坑红线
- **严禁照搬 PaperAgent `prompt_context.py` 的每轮动态截断历史与改写前缀投影**：PaperAgent 是无状态单轮请求，而 Shed 依赖 Append-Only 前缀吃服务端 Prompt Cache；每轮改写前缀会导致缓存全部失效、成本反而大幅上升。

### 5.4 Agent 工具集与防幻觉
- 新增 `build_research_tools()` 替代默认编码工具（或通过模式开关隔离）：`search_papers`、`list_catalogue`、`read_paper_pages`、`read_page_image`、`search_online_literature`、`import_paper`、（可选）`save_reading_note`。
- 重写文献专用 System Prompt，明确区分「基础概念题（直接解释）」与「具体文献问题（必须检索、严禁编造数值、标注 `[cN]`、证据不足直说缺口）」。
- 在回答输出前增加轻量 **Grounding 引文校验**，核对所有 `[cN]` 均来自本轮真实检索结果，再做编号渲染。

---

## 6. 交互体验（Web 阅读台）与离线评测

### 6.1 FastAPI Web 阅读工作台（借鉴 PaperAgent）
保留 `shed-tui` 给纯终端用户，新增 `shed_web`（FastAPI + Uvicorn）补齐视觉阅读体验：
- **任务持久化 + 快照式 SSE**：任务状态落库（可直接复用 PostgreSQL），内存维护带 `revision` 版本号的任务快照流，刷新页面或断线重连后无缝接续进度与已生成回答；写接口校验 `Origin` + 自定义请求头防本地 CSRF。
- **双层 PDF 原文阅读器**：后端 PyMuPDF 渲染页面 PNG + 透明字符坐标层，前端直接消费 `SourceLocator` 实现**点击 `[1]` 跳页并字符级高亮**（匹配不到绝不造假高亮）、放大阅读与**划词提问**。
- **白盒透明面板**：将 Shed 现成的 `RetrieveTracer`、`RerankDiagnostics` 与 `compute_session_usage` 渲染为可折叠的「查看检索过程」和「Token/费用明细」。
- **部署选项**：为 ES 8 + PostgreSQL 提供 `docker-compose.yml` 一键启动；若面向个人零依赖本地安装，可基于现有 `RetrieveEngine` / `SearchResultRepository` Protocol 补充一套 SQLite + FAISS/BM25 轻量本地后端。

### 6.2 离线评测与参数调优
- 构建 20~30 篇代表论文、50~100 道题的小型评测集（覆盖单篇精读、图表问答、跨篇对比、多轮追问、全库选文、无依据拒答）。
- 量化实测 Recall@5、nDCG@5、引文准确率与 Token 开销，针对文献语料真实校准 `rrf_k`（重点对比 `5 / 10 / 60`）、向量/关键词权重、Rerank 降级阈值与 MMR `λ`。

---

## 7. 分阶段实施清单

### Phase 1：文献入库与终端 MVP 闭环
- [ ] 实现双栏 PDF 解析 + 章节切分 + `source_locators` / 父邻块入库管线
- [ ] 补齐 `ElasticsearchRetrieveRepository` 写入与删除接口，支持原件托管与 SHA-256 去重
- [ ] 改造 `RetrievalScope` 适配文献元数据，补齐 `tag_ids`、`keyword_query_en` 与 `list_paper_catalogues()`
- [ ] 落地 `ContextMerger` 及核心 `StagePlugin`，将 5 步纯检索管线封装为多模态 `search_papers` 工具
- [ ] 编写 `build_research_tools()` 与学术 System Prompt，在 `shed-tui` 中跑通多轮文献问答

### Phase 2：Harness 上下文适配、防幻觉与 Web 阅读台
- [ ] 升级 `ContextManager`：支持多模态 `budget_tool_results()`、文献摘要模板、`<discussed-papers>` 足迹与失败冷却期
- [ ] 落地侧信道 `CitationRegistry`（`[cN]` 短句柄）、流式引文解码与后置 Grounding 校验
- [ ] 区分 `USER.md` 偏好与会话级 Evidence-Only 结构化阅读记忆
- [ ] 新增 FastAPI + 快照式 SSE 后端与双栏 PDF 阅读器（点击引用高亮、划词追问、过程追踪与用量统计）

### Phase 3：多模态差异化超越、生态与评测调优
- [ ] 完善图表/公式 OCR + VLM Caption + `image_vector` 离线生产链，打通图表原图直出精读
- [ ] 接入入库异步摘要与派生问题生成（`generate_summary` / `generate_questions`）
- [ ] 通过原生 MCP 对接 arXiv / Semantic Scholar / Zotero，补齐 `WEB_FETCH` 正文抓取
- [ ] 建立文献离线评测集，实测调优 `rrf_k`、混合权重、重排阈值与 MMR `λ`
