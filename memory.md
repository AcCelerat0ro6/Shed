# Shed 文献阅读管理助手改造架构备忘录

> 本文档沉淀 Shed 从“编码 / 依赖迁移 Agent”向“多模态文献阅读与知识管理助手”演进的核心架构决策、模块取舍、代码落点与实施路线，供后续迭代与新会话快速对齐上下文。

## 当前进度与下一步

**文献入库、后台调度、检索与引文渲染已接通。当前优先验证同一篇论文在两种 PDF 引擎下的入库和检索结果。**

| 环节 | 当前状态 | 继续工作的位置 |
| --- | --- | --- |
| 文献写入 | PDF / Markdown 导入、原件托管、分块定位、PostgreSQL 持久化与 Elasticsearch 8 索引均已实现 | [入库说明](src/shed_agent/RAG/process_chunks.md) |
| 模型与调度 | 已接入图文 Embedding、Rerank、图注、OCR 和对话模型。独立 Worker 统一消费五个队列 | [Worker 配置与验收](docs/research_worker.md) |
| 文献问答 | `shed --profile research` 已接入只读检索、图文证据、阅读器范围与流式引文。全库目录选文和历史引文回读仍待开发 | [检索运行时设计](docs/research_runtime_design.md) · [检索工具设计](docs/search_papers_design_note.md) |
| 验收 | 已分别验证 MinerU 云端解析和 PyMuPDF 本地入库检索。尚缺同一份样本的双引擎对照记录，以及真实图文模型贯穿入库、检索和引文的验收 | §7 实施清单、§8.1 双引擎要求、§8.2 验收记录 |

**后续每轮 PDF 测试都要同时覆盖 MinerU Cloud（`vlm`）与 PyMuPDF。** 先在两个独立测试知识库中导入同一份可上传的 PDF，核对正文、图表、分块和页码，再用相同问题检查命中原文与引文。离线测试和真实服务验收分开记录。

---

## 1. 目标形态与核心原则

Shed 按分层边界组织多轮对话、文献入库、图文检索与学术引文核验：

1. **分离对话与文献处理职责**。对话历史、上下文管理、记忆、多轮规划与流式生成归 `shed_core`。文献入库、异步增强和证据检索归 `src/shed_agent/RAG/`。研究模式通过 `search_papers`、多模态 `ToolResult` 与 Hook 读取证据，独立 Worker 负责后台写入。
2. **保留现有基础设施**。继续使用 ES 8 和 PostgreSQL 增量双存储、保护前缀缓存的 `ContextManager`、`image_processing.py` 与 `.mcp.json`。
3. **用真实文献评测指导调参**。对比 `rrf_k`、向量与关键词权重、重排阈值及 MMR `λ` 时，统一记录 Recall@K 和 nDCG@K。

---

## 2. 检索问答 11 个阶段的取舍与归属

下表按职责合并 [EventType](src/shed_agent/RAG/type/chatmanage.py) 中的并行与流式变体。研究模式的实际入口是 [search_papers](src/shed_agent/tools/search_papers.py)，另保留 [KnowledgeQAService](src/shed_agent/RAG/chat_pipeline/session_knowledge_qa.py) 的独立 QA 编排。

| 阶段 | 决策 | 归属与改造说明 |
| :--- | :---: | :--- |
| `LOAD_HISTORY` | **交还 Shed** | 由 `shed_core.Session` + `ContextManager` 统一管理，避免破坏 Prefix KV-Cache。 |
| `MEMORY_RECALL` | **改造融入 Shed** | 不另起炉灶；区分 `USER.md`（偏好）与会话/专题级“仅存已核实论文结论”的结构化记忆。 |
| `QUERY_UNDERSTAND` | **主 Agent 负责** | 主 Agent 构造独立问题和 `keyword_query_en`，工具跳过该阶段；历史指代消解与原引文回读后续按需增强。 |
| `CHUNK_SEARCH` / `CHUNK_SEARCH_PARALLEL` | **已实现** | 支持多库并发、ES 向量与 BM25 混合召回、图像向量准入与补抽、加权归一化 RRF。联网召回需宿主注入服务。 |
| `ENTITY_SEARCH` | **砍掉 / 延后** | GraphRAG 建图烧 Token、学术术语对齐噪点多，在中小规模文献精读场景 ROI 极低。 |
| `CHUNK_RERANK` | **按配置执行** | 支持图文重排、纯图保底、三级阈值降级、复合打分、代码块保护清洗与 MMR 去重。工具将重排集中到此阶段，避免重复调用。 |
| `WEB_FETCH` | **可选扩展** | 需开启联网并注入搜索服务和正文抓取插件。内置只读工厂未配置外部文献源。 |
| `CHUNK_MERGE` | **已实现** | `PluginMerge` 实现 `ContextMerger` 协议，扩展父块与邻块、去重叠并回查 `citation_sources` 和 `source_locators`。 |
| `FILTER_TOP_K` | **已实现** | 控制证据预算，使用 `top_k_keeping_kept` 保护图表命中。 |
| `INTO_CHAT_MESSAGE` | **交还 Shed** | 检索证据通过多模态 `ToolResult` 追加为标准 `tool` 消息，保持上下文 Append-Only。 |
| `CHAT_COMPLETION` / `CHAT_COMPLETION_STREAM` | **交还 Shed** | 由 `shed_core.loop` 主循环生成回答，研究模式在 Agent 层渲染引文。 |

---

## 3. 研究模式如何接入 Shed

1. **启动与资源管理**。[ShedAgent.create_research_agent()](src/shed_agent/agent.py) 注册研究提示词、`search_papers`、`PaperScopeHook` 和 `CitationRegistry`。首次有效检索才由 [ResearchBackend](src/shed_agent/research_runtime.py) 打开 `open_rag_container(read_only=True)`。`build_search_papers_runtime()` 将容器接到 `SearchPapersRuntime`，正文、文献和分块回查共用一个 PostgreSQL 仓储。连接可复用，引文表按会话隔离。显式注入的运行时或 `SHED_RESEARCH_RUNTIME_FACTORY` 优先于内置工厂。
2. **本轮检索范围**。[PaperScopeHook](src/shed_agent/paper_reference.py) 解析 `@论文`、`#专题` 和 `ReaderContext`，向主 Agent 提供当前文献、划词与范围提示。工具选库顺序为 `kb_ids`、阅读器默认库、运行时默认库。默认库依次来自 RPC 初始化参数、`settings.json` 的 `researchKbIds` 和进程变量 `SHED_RESEARCH_KB_IDS`。论文与标签筛选仍依赖工具实参。
3. **图文检索**。[search_papers](src/shed_agent/tools/search_papers.py) 默认并行召回，按配置重排，再合并证据并筛选 Top-K。返回文本证据、重排诊断和默认最多 3 张命中原图。主 Agent 可根据 `THRESHOLD_DEGRADED`、`ALL_BELOW_THRESHOLD` 等提示调整检索词。默认关闭管线内部字符串扩搜。
4. **引文渲染**。`ToolResult.meta["citations"]` 保存文献、分块和定位信息。`ToolResultHook` 将来源登记到 [CitationRegistry](src/shed_agent/citations.py)。流式和最终回答都将有效的 `[cN]` 映射为展示编号 `[1]` 等，拒绝未登记、过期或未验证的句柄。会话消息保留引文元数据，支持恢复。逐条判断原文能否支撑回答中的论断仍待实现。

---

## 4. 文献写入、模型与检索

### 4.1 导入与双存储

- [KnowledgeService.import_document()](src/shed_agent/RAG/indexing/knowledge_process.py) 接受本地 PDF、Markdown 或文件直链。托管本地原件时按知识库和 SHA-256 去重，直链先按 URL 去重。提交后由文档队列处理。
- PDF 默认使用 MinerU Cloud `vlm`，可显式切换 PyMuPDF。两路都输出 `PreparedPDFDocument`。Markdown 在本地解码。解析配置和双引擎验收见 §8.1。
- [分块与定位](src/shed_agent/RAG/indexing/chunk_models.py) 保存 `context_header`、字符区间和 `source_locators`。平铺模式连接前后正文块，父子模式绑定 `parent_chunk_id` 并在父块之间建立邻接关系。原文回查校验 `content_revision`。
- [ES 写入仓储](src/shed_agent/RAG/indexing/elasticsearch_repository.py) 实现 `save`、`batch_save` 和 `delete_by_knowledge_id_list`。[检索仓储](src/shed_agent/RAG/retrieval/elasticsearch_repository.py) 提供 BM25 与向量召回。PostgreSQL 保存文献、分块、定位和任务状态。PG 与 ES 之间没有分布式事务，写入失败时需检查补偿清理结果。
- [PostgresKnowledgeBaseRepository.get_knowledge_bases_by_ids()](src/shed_agent/RAG/post_process/post_process_repository.py) 一次查询多个知识库，跳过缺失和软删除项，重复 ID 只返回一次，结果顺序不保证与输入一致。

### 4.2 模型适配与运行时装配

[RagContainer](src/shed_agent/RAG/container.py) 已提供文档、图片、后处理与混合检索服务工厂。模型默认值以 [settings.py](src/shed_agent/RAG/settings.py) 为准。内置 Embedding 和 Rerank 服务各按一个已配置的模型 ID 提供查询与调用。

| 能力 | 实现与默认模型 | 使用条件 |
| --- | --- | --- |
| 图文向量 | [BailianEmbedder](src/shed_agent/RAG/retrieval/bailian.py) · `qwen3-vl-embedding`，默认 1024 维 | 查询、正文、图注和原图共享向量空间。同一 ES 索引维度须一致，纯关键词库无需调用 Embedding |
| 图文重排 | [BailianReranker](src/shed_agent/RAG/retrieval/bailian.py) · `qwen3-vl-rerank` | 按密钥和检索配置启用。调用失败可回退到召回候选，成功但全部被过滤时返回空证据 |
| 图注与图片观察 | [BailianCaptioner](src/shed_agent/RAG/multimodal/image_models.py) · `qwen4-35b-a3b` | 知识库 `VLMConfig` 绑定图注模型。此设置与 PDF 的 `MINERU_MODEL_VERSION=vlm` 分别控制两个步骤 |
| 图片文字识别 | [SiliconFlowOCRer](src/shed_agent/RAG/multimodal/image_models.py) · `PaddlePaddle/PaddleOCR-VL-1.5` | SmartOCR 按图片内容和策略触发，默认包括成块文字、数据图表及观察失败 |
| 摘要、派生问题与知识库画像 | [ShedPostProcessModels](src/shed_agent/RAG/post_process/post_process_models.py) 复用 `shed_llm` | Worker 用 `--chat-model ID=provider/model` 绑定。知识库配置的模型 ID 需能解析到已注册客户端 |

真实接口可分别用 [check_bailian.py](scripts/check_bailian.py) 和 [check_image_models.py](scripts/check_image_models.py) 检查。脚本会产生外部请求和模型用量。凭据只留在本地受信配置中。

### 4.3 后台任务与异步增强

独立入口 [shed-rag-worker](src/shed_agent/rag_worker.py) 提供 `run`、`drain` 和只读 `status`，嵌入式入口为 `build_rag_worker()`。可按队列选择任务、设置并发数和模型限流。研究会话关闭后，独立 Worker 继续运行。

| 队列 | 职责与完成条件 |
| --- | --- |
| `default` | 读取原件、解析、分块和索引。按图片数量派发图片任务，或直接移交后处理 |
| `multimodal` | 生成 `image_caption` 和 `image_ocr` 子块。`image_vector` 默认关闭，需同时启用向量通道、图片向量开关及支持图片的嵌入模型。最后一张图片结算后移交后处理 |
| `postprocess` | 根据知识库和单篇配置登记摘要与问题任务。无子任务时直接完成，否则进入 `finalizing` |
| `summary` | 文献摘要默认开启，成功后写入可检索摘要块。可选的知识库画像也走此队列，独立于单篇完成计数 |
| `question` | 派生问题默认关闭，启用后每批最多处理 20 个有效正文块，写入派生问题索引 |

- PostgreSQL 在同一事务内提交文献状态和下游消息。Worker 使用 `LISTEN/NOTIFY` 唤醒并定时轮询，支持租约、重试、失败归档和停机归还。交付语义为至少一次。表结构初始化、升级与排障见 [Worker 说明](docs/research_worker.md)。
- `parse_status=completed` 表示本轮任务已结算。验收时还要核对 `summary_status`、图片子块、派生问题、索引和失败任务，避免将部分增强失败计为成功。

### 4.4 检索范围与待补能力

- [RetrievalScope](src/shed_agent/RAG/retrieval/retriever.py) 仅声明 `knowledge_base_ids` 和 `knowledge_ids`。`SearchParams` 与 `RetrieveParams` 继承平铺字段，默认值分别为 `None` 和 `()`。已移除嵌套 `scope=` 和包版本过滤。ES 两路召回共用 ID 过滤，空文献列表表示不限文献，已知交集为空时须提前返回。
- 工具层校验文献归属、标签和年份，按库构造 `SearchTarget`。`scope_tag_ids` 用于追踪，底层物理 `tag_ids` 过滤仍未启用。双语检索在可用时以原语言问题预计算向量，将 `keyword_query_en` 作为 `SearchParams.query_text` 用于 BM25 和重排。
- **待开发**。全库选文需要 PostgreSQL 目录查询 `list_paper_catalogues(excluded_ids)`，按范围返回标题、元数据与摘要或开篇片段。历史引文回读需要校验当前访问范围、文献归属和分块修订号。外部学术源与正文抓取仍需接入。

---

## 5. 上下文、记忆与研究工具

### 5.1 已实现的上下文管理

- [ContextManager](src/shed_core/context.py) 保留 Append-Only 历史前缀、双水位压缩（80% 触发、60% 目标）、真实 `usage` 校准和按工具调用组截断。调整研究模式时继续保护前缀缓存，避免每轮重写历史。
- `budget_tool_results()` 已支持多模态消息。模型首次查看工具结果前保留图片，包括中途追加用户消息的情形。配置 `results_dir` 后，超长历史工具结果可将正文和图片落盘，保留轻量预览。相关回归见 [test_search_papers.py](tests/coding/test_search_papers.py)。

### 5.2 待完善的摘要与记忆

- 将 `SUMMARIZATION_PROMPT_TEMPLATE` 与 `extract_file_operations()` 抽成可注入策略。研究摘要应保留论文归属、精确数字、限定条件、否定句和未解疑问。用 `<discussed-papers>` 记录论文 ID、标题、关键页码和引文线索。
- 增加摘要失败冷却期和出处检查。通过输入指纹减少同一批内容反复请求模型，并区分文献入库生成的摘要与 Agent 对话历史压缩，两者有独立的触发条件和验收标准。
- `USER.md` 保留跨会话偏好，论文结论另存为会话或专题级结构化记忆。仅允许有可核验原文、文献 ID 和分块 ID 的结论写入。

### 5.3 研究工具与防幻觉

- [build_research_prompt()](src/shed_agent/prompt.py) 已定义检索时机、证据不足处理、学术比较与引用规则。研究模式默认关闭编码工具，由 `ShedAgent` 直接装配 `search_papers`。
- 优先补全全库目录查询、按历史引文回读、逐页原文与图片读取。后续可将这些工具与在线检索、论文导入、阅读笔记统一收进 `build_research_tools()`。当前上传入口是服务 API，研究模式的内置检索容器保持只读。
- 追问需将“第二点”和“引用 [2]”分别定位到回答条目与展示编号，按当前分支和原回答的 `metadata.citations` 回查后再登记本轮证据，并用真实主模型检查指代、数字、否定与比较方向。
- 研究模式在工具层隔离生成摘要、OCR、模型图注与网页线索至辅助材料区，先按 `50 KiB` / `2000` 行预算完整子块排版再登记引文（详见 [检索工具设计](docs/search_papers_design_note.md)）；新生成摘要不再关联首段 `parent_chunk_id`，`CitationEntry.verified` 默认关闭且反序列化仅接受显式布尔真。当前检查止于工具序列化，暂缓证据分级和逐论断审查。

---

## 6. 交互体验（Web 阅读台）与离线评测

### 6.1 Web 阅读工作台规划
现有终端入口为 `shed-tui`。计划构建 `shed_web`（FastAPI + Uvicorn），以下功能仍待开发。
- **任务持久化 + 快照式 SSE**：任务状态落库（可直接复用 PostgreSQL），内存维护带 `revision` 版本号的任务快照流，刷新页面或断线重连后无缝接续进度与已生成回答；写接口校验 `Origin` + 自定义请求头防本地 CSRF。
- **双层 PDF 原文阅读器**：后端 PyMuPDF 渲染页面 PNG + 透明字符坐标层，前端直接消费 `SourceLocator` 实现**点击 `[1]` 跳页并字符级高亮**（匹配不到绝不造假高亮）、放大阅读与**划词提问**。
- **白盒透明面板**：将 Shed 现成的 `RetrieveTracer`、`RerankDiagnostics` 与 `compute_session_usage` 渲染为可折叠的「查看检索过程」和「Token/费用明细」。
- **部署选项**：为 ES 8 + PostgreSQL 提供 `docker-compose.yml` 一键启动；若面向个人零依赖本地安装，可基于现有 `RetrieveEngine` / `SearchResultRepository` Protocol 补充一套 SQLite + FAISS/BM25 轻量本地后端。

### 6.2 离线评测与参数调优
- 构建 20~30 篇代表论文、50~100 道题的小型评测集（覆盖单篇精读、图表问答、跨篇对比、多轮追问、全库选文、无依据拒答）。
- 量化实测 Recall@5、nDCG@5、引文准确率与 Token 开销，针对文献语料真实校准 `rrf_k`（重点对比 `5 / 10 / 60`）、向量/关键词权重、Rerank 降级阈值与 MMR `λ`。

---

## 7. 分阶段实施清单

已勾选的开发项表示工作区已有实现。真实服务、真实模型和端到端验收单独列项，已有结果见 §8.2。

### Phase 1 文献入库与研究模式

- [x] PDF / Markdown 导入、章节分块、来源定位、父子块或邻块关联、原件托管、同库 SHA-256 去重与 ES 写入删除
- [x] 统一 `KnowledgeService` 与 Worker 的默认 PDF 参数，支持 MinerU Cloud `vlm` 和 PyMuPDF
- [x] 实现百炼图文 Embedding 与 Rerank 适配器、按模型 ID 查询的服务和 PG 知识库批量查询
- [x] 接入图注、OCR、可选图片向量、文献摘要、派生问题和知识库画像，提供统一 Worker
- [x] 将 `RetrievalScope` 收敛为知识库与文献 ID，支持工具层标签、年份筛选和双语检索
- [x] 用 `PluginSearchParallel`、`PluginRerank`、`PluginMerge` 和 `PluginFilterTopK` 装配多模态 `search_papers`
- [x] 完成研究提示词、CLI / RPC 研究模式和 `RagContainer` 到 `SearchPapersRuntime` 的内置工厂
- [x] 使用真实 PG、ES、PyMuPDF、BM25 和脚本化主模型验证论文检索与引文渲染
- [ ] **下一步优先做 PDF 双引擎验收**。同一篇论文分别走真实 MinerU Cloud（`vlm`）和本地 PyMuPDF，从导入、Worker 消费到 `search_papers` 返回可核验引文，按 §8.1 分别记录
- [ ] 验证真实图文模型和五队列协作，检查原图、图注、OCR、图片向量、摘要、派生问题和重排结果，覆盖失败与重试
- [ ] 实现 `list_paper_catalogues()` 和目录工具，支持全库选文与排除已读文献
- [ ] 在 `shed-tui` 使用真实主模型验证多轮追问、跨篇比较与证据不足时的回答

### Phase 2 上下文与阅读交互

- [x] 多模态历史工具结果落盘和未阅图片保护
- [x] `PaperScopeHook`、`CitationRegistry`、流式句柄校验、展示编号与会话恢复
- [ ] 文献专用对话压缩、`<discussed-papers>` 足迹与摘要失败冷却期
- [ ] 历史引文回读、修订号核验、回答论断与原文的逐条核对
- [ ] 区分 `USER.md` 偏好与只写入已核实结论的结构化阅读记忆
- [ ] FastAPI、快照式 SSE 和双栏 PDF 阅读器，支持引文跳页高亮、划词追问与用量展示

### Phase 3 学术来源与评测

- [ ] 接入 arXiv Atom API 和可选 `WEB_FETCH` 正文抓取，保留 3 秒请求间隔、HTTPS 域名白名单、50 MB 上限与 `%PDF` 校验的设计。通过 MCP 扩展 Semantic Scholar 和 Zotero
- [ ] 建立检索与引文评测集，分别报告两种 PDF 引擎的表现，实测调优 `rrf_k`、混合权重、重排阈值和 MMR `λ`

---

## 8. 已落地关键决策与开发提醒

### 8.1 PDF 解析与双引擎验收

- **架构决策**：
  - `src/shed_agent/RAG/ingest/` 以 **MinerU 云端 API v4**（`mineru_parser.py`，默认 `model_version="vlm"`）作为主力 PDF 解析器，处理复杂双栏排版、LaTeX 公式、跨行跨列 HTML 表格与图表裁剪；
  - 原有本地 **PyMuPDF** 解析引擎（`pdf_parser.py:parse_pdf_pymupdf` + `pdf_backend.py` / `pdf_links.py` / `pdf_math.py` / `image_filters.py` / `text_cleaner.py`）完整保留作为**分支开关**，用于离线环境、快速回退与本地启发式解析。
- **开关与配置优先级**：
  - 生效优先级：`PDFParseOptions(parser="mineru" | "pymupdf")` > 进程环境变量 `PDF_PARSER_BACKEND` > 项目 `.env` > 默认 `"mineru"`。
  - 配置定义见 `src/shed_agent/RAG/settings.py`（`MinerUSettings` / `PDFParserSettings` / `RagSettings.pdf_parser`），环境变量模板见 `.env.example`（`PDF_PARSER_BACKEND`、`MINERU_API_TOKEN`、`MINERU_API_BASE_URL`、`MINERU_MODEL_VERSION`）。
  - `RagContainer` 保留 `RagSettings.pdf_parser`，`KnowledgeService` 与文档 Worker 共用 [PDFParseOptions.from_settings()](src/shed_agent/RAG/ingest/models.py)。默认 `vlm`，不指定语言，不强制 OCR，启用公式和表格，每 2 秒轮询，MinerU 超时 600 秒，外层 DocReader 调用上限 1800 秒。显式单篇或知识库解析规则仍然优先。
  - Windows 当前用户环境的 `SHED_RAG_ENV_FILE` 已指向项目 `.env` 的绝对路径。Worker CLI 优先使用显式 `--env-file`，其次读取该路径，进程同名值优先。两者都未设置时 Worker 只读进程环境，直接创建 `KnowledgeService()` 仍会查找项目 `.env`。修改配置后重新创建服务或重启 Worker。详见 [Worker 配置](docs/research_worker.md#配置文件与进程环境)。
  - 研究模式的只读工厂独立执行工作区信任检查。除显式注入配置外，只读取进程环境和受信工作区根目录的 `.env`。导入端、Worker 和检索端需对齐 PG 库与 schema、ES 索引和 `LOCAL_STORAGE_BASE_DIR`。
  - **密钥安全红线**：真实 `MINERU_API_TOKEN` 仅保存在被 `.gitignore` 忽略的本地 `.env` 中，严禁写入任何受版本控制的代码或文档；配置类与选项类均对 Token 设置 `repr=False` 脱敏。
- **接口调用与契约注意事项**：
  - 流程：`POST /file-urls/batch` 申请预签名上传地址 → 对预签名 OSS 地址纯二进制 `PUT`（**切勿附带 `Authorization` 或多余 `Content-Type` 头，否则会触发 OSS 403 签名错误**）→ 轮询 `GET /extract-results/batch/{batch_id}` → 下载 `full_zip_url`。
  - 优先解析 ZIP 内的 `*_content_list.json`，缺失时回退至 `full.md`。将可用的 `0~1000` 边界框归一化为 `[0, 1]` 写入 `SourceLocator.bbox`，规范多级标题并复用 `text_cleaner.py` 的 `exclude_references` 和 `exclude_appendix` 语义。图片以 `.jpg` 或 `.png` 保存到 `local://images/<doc_key>/<name>`。下游分块器统一读取 `PreparedPDFDocument` 和 `SourceBlock`。
  - 异步差异：`parse_pdf_async` 在 `mineru` 分支走原生 `httpx.AsyncClient` 非阻塞异步 I/O，仅在 `pymupdf` 分支使用 `ProcessPoolExecutor` 隔离 MuPDF。
- **后续每轮 PDF 解析与入库测试都必须同时覆盖 MinerU 和 PyMuPDF。**
  - **真实验收**用同一份可上传的测试 PDF 跑两次。先用默认配置调用 MinerU Cloud（`vlm`），再显式指定 `parser="pymupdf"` 或 `PDF_PARSER_BACKEND=pymupdf` 调用本地 PyMuPDF。走入库流程时使用两个独立的测试知识库，避免同库文件去重跳过第二次解析。
  - **逐路核验** `metadata["parser"]` 分别为 `mineru` 和 `pymupdf`，并确认 MinerU 的 `metadata["mineru_model_version"]` 为 `vlm`。分别检查正文、页码、来源坐标和分块入库结果。记录每个引擎的通过、失败或跳过原因。任一路未实跑或未通过，双引擎验收仍为未完成。
  - **离线回归**同时运行 `tests/rag/test_mineru_parser.py` 和 `tests/rag/test_pdf_parser.py`。前者通过 `httpx.MockTransport` 模拟云端响应，后者实际调用本地 PyMuPDF。新增单测应显式控制后端并隔离云端请求，避免本地 `.env` 意外触发上传。Mock 通过仅计入离线回归。

### 8.2 已有验收记录与复测入口

| 已有记录 | 覆盖范围 | 后续使用时的限制 |
| --- | --- | --- |
| MinerU 解析 | 本机 `PaperTest/mineru_review/summary.json` 记录了 Attention Is All You Need（15 页、114 个来源块、2 张图）和 ResNet（12 页、121 个来源块、12 张图） | 两篇的 `mineru_model_version` 均为 `vlm`。`mineru_backend=hybrid` 来自返回的版面元数据。两者含义不同 |
| PyMuPDF 抽样 | 本机 `PaperTest/pdfparser-sample-2026-12-09-b8dbbadc/README.md` 记录了 5 篇单栏和 5 篇双栏，共 302 页、83 张图 | 当时开启了内嵌图提取与矢量图渲染。抽样结果仅覆盖解析和图片导出 |
| 真实双存储与引文 | [论文检索回归](tests/rag/test_research_runtime.py) 使用 PyMuPDF、真实 PG 和 ES、BM25 及脚本化主模型，跨两个会话检查第 8 页表 2 和引文编号 | 未覆盖真实主模型自主追问、向量召回和云端多模态增强 |
| 统一解析配置后的回归 | RAG、研究模式、RPC 和相关客户端用例合计 **1736 通过、36 跳过、0 失败**。另在项目目录外验证了服务和 Worker 的请求参数一致，Worker 可省略 `--env-file` | 该轮跳过 31 项 PG 和 5 项 ES 集成测试。子进程验证使用服务替身，未重新向云端上传 PDF |

**下一轮对照样本**建议使用 `PaperTest/single_arXiv_1706_03762_Attention_Is_All_You_Need.pdf`。沿用已有测试问题，核对第 8 页表 2 中英德翻译的 Transformer base 与 big 的 BLEU 分数（27.3、28.4）。每个引擎分别记录知识库与文献 ID、实际解析器、关键原文、命中页码、引文编号、任务状态和失败原因。

**复测时注意解析规则的优先级**。`test_live_keyword_pdf_rpc_with_isolated_pg_and_es` 在知识库内显式指定 `pymupdf`，并关闭向量、摘要和多模态增强。仅切换环境变量仍会走 PyMuPDF。MinerU 对照组应使用独立知识库，移除该覆盖规则并加载已配置的 `RagSettings`，核对上传请求和返回元数据。

**本机与测试环境**

- 专用测试环境需提供 `RAG_TEST_POSTGRES_DSN` 和 `RAG_TEST_ELASTICSEARCH_ADDR`，按 [Worker 联调说明](docs/research_worker.md#postgresql-与-elasticsearch-8-联调) 运行。测试使用隔离的 PG schema 与 ES 索引。五队列交接用例见 [test_rag_worker.py](tests/rag/test_rag_worker.py)，其中图文模型使用测试替身。
- `PaperTest/` 是本地样本目录，未纳入版本控制。运行实测前需先检查样本是否存在；记录结果时区分真实 API、模拟接口和跳过项，避免把一次局部通过当成完整验收。
