# 文献转换基础层、高精度来源定位与自适应分块引擎设计文档

本文档记录 Shed 多模态文献 RAG 上游处理链路的核心设计，覆盖 `src/shed_agent/RAG/ingest/`（文档转换、内联图片事务转存与源码定位索引）和 `src/shed_agent/RAG/chunker/`（文档结构画像、三层自适应切分与父子双层索引构建）两个基础子包。

---

## 1. 总体数据流与职责边界

上游处理链的目标是将原始学术论文（双栏 PDF、Markdown 或文件直链）无损转换为**结构完整、图表独立托管、每个分块均可溯源至原件页码与归一化坐标**的标准化分块集合：

```mermaid
flowchart LR
    RAW["原件输入<br/>PDF / Markdown / 直链"] --> CFG["配置合并<br/>KnowledgeBase + Overrides<br/>-> EffectiveProcessConfig"]
    CFG --> READER["统一阅读器 DocReader<br/>PDFDocReader (MinerU / PyMuPDF)<br/>MarkdownDocReader (本地解码)"]
    READER -->|"ReadResult<br/>(markdown + image_refs + source_blocks)"| IMG["图片解析与事务落盘<br/>ImageResolver + LocalFileService<br/>(去代码字面量 / 过滤图标 / 5s 回滚)"]
    IMG -->|"ResolvedDocument<br/>(final_md + images + SourceIndex)"| PROF["文档画像与策略路由<br/>profile_document -> select_strategy"]
    PROF --> SPLIT["三级自适应分块器<br/>Tier1 HEADING / Tier2 HEURISTIC / Tier3 LEGACY<br/>+ validate_chunks 自动降级"]
    SPLIT -->|"Chunk / ParentChildResult"| LOC["引文坐标投影<br/>assign_chunk_locators<br/>-> SourceLocators (page, bbox, quote)"]
```

两个子包之间坚持松耦合：
- `ingest` 专注于**原件读入、版面清洗、图片托管与源码坐标追踪**，产出标准 `ReadResult` 与 `ResolvedDocument`；
- `chunker` 是纯文本结构切分引擎，不耦合数据库、网络或 PDF 驱动，支持通过 `use_splitter_backend()` 注入自定义切分后端。

---

## 2. 文献转换基础层（`RAG/ingest/`）

### 2.1 统一阅读器与配置覆盖体系

1. **统一异步协议 `DocReader`**（[`doc_reader.py`](../src/shed_agent/RAG/ingest/doc_reader.py)、[`document_source.py`](../src/shed_agent/RAG/ingest/document_source.py)）：
   - `PDFDocReader` 衔接 MinerU Cloud v4（主力，默认 `vlm` 模型）与本地 PyMuPDF 分支开关，通过 `PDFParseOptions.from_settings(PDFParserSettings)` 统一解析默认参数；
   - `MarkdownDocReader` 在本地执行 UTF-8 安全解码并构建行级 `SourceBlock`，不发起云端调用；
   - `LocalFileService` 通过 `RAG.common.local_paths.normalized_path` 剥离 Windows `\\?\` 扩展前缀，执行防路径穿越校验与 `filelock` 并发安全写入。
2. **字段级配置合并与不可变任务快照**（[`knowledge_process_config.py`](../src/shed_agent/RAG/ingest/knowledge_process_config.py)、[`knowledge_process.py`](../src/shed_agent/RAG/ingest/knowledge_process.py)）：
   - 知识库级 `KnowledgeBase` 聚合 `ChunkingConfig`（分块大小/重叠/分隔符/父子块/解析路由规则）、`VLMConfig`、`QuestionGenerationConfig`、`ImageProcessingConfig`；
   - 单篇上传的 `KnowledgeProcessOverrides` 通过 `resolve_process_config()` 执行字段级覆盖合并，生成不可变 `EffectiveProcessConfig` 并固化至 `DocumentProcessPayload`；
   - 转换服务 `KnowledgeService.convert()` 校验原件存在性、解析状态与原件哈希，明确区分可重试异常（网络/限流/远端故障抛出 `DocReaderError`）与不可重试拒绝（损坏/加密/空 PDF 标记失败并返回 `None`）。
3. **环境变量配置发现**（[`settings.py`](../src/shed_agent/RAG/settings.py)）：
   - 新增 `SHED_RAG_ENV_FILE`（必须为绝对路径）与 `discover_dotenv_file()`，严格遵守 `显式 --env-file / 进程环境 > SHED_RAG_ENV_FILE > 项目 .env > 默认值`，同时在显式传入 `environ` 时禁用隐式扫描，保证离线测试与只读宿主隔离。

### 2.2 内联图片解析、代码边界保护与事务回滚

[`ImageResolver`](../src/shed_agent/RAG/ingest/image_resolver.py) 与 [`markdown_image_scanner.py`](../src/shed_agent/RAG/ingest/markdown_image_scanner.py)、[`inline_images.py`](../src/shed_agent/RAG/ingest/inline_images.py)、[`inline_payloads.py`](../src/shed_agent/RAG/ingest/inline_payloads.py)、[`image_validation.py`](../src/shed_agent/RAG/ingest/image_validation.py) 共同解决 Markdown/PDF 内嵌图片的安全落盘与边界防护：

- **线性时间代码与 HTML 边界屏蔽**：按物理行状态机屏蔽围栏代码块（` ``` ` / `~~~`）、缩进代码块、行内反引号以及 `<pre>`/`<code>`/`<script>`/`<style>` 等嵌套 HTML 原始块，避免重复围栏或异名闭标签导致正则平方级回溯，防止代码示例中的示例图片被误解析或转存。
- **四阶段有序解析与配额防护**：
  1. 解包链接套图（`[![alt](img)](link)`）；
  2. 依次处理 Markdown data URI、HTML `<img>` data URI、裸 data URI、裸 `base64,` 与解析器产出的 `ImageRef` 附件；
  3. 严格执行安全预算：单张 ≤ 10 MiB、单篇 ≤ 1,000 张且累计 ≤ 100 MiB、光栅图 ≤ 16,777,216 像素、GIF ≤ 256 帧且累计 ≤ 33,554,432 像素；小图标（两轴均 < 64 px 或无法解码且 ≤ 512 B）直接剔除，每类内联语法仅前 30 张进入下游多模态理解（超出者设置 `skip_multimodal=True`）；
  4. 复用 MinerU 已保存的 `local://images/` 图表及其页码和图注，新提取图片写入 `local://exports/`。
- **残留守卫与 5 秒异常回滚**：完成全部解析后执行 `has_unresolved_inline_image()` 兜底校验，拦截残留 Base64 进入分块器（抛出 `UnresolvedInlineImageError`）；任何解析异常、磁盘写入失败或协程取消均触发 `INLINE_IMAGE_ROLLBACK_TIMEOUT=5` 秒的原子回滚，仅删除本轮新建文件，避免产生孤立垃圾资产。

### 2.3 高精度来源定位索引与改写重映射

[`source_locator.py`](../src/shed_agent/RAG/ingest/source_locator.py)、[`source_remap.py`](../src/shed_agent/RAG/ingest/source_remap.py)、[`source_index.py`](../src/shed_agent/RAG/ingest/source_index.py) 与 [`source_wire.py`](../src/shed_agent/RAG/ingest/source_wire.py) 构成字符级引文溯源底座：

- **解析端块坐标提取**：PDF 解析器（MinerU `*_content_list.json` 0~1000 坐标归一化及 PyMuPDF 视觉行几何聚类）产出有序 `SourceBlock(start, end, locator)`，记录页码、归一化 `[x0, y0, x1, y1]` `bbox` 与段落归属。
- **改写同步重映射**：当内联图片替换或表格归一化产生一组 `TextEdit` 时，`rewrite_markdown()` 与 `remap_source_blocks()` / `remap_blocks_by_lines()` 同步调整每个 `SourceBlock` 的 Unicode 码点区间与图片出现偏移，确保改写后定位不漂移。
- **O(log N) 区间查询与 `partial` 降级标记**：`SourceIndex` 预计算前缀最大右端点 `_max_end`，以二分查找定位区间 `[start, end)` 覆盖的所有 `SourceBlock`，折叠同页相邻定位器并生成剥离标记的纯文本 `quote`；若区间内存在未被任何 `SourceBlock` 覆盖的有效正文间隙，统一标注 `partial=True`，绝不伪造全覆盖高亮。
- **分块投影**：`assign_chunk_locators()` 将每个分块的 `(start_at, end_at)` 投影至 `CitationSource.source_locators`，供下游落库 PostgreSQL 与前端点击 `[1]` 跳页高亮。

---

## 3. 自适应分块引擎（`RAG/chunker/`）

### 3.1 文档结构画像与三级策略回退链

[`profiler.py`](../src/shed_agent/RAG/chunker/profiler.py) 通过单次线性扫描（使用 `MarkdownFence` 跳过代码块内伪标题）构建 `DocProfile`，提取 ATX 标题密度与主层级（`dominant_heading_level`）、编号小节、中英文章节词、视觉分隔线、换页符、表格/代码占比及前 4 KiB UTF-8 语种检测（`LANG_CHINESE` / `LANG_ENGLISH` / `LANG_MIXED`）。

[`strategy.py`](../src/shed_agent/RAG/chunker/strategy.py) 依据画像构建有序回退链并依次执行“切分 → Token 预算约束 → 质量校验”：

1. **Tier 1 — `HEADING`（[`heading_splitter.py`](../src/shed_agent/RAG/chunker/heading_splitter.py) + [`heading_hierarchy.py`](../src/shed_agent/RAG/chunker/heading_hierarchy.py)）**：
   - 按文档主 ATX 标题层级切分，维护多级章节栈生成 `SectionBreadcrumb`（写入 `Chunk.context_header`），使每个检索分块自带完整学术章节路径（如 `3 Method > 3.2 Attention`）。
2. **Tier 2 — `HEURISTIC`（[`heuristic_splitter.py`](../src/shed_agent/RAG/chunker/heuristic_splitter.py)）**：
   - 当论文缺少规范 ATX 标题时，扫描换页符、编号小节、中英文章节词、全大写短标题与视觉分隔线，按优先级去重并过滤落在保护区间内部的边界，采用贪心装箱与二分重叠对齐（`apply_overlap_aligned`）；超长单块回退至 Tier 3。
3. **Tier 3 — `LEGACY / RECURSIVE`（[`splitter.py`](../src/shed_agent/RAG/chunker/splitter.py) + [`units.py`](../src/shed_agent/RAG/chunker/units.py) + [`overlap.py`](../src/shed_agent/RAG/chunker/overlap.py) + [`header_tracker.py`](../src/shed_agent/RAG/chunker/header_tracker.py)）**：
   - 识别受保护原子区间（`protected_spans`：代码块、LaTeX 块级公式、Markdown 表格、链接/图片），确保公式与代码不被腰斩；
   - 按中英语句子与段落分隔符优先级递归切分，内置 `header_tracker` 在超长 Markdown 表格跨块拆分时自动续接表头行，保证每个表格分块独立可读；
   - 基于 [`budget.py`](../src/shed_agent/RAG/chunker/budget.py) 与 [`tokens.py`](../src/shed_agent/RAG/chunker/tokens.py) 强制执行嵌入模型 `token_limit` 字符预算，防止中文/代码混排撑爆 Embedding 上下文。
4. **质量门禁与降级（[`validator.py`](../src/shed_agent/RAG/chunker/validator.py)）**：
   - 校验每层产出的块数、覆盖率、巨块比例与碎片率；不达标时记录 `TierRejection(tier, reason)` 到 `Diagnostics` 并自动回退至下一层，最终保证 `LEGACY` 兜底成功。

### 3.2 父子双层索引（Parent-Child Chunking）

`split_parent_child()` / `derive_parent_child_configs()` 为学术论文精读提供双粒度检索结构：
- **父块（默认 4096 字符）**：承载完整的方法推导、公式上下文或实验对比段落，仅用于命中后的上下文回查与合并，不受 Embedding `token_limit` 截断；
- **子块（默认 384 字符，20% 重叠）**：在每个父块内部独立画像切分并受 `token_limit` 约束，直接送入向量与 BM25 索引以提升细粒度语义匹配精度；
- **面包屑智能衔接（`merge_breadcrumbs`）**：避免父块与子块拼接时重复出现相同章节路径前缀。

---

## 4. 验证与回归覆盖

| 测试文件 | 核心覆盖内容 |
| :--- | :--- |
| `RAG/tests/test_chunker_profiler.py` & `test_chunker_strategy.py` & `test_chunker_orchestration.py` | 文档画像、中英语种检测、Tier 1/2/3 自动路由与质量校验降级、父子块派生与诊断快照 |
| `RAG/tests/test_chunker_heading_splitter.py` & `test_chunker_heuristic_splitter.py` & `test_chunker_splitters.py` | ATX 面包屑、启发式装箱与保护区间过滤、UTF-8 坐标转换、长表表头续接与 Token 预算强制约束 |
| `RAG/tests/test_ingest_source_locators.py` | PDF 视觉行定位、文本改写后 `SourceBlock` 重映射、`partial` 间隙标记与分块引文投影 |
| `RAG/tests/test_image_resolver.py` & `test_document_source.py` | 四类内联图片落盘、嵌套 HTML/围栏代码边界防平方级回溯、配额与图标过滤、5 秒异常回滚与 Windows 路径规范化 |
| `RAG/tests/test_knowledge_process.py` & `test_knowledge_process_config.py` | 字段级覆盖合并、MinerU/PyMuPDF 引擎路由、`DocReader` 重试与原件校验 |
| `tests/rag/test_doc_reader.py` & `test_mineru_parser.py` & `test_pdf_parser.py` | MinerU 云端 API v4 离线全流程、PyMuPDF 本地解析与 `SHED_RAG_ENV_FILE` 优先级隔离 |
