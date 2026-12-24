# 文献双存储入库索引、SmartOCR 多模态理解与异步后处理设计文档

本文档阐述 Shed 多模态文献 RAG 写入侧的核心架构，覆盖 `src/shed_agent/RAG/indexing/`（端到端入库与 PG+ES 双存储索引）、`src/shed_agent/RAG/multimodal/`（自适应 SmartOCR 图表理解与双通道子块索引）及 `src/shed_agent/RAG/post_process/`（文献摘要、派生问题与知识库画像增强）三大异步协同子包。

---

## 1. 三阶段异步写入状态机与事务边界

为兼顾“正文导入后尽快可检索”与“重负载图表/LLM 增强离线可靠完成”，系统基于 PostgreSQL 事务性发件箱（`rag_tasks`）将单篇文献的生命周期切分为三阶段状态机，并借助 `parse_attempt`（解析代次）严格隔离重解析与迟到消息：

```mermaid
stateDiagram-v2
    [*] --> pending : import_document()<br/>托管原件 + 同库 SHA-256 去重 + 入队 document:process
    pending --> processing : CAS 认领 parse_attempt<br/>解析 -> 表格归一化 -> 图片落盘 -> 分块 -> PG 替换 + ES 写入
    processing --> completed : 无待处理图片且无后处理子任务
    processing --> processing : 原子登记 rag_multimodal_pending<br/>并扇出 N 条 image:multimodal 任务
    processing --> finalizing : 全部图片屏障归零 -> knowledge:post_process<br/>原子登记 rag_post_process_slots + 派发摘要/问题批次
    finalizing --> completed : 最后一个后处理槽位归零<br/>（异步触发防抖 kb:profile 画像刷新）
    pending --> failed : 永久拒绝 / 预检失败 / 重试耗尽
    processing --> failed : 索引不可重试失败 / 重试耗尽
```

### 三大子包采用 PEP 562 延迟导出消除导入环

`indexing`、`multimodal` 与 `post_process` 的 `__init__.py` 均通过 `__getattr__` 实现按需延迟加载，在保证清晰领域职责划分的同时避免子包初始化阶段的循环依赖。

---

## 2. 文献端到端入库与双存储索引（`RAG/indexing/`）

### 2.1 数据库 Schema 与事务发件箱（`chunk_schema.sql`）

[`src/shed_agent/RAG/chunk_schema.sql`](../src/shed_agent/RAG/chunk_schema.sql)（通过幂等函数 `install_chunk_schema()` 应用）在既有检索元表之上扩展以下核心数据结构：

| 表/扩展字段 | 职责与一致性不变量 |
| :--- | :--- |
| `knowledges` 扩展列 | 新增 `summary_status`、`pending_subtasks_count`、`profile`、`parse_attempt`、`document_dispatched_attempt` 与同库文件哈希唯一去重索引 `idx_knowledges_import_hash`。 |
| `rag_document_images` | 按 `(knowledge_id, image_index)` 持久化全部解析图片（含超出多模态配额的图片）的 `serving_url`、`mime_type` 与 `source_locators`。 |
| `rag_knowledge_bases` | 持久化知识库配置快照（排除 VLM `api_key`）、`generated_profile` 及软删除字段 `deleted_at`；批量查询一次 SQL 返回未删除库。 |
| `rag_tasks` | 五队列共享事务发件箱（`default` / `multimodal` / `postprocess` / `summary` / `question`），含 `lease_id`、`available_at`、`retry_count`、`dedup_key`、`failure` 及 `shed_rag_task_ready` `NOTIFY` 触发器。 |
| `rag_multimodal_pending` | 按 `knowledge_id` 维护多模态图片批次计数（`counter_batch`、`pending`、`completed_images[]`），保障最后一张图片结算时原子投递 `knowledge:post_process`。 |
| `rag_post_process_slots` | 按 `(knowledge_id, attempt, slot)` 追踪摘要与每个派生问题批次槽位，防止重复投递误扣其他批次名额。 |

### 2.2 端到端编排与故障回滚（`knowledge_process.py`）

[`KnowledgeService`](../src/shed_agent/RAG/indexing/knowledge_process.py) 继承 `ingest` 的转换基类并补齐持久化入库闭环：

1. **事务性导入与安全下载**（[`document_sources.py`](../src/shed_agent/RAG/indexing/document_sources.py)、[`document_repository.py`](../src/shed_agent/RAG/indexing/document_repository.py)）：
   - 本地 PDF/Markdown 复制至托管目录并按 `(knowledge_base_id, file_hash)` 去重；文件直链先按 URL 去重，采用 SSRF 防护与域名/大小限制（≤ 10 MiB，超时 60 秒）校验下载；
   - 文档内远程图片经安全下载器转存本地（Markdown 与 HTML 各最多成功 30 张，单张 ≤ 10 MiB，超时 15 秒）。
2. **表格归一化与坐标保持**（[`document_normalization.py`](../src/shed_agent/RAG/indexing/document_normalization.py)）：
   - 将简单 HTML 表格规范为 Markdown 表格，含跨行/跨列合并单元格的复杂表格保留结构化 HTML，并通过 `remap_source_blocks` 同步更新源码定位区间。
3. **预检前置与纯关键词解耦**（[`chunk_index.py`](../src/shed_agent/RAG/indexing/chunk_index.py)）：
   - 仅当知识库启用向量通道（`kb.vector_enabled=True`）时解析 `EmbeddingModelService`；纯关键词入库全程传入 `embedder=None`，清理索引维度为 `0`，完全不要求 Embedding 密钥；
   - 若向量模型实现 `EmbeddingPreflight` 协议，在替换任何旧分块或清理旧索引前逐窗口校验整篇实际索引文本，发现缺失密钥或超长输入直接失败并保留旧数据，不浪费模型额度也不退避重试。
4. **PG 原子替换 + ES 8 幂等写入与补偿回滚**（[`chunk_repository.py`](../src/shed_agent/RAG/indexing/chunk_repository.py)、[`elasticsearch_repository.py`](../src/shed_agent/RAG/indexing/elasticsearch_repository.py)）：
   - PostgreSQL 在单事务中按 500 条分批替换分块并校验 `parse_attempt` 未过期；
   - ES 8 写入端扩展 `save` / `batch_save` / `delete_by_knowledge_id_list` / `delete_by_chunk_id_list`，以 `source_id` 作为文档 `_id` 保证重投幂等，首次向量写入前校验维度映射一致性；
   - 因 PG 与 ES 无分布式事务，索引失败或协程取消时在 10 秒超时内回滚本轮分块与已写部分索引；成功则通过 `finalize_and_dispatch()` 在单个 PG 事务内原子提交文献状态、图片归属、批次计数与下游任务。

---

## 3. 自适应 SmartOCR 与多模态消费（`RAG/multimodal/`）

学术论文包含大量架构图、实验曲线与扫描表格，对每张图无差别调用重型 OCR 既昂贵又易产生乱码。[`SmartOCRPipeline`](../src/shed_agent/RAG/multimodal/image_pipeline_smartocr.py) 与 [`ImageMultimodalService`](../src/shed_agent/RAG/multimodal/image_multimodal.py) 采用五步自适应管线：

```mermaid
flowchart LR
    IMG["local:// 原图字节"] --> OBS["1. 视觉属性观察 + 图注<br/>Captioner.observe (attrs/2)"]
    OBS --> DEC["2. 规则引擎决策<br/>decide_ocr(attrs, image_actions, ocr_on_unobserved)"]
    DEC -->|"无需 OCR"| STORE["落库 image_caption 子块"]
    DEC -->|"触发 OCR"| PREP["3. 可选几何纠偏<br/>preprocess_mode=auto/always (≤60s)"]
    PREP --> OCR["4. 专用 VLM OCR<br/>OCRer.ocr (普通 / 扫描页提示词)"]
    OCR --> SAN["5. 幻觉清洗与质检<br/>validate_ocr_text (拦截重复循环/乱码)"]
    SAN --> IDX["落库 image_caption / image_ocr 子块<br/>+ 可选原图 image_vector 索引"]
```

### 关键工程保障

1. **一次观察兼具属性判断与图注**（[`image_attrs.py`](../src/shed_agent/RAG/multimodal/image_attrs.py)）：单次 VLM 调用按 `attrs/2` 注册表输出结构化属性（`contain.text`、`contain.data_visual` 及按需 `layout.margin` / `layout.upright`）和 1~2 句语义图注；仅在命中规则或属性缺失（`ocr_on_unobserved=True`）时调用 OCR，且纠偏副本只用于 OCR，原图字节仍用于 SHA-256 和 `image_vector`。
2. **反幻觉输出清洗**（[`ocr_sanitizer.py`](../src/shed_agent/RAG/multimodal/ocr_sanitizer.py)）：在工作线程执行 `validate_ocr_text()`，过滤截断输出、空白无意义符号及 VLM 退化产生的长序列重复循环幻觉。
3. **长任务续租、代次隔离与故障分类**（[`image_multimodal.py`](../src/shed_agent/RAG/multimodal/image_multimodal.py)、[`image_task_errors.py`](../src/shed_agent/RAG/multimodal/image_task_errors.py)）：
   - 消费者在 `timeout_seconds <= 0` 或长任务期间每 10 分钟续租（租期 30 分钟 + 30 秒），取消时限时 10 秒原次数归还租约；
   - 严格核对 `attempt == knowledge.parse_attempt`，忽略旧代次任务；
   - 脱敏分类模型异常（拦截 Bearer/Basic/`sk-`/`pk-` 令牌）：HTTP 4xx（除 408/429 外）判定为永久失败（`SkipImageRetry`），超时/限流/5xx 按 5s/10s/15s 退避重试；
   - 同批次重投复用确定性子块 ID 与 ES `_id`，杜绝重复索引；无论成功、取消还是永久失败，均通过 `check_and_finalize_all_images` 按 `(knowledge_id, counter_batch, image_index)` 幂等扣减批次屏障，并在 PostgreSQL 路径中对计数器异常抛回重试，防止绕过屏障提前生成摘要。

---

## 4. 文献异步后处理增强与共享知识库仓储（`RAG/post_process/`）

图片批次全部结算（或无图片任务）后，由 `knowledge:post_process` 驱动 [`KnowledgePostProcessService`](../src/shed_agent/RAG/post_process/knowledge_post_process.py) 完成衍生语义索引并收敛文献至 `completed`：

1. **子任务规划与事务槽位管理**（[`post_process_models.py`](../src/shed_agent/RAG/post_process/post_process_models.py)、[`post_process_repository.py`](../src/shed_agent/RAG/post_process/post_process_repository.py)）：
   - 摘要默认开启（可由单篇覆盖关闭），每篇占 1 个槽位；
   - 派生问题默认关闭，开启且存在启用索引通道时，按每批最多 `QUESTION_GEN_CHUNK_BATCH_SIZE=20` 个有效正文块切批，每批占 1 个槽位；
   - 无子任务时直接标记 `completed`；否则在单事务中调用 `set_finalizing()` 写入 `rag_post_process_slots` 并派发各队列任务，每个槽位结算后以 `release_subtask_slot()` 原子递减，归零时推进至 `completed`。
2. **摘要与派生问题生成**（[`post_process_content.py`](../src/shed_agent/RAG/post_process/post_process_content.py)、[`post_process_generation.py`](../src/shed_agent/RAG/post_process/post_process_generation.py)）：
   - 去重叠重建正文并富化图表描述，长文按头中尾三段抽样（默认 8192 字符输入、1024 Token 输出预算）；
   - 摘要成功写入 `summary` 块并索引至知识库绑定引擎；重试耗尽时将首个正文块前 500 字符作为兜底展示且不伪造可检索摘要块；
   - 派生问题消费时按 ID 回查正文、前后邻块与关联图表信息，生成问题写入 `DocumentChunkMetadata.generated_questions` 并刷新 ES 派生问题索引，纯关键词库同样跳过 Embedding。
3. **防抖知识库统计画像**（[`knowledgebase_profile.py`](../src/shed_agent/RAG/post_process/knowledgebase_profile.py)、[`generate_kb_description.yaml`](../src/shed_agent/RAG/post_process/generate_kb_description.yaml)）：
   - 按知识库与 30 秒时间窗去重触发 `kb:profile` 任务（独立于单篇完成计数），仅汇总文献标题、类型、已有画像与标签/目录统计，绝不向模型发送全量正文。
4. **跨入库/检索共享知识库目录**（`PostgresKnowledgeBaseRepository`）：
   - 统一兼容扁平配置与 `indexing_strategy` 嵌套开关，单次 `ANY($1::varchar[])` 批量查询并自动过滤已软删除记录（对已软删除库写入显式抛出 `KnowledgeBaseNotFoundError`），且序列化持久化时始终排除 `vlm_config.api_key`。

---

## 5. 验证与回归覆盖

| 测试文件 | 核心验证内容 |
| :--- | :--- |
| `RAG/tests/test_process_chunks.py` | 窗口化批量索引、纯关键词免模型写入与回滚、ES 映射预检、PG 原子替换与解析代次隔离、中断取消清理 |
| `RAG/tests/test_process_document.py` | `import_document` 托管去重、HTML 表格归一化、远程图片转存与上限、PG 事务性下游发件箱 |
| `RAG/tests/test_image_pipeline_smartocr.py` | 属性观察与图注解析、OCR 决策矩阵、纠偏预处理超时回退、重复循环幻觉拦截 |
| `RAG/tests/test_image_multimodal.py` & `test_image_task_handler.py` | 图片消费续租与取消归还、重投幂等子块 ID、永久/瞬态错误分类脱敏、批次屏障原子收尾与 PG 计数器失败重试 |
| `RAG/tests/test_knowledge_post_process.py` | 子任务分批规划、事务槽位回收、摘要与派生问题生成索引、30 秒防抖知识库画像刷新 |
| `RAG/tests/test_postgres_knowledge_base_repository.py` | 单次批量加载、软删除保护、新旧通道配置解码、检索与容器默认仓储集成 |
