# RAG 检索核模块化重构与学术检索范围设计文档

本文档阐述 Shed 文献阅读管理助手对 `src/shed_agent/RAG/` 检索核进行的子包分层收口、`RetrievalScope` 学术域收敛以及多阶段检索流水线边界修复的架构设计。

---

## 1. 改造背景与目标

在早期原型阶段，混合召回、ES 8 存储适配、多模态重排与会话 QA 编排等 20 余个模块平铺于 `src/shed_agent/RAG/` 根目录，同时 `RetrievalScope` 仍保留面向依赖包迁移场景的 `package / from_version / to_version / doc_types` 与 PEP 440 聚合过滤逻辑，引发以下问题：

1. **包边界模糊**：检索底座、QA 编排、入库与跨包工具混在同一命名空间，后续扩展分块、入库索引、多模态和后台 Worker 时容易产生导入环。
2. **领域契约错配**：学术文献检索以“知识库 + 文献 ID + 工具层元数据筛选”为主，底层 ES 的包版本 `composite` 聚合既增加额外往返，又强制引入 `packaging` 直接依赖。
3. **阶段状态边界隐患**：流水线在合并、Top-K 与进度上报阶段使用 Python 真值判断（`or`），当重排或合并阶段合法过滤出空列表 `[]` 时，可能错误回退到未过滤的原始召回结果 `search_result`。
4. **纯关键词知识库误触发向量校验**：混合召回与共享查询向量锚点选择未区分显式关闭 `vector_enabled` 的知识库，导致纯关键词库仍尝试解析已废弃的 `embedding_model_id`。

本次重构围绕四个目标展开：建立清晰的检索子包分层、收敛 `RetrievalScope` 公共基类、修复空结果与通道开关边界、统一生产级中文文档与注释规范。

---

## 2. 子包分层架构与依赖关系

重构后，检索核按“无状态基础原语 → 领域契约 → 纯检索引擎 → 事件编排流水线”的单向依赖收口为四个清晰子包，顶层 `src/shed_agent/RAG/__init__.py` 维持对外稳定聚合导出：

```mermaid
flowchart TB
    COMMON["RAG.common<br/>HTML_IMAGE_SRC / normalized_path"]
    TYPE["RAG.type (兼容层 RAG.types)<br/>ChatManage / EventType / PipelineRequest<br/>QARequest / RerankOptions / RerankDiagnostics"]
    RET["RAG.retrieval<br/>RetrievalScope / SearchParams / RetrieveParams<br/>ElasticsearchRetrieveRepository / PostgresSearchResultRepository<br/>HybridSearchRecall / HybridSearchService / Rerank / ImageEvidence"]
    PIPE["RAG.chat_pipeline<br/>EventManager / StagePlugin / PluginSearch / PluginSearchParallel<br/>PluginRerank / PluginMerge / PluginFilterTopK / KnowledgeQAService"]
    HOST["RAG.container &amp; tools.search_papers<br/>RagContainer / open_rag_container / SearchPapersRuntime"]

    COMMON --> RET
    TYPE --> RET
    RET --> PIPE
    TYPE --> PIPE
    RET --> HOST
    PIPE --> HOST
```

### 各子包职责说明

| 子包 | 核心模块 | 核心职责 |
| :--- | :--- | :--- |
| `RAG/common/` | `image_markup.py`、`local_paths.py` | 收口入库与检索共用的 HTML `<img>` 正则（ASCII 边界语义）及 Windows 扩展长度路径前缀（`\\?\`、`\\?\UNC\`）剥离工具，消除越界路径校验误判。 |
| `RAG/type/` | `chatmanage.py`、`intent.py`、`qa.py`、`rerank.py` | 统一承载流水线事件类型、查询意图、状态快照（含 `effective_results`）、问答请求与重排诊断模型；`RAG/types/` 作为只读垫片包保持向后兼容。 |
| `RAG/retrieval/` | `retriever.py`、`search.py`、`elasticsearch_repository.py`、`hybrid_search.py`、`hybrid_search_service.py`、`knowledgebase_search_*.py`、`image_evidence.py`、`postgres_search_result_repository.py` | 收口全部纯检索与多模态重排原语：单/多库存储分组、并发扇出、向量/BM25/图像三路召回、加权归一化 RRF、三级阈值降级、MMR 去重与 PostgreSQL 权威回查。 |
| `RAG/chat_pipeline/` | `events.py`、`plugins.py`、`search.py`、`rerank.py`、`merge*.py`、`filter_top_k.py`、`citation_sources.py`、`qa_*.py`、`session_knowledge_qa.py` | 归并事件驱动插件编排与单轮 QA 旁路服务，通过 `EventManager` 串联召回、重排、父邻块去重叠合并与 Top-K 预算控制。 |

---

## 3. `RetrievalScope` 学术域收敛设计

历史备选讨论记录于 [`retrieval_scope.md`](retrieval_scope.md) 与 [`remove_retrieval_scope.md`](remove_retrieval_scope.md)。最终落地的现行方案采用**极简平铺基类**设计，兼顾接口表达力与零额外网络开销：

### 3.1 平铺继承契约

在 [`src/shed_agent/RAG/retrieval/retriever.py`](../src/shed_agent/RAG/retrieval/retriever.py) 中定义不可变基类 `RetrievalScope`：

- 仅声明两个字段：`knowledge_base_ids` 与 `knowledge_ids`。
- 业务层 [`SearchParams`](../src/shed_agent/RAG/retrieval/search.py)（及子类 `ImageSearchParams`）继承 `RetrievalScope`，默认值保持 `None`（区分“未传”与“显式空元组”）。
- 存储层 [`RetrieveParams`](../src/shed_agent/RAG/retrieval/retriever.py) 继承 `RetrievalScope`，默认值覆写为空元组 `()`，便于各检索通道直接迭代。
- 移除嵌套的 `scope=` 参数及 `package / from_version / to_version / doc_types` 字段，传入旧关键字参数立即触发 `TypeError`，不提供静默忽略的兼容层。

### 3.2 前置过滤与短路语义

1. **ES 公共前置过滤同步化**：[`ElasticsearchRetrieveRepository._get_base_conditions`](../src/shed_agent/RAG/retrieval/elasticsearch_repository.py) 移除 `_versions_in_range()` 异步分页聚合与 `_scope_field()`，转为纯同步构造 `bool.filter`，关键词（BM25）与向量（`script_score`）共用同一组 `knowledge_base_id` / `knowledge_id` 白名单与禁用/派生问题排除条件。
2. **移除 `packaging` 直接依赖**：同步从 `pyproject.toml`（`[project.optional-dependencies].rag`）、`src/shed_agent/RAG/requirements.txt` 与 `uv.lock` 清除 `packaging` 直接依赖。
3. **空集合短路契约**：底层空 `knowledge_ids` 表示在目标知识库中不限制文献；当上层（如 `search_papers`）对显式 `kb_ids`、`paper_ids`、标签或年份求交得到空集时，必须在工具层短路返回 `no_matches`，严禁传入空列表触发全库检索。
4. **主库解析收紧**：`SearchParams.primary_knowledge_base_id()` 仅按“首个显式 `knowledge_base_ids` → 宿主默认库”解析，两者均缺失时返回空字符串，由 `HybridSearchService.search()` 在触发召回前显式抛错拦截。

---

## 4. 流水线阶段边界与多通道安全增强

### 4.1 严格区分“阶段未执行（`None`）”与“阶段已过滤为空（`[]`）”

在 [`PipelineState`](../src/shed_agent/RAG/type/chatmanage.py) 新增属性 `effective_results`：

```python
@property
def effective_results(self) -> SearchResultList:
    if self.merge_result is not None:
        return self.merge_result
    if self.rerank_result is not None:
        return self.rerank_result
    return self.search_result if self.search_result is not None else []
```

- [`PluginMerge.select_input_results`](../src/shed_agent/RAG/chat_pipeline/merge.py)：仅当 `rerank_result is None`（重排跳过或执行失败）时回退至 `search_result` 截断；当重排成功执行但全部候选低于阈值产出 `[]` 时，严格保留空列表，杜绝低相关原始候选漏入合并与引用。
- [`PluginFilterTopK`](../src/shed_agent/RAG/chat_pipeline/filter_top_k.py) 与 [`StageProgress`](../src/shed_agent/RAG/chat_pipeline/progress.py)：统一改为 `is not None` 与 `effective_results` 读取，避免过滤空结果时误将前序候选重新激活。
- [`PluginRerank`](../src/shed_agent/RAG/chat_pipeline/rerank.py)：统一阈值缺省逻辑，确保显式 `threshold=0.0` 保留零分候选，未设置时沿用 `RetrievalConfig` 有效阈值。

### 4.2 向量锚点、通道开关与只读映射校验

- **共享向量锚点（`embedding_anchor`）**：[`PluginSearch`](../src/shed_agent/RAG/chat_pipeline/search.py) 在多库检索时按请求顺序选择首个同时满足 `vector_enabled=True` 且绑定了 `embedding_model_id` 的知识库计算共享查询向量；对于禁用向量的目标库，在图像检索分支显式拒绝向量编码而非静默调用。
- **纯关键词库免向量一致性校验**：[`HybridSearchRecall`](../src/shed_agent/RAG/retrieval/hybrid_search.py) 仅对启用了向量通道且绑定模型的库执行 `validate_same_embedding_model`，[`get_query_embedding` / `get_query_image_embedding`](../src/shed_agent/RAG/retrieval/knowledgebase_search.py) 在知识库缺失或禁用向量时前置抛错。
- **ES 只读模式初始化（`read_only=True`）**：[`ElasticsearchRetrieveRepository.open`](../src/shed_agent/RAG/retrieval/elasticsearch_repository.py) 支持只读查询入口跳过自动建索引，执行 ES 8 握手与映射读取（兼容索引别名），若缺失索引或 `chunk_id` 字段映射则抛出 `IndexNotReadyError`。
- **知识库列表默认值规范化**：[`HybridSearchService.get_knowledge_bases_by_ids`](../src/shed_agent/RAG/retrieval/hybrid_search_service.py) 仅在读取时补齐缺失的 `knowledge_base_type="document"`，绝不覆写已显式关闭的通道开关；并暴露 `rerank_models`、`rerank_model_id`、`rerank_threshold` 只读属性供上层流水线复用。
- **严格目标解析开关**：[`build_search_targets(..., strict=True)`](../src/shed_agent/RAG/chat_pipeline/qa_resolution.py) 允许调用方区分“文献不存在”与“底层仓储查询异常”，避免吞错误报为空命中。

---

## 5. 验证与回归覆盖

本模块所有行为均由离线单元测试与契约回归覆盖：

| 测试集 | 核心验证点 |
| :--- | :--- |
| `tests/coding/test_rag_search.py` | `RetrievalScope` 平铺继承、`SearchParams`/`ImageSearchParams`/`RetrieveParams` 零值语义、旧 `scope=` / `package=` 参数拒绝 |
| `src/shed_agent/RAG/tests/test_elasticsearch_retrieve.py` | 去除版本聚合后单次请求无 `aggs`、历史 `.keyword` 映射兼容、库与文献 ID 交集过滤、只读模式 `IndexNotReadyError` |
| `src/shed_agent/RAG/tests/test_hybrid_recall.py` & `test_hybrid_search_service.py` | 跳过禁用向量库的模型校验、缺库前置报错、多库分组与重排阈值策略 |
| `src/shed_agent/RAG/tests/test_merge_pipeline.py` & `test_filter_top_k.py` | 空 `rerank_result=[]` / `merge_result=[]` 绝不回退原始 `search_result`、`effective_results` 优先级 |
| `src/shed_agent/RAG/tests/test_search_pipeline.py` & `test_multimodal_contracts.py` | 禁用向量目标拒绝图像编码、查询扩展透传库与文献范围、图文参数转换 |
| `tests/coding/test_rag_container.py` & `test_rag_chatmanage.py` | `{{scope}}` 序列化无包版本字段、改写后旧向量失效、容器资源关闭与 `pdf_parser` 透传 |
