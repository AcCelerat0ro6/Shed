# RAG 检索核分层架构与学术检索范围设计文档

本文档阐述 Shed 多模态文献阅读助手在 `src/shed_agent/RAG/` 中的检索核整体架构，涵盖子包分层边界、`RetrievalScope` 学术检索范围契约、多阶段流水线状态语义以及多通道检索安全约束。

---

## 1. 设计目标与架构原则

Shed 的检索核专注于“**无状态、高精度、可溯源的多模态学术文献检索**”，与上层 `shed_core` 的对话状态管理严格解耦，遵循四项核心原则：

1. **清晰的四层单向依赖**：将跨包基础原语、领域数据契约、纯检索引擎与事件驱动编排流水线拆分为独立子包，避免与上游文献入库、分块、多模态理解和后台 Worker 产生导入环。
2. **面向学术文献的极简检索范围**：底层存储检索以“知识库 ID + 文献 ID”为直接过滤契约，标签、年份等学术元数据在工具层解析为目标文献集合，不引入额外聚合往返。
3. **严格的阶段空结果语义**：清晰区分“阶段未执行（`None`）”与“阶段已执行且全部候选被过滤为空（`[]`）”，确保低相关候选不会在重排或合并为空后重新泄漏至最终证据。
4. **按通道开关独立隔离**：支持纯关键词知识库、纯向量知识库及混合知识库共存，禁用向量的知识库不触发向量模型校验或查询编码，只读检索入口在握手阶段即校验底层索引与映射就绪状态。

---

## 2. 子包分层架构与依赖关系

检索核按“无状态基础原语 → 领域契约 → 纯检索引擎 → 事件编排流水线”的单向依赖组织为四个子包，顶层 [`src/shed_agent/RAG/__init__.py`](../src/shed_agent/RAG/__init__.py) 对外提供稳定聚合导出：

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
| `RAG/common/` | `image_markup.py`、`local_paths.py` | 收口入库与检索共用的 HTML `<img>` 解析正则（ASCII 边界语义）及 Windows 扩展长度路径前缀（`\\?\`、`\\?\UNC\`）规范化工具。 |
| `RAG/type/` | `chatmanage.py`、`intent.py`、`qa.py`、`rerank.py` | 承载流水线事件类型、查询意图、状态快照（含 `effective_results`）、问答请求与重排诊断模型；`RAG/types/` 作为兼容垫片包对外转导。 |
| `RAG/retrieval/` | `retriever.py`、`search.py`、`elasticsearch_repository.py`、`hybrid_search.py`、`hybrid_search_service.py`、`knowledgebase_search_*.py`、`image_evidence.py`、`postgres_search_result_repository.py` | 实现全部纯检索与多模态重排原语：单/多库存储分组、并发扇出、向量/BM25/图像三路召回、加权归一化 RRF、三级阈值降级、复合打分、代码块保护清洗、MMR 多样性去重与 PostgreSQL 权威回查。 |
| `RAG/chat_pipeline/` | `events.py`、`plugins.py`、`search.py`、`rerank.py`、`merge*.py`、`filter_top_k.py`、`citation_sources.py`、`qa_*.py`、`session_knowledge_qa.py` | 负责事件驱动插件编排与独立单轮 QA 服务，通过 `EventManager` 串联并行召回、图文重排、父邻块去重叠合并与 Top-K 证据预算控制。 |

---

## 3. `RetrievalScope` 学术检索范围设计

检索范围采用**平铺不可变基类**设计，在兼顾接口表达力的同时消除多余的数据库或 ES 往返：

### 3.1 平铺继承契约

在 [`src/shed_agent/RAG/retrieval/retriever.py`](../src/shed_agent/RAG/retrieval/retriever.py) 中定义不可变基类 `RetrievalScope`：

- 仅声明两个核心字段：`knowledge_base_ids` 与 `knowledge_ids`。
- 业务层 [`SearchParams`](../src/shed_agent/RAG/retrieval/search.py)（及图像检索子类 `ImageSearchParams`）继承 `RetrievalScope`，默认值保持 `None`，用于区分“未指定”与“显式空元组”。
- 存储层 [`RetrieveParams`](../src/shed_agent/RAG/retrieval/retriever.py) 继承 `RetrievalScope`，默认值覆写为空元组 `()`，便于各检索通道直接迭代。
- 不接受嵌套 `scope=` 或非学术领域关键字参数，传入非法参数立即触发 `TypeError`。

### 3.2 前置过滤与短路语义

1. **ES 公共前置过滤同步构造**：[`ElasticsearchRetrieveRepository._get_base_conditions`](../src/shed_agent/RAG/retrieval/elasticsearch_repository.py) 同步构造 `bool.filter`，关键词（BM25）与向量（`script_score`）通道共用同一组 `knowledge_base_id` / `knowledge_id` 白名单、排除集及禁用/派生问题过滤条件。
2. **轻量依赖边界**：检索核不依赖版本区间解析库，保持最小化 `rag` 可选依赖集合（`asyncpg`、`jieba`、`pymupdf`）。
3. **空集合短路契约**：底层空 `knowledge_ids` 表示在目标知识库内不限制文献范围；当上层（如 `search_papers` 工具）对显式 `kb_ids`、`paper_ids`、标签或年份求交得到空集时，必须在工具层直接短路返回 `no_matches`，绝不传入空列表退化为全库召回。
4. **主库解析规则**：`SearchParams.primary_knowledge_base_id()` 按“首个显式 `knowledge_base_ids` → 宿主默认库”依次解析；两者均缺失时返回空字符串，由 `HybridSearchService.search()` 在触发召回前显式拦截报错。

---

## 4. 流水线阶段语义与多通道安全机制

### 4.1 严格区分“阶段未执行（`None`）”与“过滤为空（`[]`）”

[`PipelineState`](../src/shed_agent/RAG/type/chatmanage.py) 提供统一读取属性 `effective_results`：

```python
@property
def effective_results(self) -> SearchResultList:
    if self.merge_result is not None:
        return self.merge_result
    if self.rerank_result is not None:
        return self.rerank_result
    return self.search_result if self.search_result is not None else []
```

- [`PluginMerge.select_input_results`](../src/shed_agent/RAG/chat_pipeline/merge.py)：仅当 `rerank_result is None`（未启用重排或重排执行异常）时采用 `search_result` 截断；若重排成功执行但所有候选低于阈值而产出 `[]`，严格保持空列表，避免低相关原始召回绕过重排进入合并与引用。
- [`PluginFilterTopK`](../src/shed_agent/RAG/chat_pipeline/filter_top_k.py) 与 [`StageProgress`](../src/shed_agent/RAG/chat_pipeline/progress.py)：统一按 `is not None` 与 `effective_results` 推进，保证各阶段结果状态一致。
- [`PluginRerank`](../src/shed_agent/RAG/chat_pipeline/rerank.py)：显式 `threshold=0.0` 保留零分候选，未指定阈值时沿用 `RetrievalConfig` 有效阈值。

### 4.2 向量锚点、通道开关与只读初始化校验

- **共享查询向量锚点（`embedding_anchor`）**：[`PluginSearch`](../src/shed_agent/RAG/chat_pipeline/search.py) 在多库检索时按请求顺序选取首个同时满足 `vector_enabled=True` 且绑定了 `embedding_model_id` 的知识库计算共享查询向量；对于禁用向量的目标库，在图像检索分支显式拒绝向量编码而非静默调用。
- **纯关键词库免向量模型校验**：[`HybridSearchRecall`](../src/shed_agent/RAG/retrieval/hybrid_search.py) 仅对启用向量通道且绑定模型的库执行 `validate_same_embedding_model`，[`get_query_embedding` / `get_query_image_embedding`](../src/shed_agent/RAG/retrieval/knowledgebase_search.py) 在知识库缺失或禁用向量时前置抛错。
- **ES 只读模式初始化（`read_only=True`）**：[`ElasticsearchRetrieveRepository.open`](../src/shed_agent/RAG/retrieval/elasticsearch_repository.py) 在只读入口跳过自动建索引，执行 ES 8 握手与映射读取（兼容索引别名），若索引不存在或缺少 `chunk_id` 映射则抛出 `IndexNotReadyError`。
- **知识库配置默认值规范化**：[`HybridSearchService.get_knowledge_bases_by_ids`](../src/shed_agent/RAG/retrieval/hybrid_search_service.py) 读取时仅补齐缺失的 `knowledge_base_type="document"`，保留显式关闭的通道开关；并暴露 `rerank_models`、`rerank_model_id`、`rerank_threshold` 只读属性供上层流水线继承。
- **严格目标解析模式**：[`build_search_targets(..., strict=True)`](../src/shed_agent/RAG/chat_pipeline/qa_resolution.py) 区分“文献不存在”与“底层仓储读取异常”，防止把数据库故障误报为空命中。

---

## 5. 验证与回归覆盖

| 测试集 | 核心验证点 |
| :--- | :--- |
| `tests/coding/test_rag_search.py` | `RetrievalScope` 平铺继承、`SearchParams`/`ImageSearchParams`/`RetrieveParams` 零值语义、非法旧参数拒绝 |
| `src/shed_agent/RAG/tests/test_elasticsearch_retrieve.py` | 同步前置过滤、历史 `.keyword` 映射兼容、库与文献 ID 交集过滤、只读模式 `IndexNotReadyError` |
| `src/shed_agent/RAG/tests/test_hybrid_recall.py` & `test_hybrid_search_service.py` | 禁用向量库跳过模型校验、缺库前置报错、多库分组与重排阈值策略 |
| `src/shed_agent/RAG/tests/test_merge_pipeline.py` & `test_filter_top_k.py` | 空 `rerank_result=[]` / `merge_result=[]` 绝不回退原始 `search_result`、`effective_results` 优先级 |
| `src/shed_agent/RAG/tests/test_search_pipeline.py` & `test_multimodal_contracts.py` | 禁用向量目标拒绝图像编码、查询扩展透传库与文献范围、图文参数转换 |
| `tests/coding/test_rag_container.py` & `test_rag_chatmanage.py` | `{{scope}}` 序列化、查询改写后旧向量失效、容器资源关闭与 `pdf_parser` 透传 |
