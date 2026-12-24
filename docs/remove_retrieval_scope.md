# 移除 RetrievalScope 的方案

历史备选方案 · 2026-12-20 · 未采用。现行方案保留 [RetrievalScope](../src/shed_agent/RAG/retrieval/retriever.py) 作为两字段公共基类，参见 [检索范围](../README.md#检索范围)。

## 1. 决策与影响

建议一次性删除面向软件包的 `RetrievalScope`，继续使用现有库 ID、论文 ID 和 `SearchTarget`。不引入 `LegacyPackageScope`、`ScopeResolver` 或 `ScopePlan`。[上一版设计](retrieval_scope.md)保留为备选，两份方案互斥。

| 使用方 | 影响 |
| --- | --- |
| research 模式、TUI、RPC | `search_papers` 的参数和诊断格式保持不变。指定论文、按标签和年份筛选、阅读器选库继续可用 |
| 直接调用 Python 检索接口 | 删除 `scope=` 构造参数、`RetrievalScope` 和 `MigrationDocumentSearch` 的公开导出。依赖这些接口的调用方需要迁移 |
| 依赖包名、文档类型、PEP 440 版本区间的查询 | 不再支持。不得丢弃旧条件后自动发起更宽的查询 |
| 现有论文、向量与索引 | 保持原状，无需修改 PG 表、ES mapping、重建索引或重新生成向量 |

仓库中未发现生产代码实例化 `RetrievalScope`，也未发现 `MigrationDocumentSearch` 的具体实现。这个判断只覆盖当前工作区，外部 Python 调用方仍可能使用这两个公开类型。

## 2. 移除后如何限定检索

```text
阅读器默认库 / 工具显式参数
    ↓
search_papers._narrow_paper_scope   校验归属，筛选标签和年份
    ↓
search_papers._resolve_targets      按库构造 SearchTarget
    ↓
PluginSearch                       整库可合并，指定论文按库检索
    ↓
GroupRequest.params_for            生成各通道的 RetrieveParams
    ↓
ES                                 库 ID、论文 ID 过滤后再打分
```

### 两种入口

**Agent 工具**继续接受 `kb_ids`、`paper_ids`、`tags`、`year_range`。保持[现有工具](../src/shed_agent/tools/search_papers.py)的选库顺序，即显式库、阅读器默认库、运行时默认库。仅有论文 ID 且能够确定归属时仍可按论文找到库。保留现有 `use_web` 行为。

**Python 直调**使用现有 `SearchParams`。示例中的 ID 必须由真实知识库和文献记录提供。

```python
params = SearchParams(
    query_text="ablation study",
    knowledge_base_ids=("kb-research",),
    knowledge_ids=("paper-a", "paper-b"),
)
rows = await search_service.search(params)
```

`SearchParams.primary_knowledge_base_id()` 保留显式库和宿主默认库，移除 `scope.package` 回退。两者都缺失时返回空字符串，由现有 [HybridSearchService.search](../src/shed_agent/RAG/retrieval/hybrid_search_service.py) 在召回前报错。已有 `hybrid_search(kb_id, params)` 的显式库参数不变。

旧调用若只借用 `scope.package` 选库，应先查明确切的知识库 ID，再填入 `knowledge_base_ids` 或配置默认库。不得直接假定包名等于库 ID。若还依赖版本或文档类型，需由调用方明确提供等价的目标文献集合，否则拒绝该请求。旧 `scope=` 应显式触发参数错误，不提供接收后忽略的兼容层。

### 应保持的边界

1. **指定论文严格取交集**。用户选择 K1 并点选只属于 K2 的 B 时，返回 `no_matches`，不触发向量化或 ES。research 路径保留现有 `_resolve_targets`，不改用 [QA 的整库与点选并集](../src/shed_agent/RAG/chat_pipeline/qa_resolution.py)。
2. **已求得的空集合在工具层短路**。当前底层空 `knowledge_ids` 表示不加论文过滤。禁止把交集为空的结果传成 `None` 或 `()` 后继续检索。保留空论文目标跳过逻辑。
3. **标签和年份留在工具层**。保留 `_ScopeResolution`、`tag_resolver`、元数据过滤、年份回查和 `none / applied / no_matches / unsupported` 诊断。保留 `scope_tag_ids` 的追踪用途。物理 `tag_ids` 当前不受文本召回支持，继续明确拒绝，不静默忽略。
4. **补搜和降级保留目标**。查询改写、关键词补搜、向量失败降级、图像补抽都必须沿用已选库和论文。保留 `SearchTarget.disable_recall_thresholds` 及现有重排策略，本次不调参。

## 3. 代码改动清单

以下路径相对于 [src/shed_agent/RAG](../src/shed_agent/RAG/)。

| 文件 | 拟议改动 |
| --- | --- |
| [retrieval/retriever.py](../src/shed_agent/RAG/retrieval/retriever.py) | 删除 `RetrievalScope`、`RetrieveParams.scope` 和只依赖旧契约的 `MigrationDocumentSearch`。保留 `RetrieveParams` 的 ID、排除集及索引维护协议 |
| [retrieval/search.py](../src/shed_agent/RAG/retrieval/search.py) | 删除旧类型导入、`SearchParams.scope` 和主库回退分支。检查继承它的 `ImageSearchParams` |
| [retrieval/__init__.py](../src/shed_agent/RAG/retrieval/__init__.py)、[__init__.py](../src/shed_agent/RAG/__init__.py) | 同步移除两个类型的导入和 `__all__` 条目 |
| [chat_pipeline/search.py](../src/shed_agent/RAG/chat_pipeline/search.py) | 移除查询扩展构造器中的 `scope=params.scope`。保留逐目标调用 `_scope_target_params`，确保补搜不回退整库 |
| [retrieval/knowledgebase_search_storegroup.py](../src/shed_agent/RAG/retrieval/knowledgebase_search_storegroup.py)、[retrieval/hybrid_search.py](../src/shed_agent/RAG/retrieval/hybrid_search.py) | 移除向 `RetrieveParams` 透传 `scope` 的代码，更新注释，保留分库分组和通道开关 |
| [retrieval/elasticsearch_repository.py](../src/shed_agent/RAG/retrieval/elasticsearch_repository.py) | 从 `_get_base_conditions` 删除包名、类型、版本条件，删除 `_versions_in_range` 和 `_scope_field`。公共过滤构造不再需要 I/O，可改为同步并更新两个调用点 |
| [prompts.py](../src/shed_agent/RAG/prompts.py) | 仅删除合并 `asdict(search.scope)` 的分支。保留 `{{scope}}` 模板变量，继续序列化库、论文和两类标签字段。定位信息仍使用 `asdict` |

**ES 读写边界**。保留 `_id_field` 对旧索引 `.keyword` 的兼容、禁用行过滤、论文和分块排除集、派生问题开关。保留 `_decode_hit` 读取历史 `DocumentChunk` 的字段。写入端 [RAG/elasticsearch_repository.py](../src/shed_agent/RAG/elasticsearch_repository.py) 无需修改。历史数据结构是否瘦身另行决定。

**避免按关键词批量删除**。保留 `PaperScopeHook`、`ResolvedPaperScope`、`has_knowledge_scope()`、模板 `{{scope}}` 和并发取消上下文。它们与旧领域类型没有依赖关系。

## 4. 实施顺序

1. 先以库 ID 和论文 ID 新增行为测试，记录现有工具的空集合、越库、标签缺失和年份筛选行为。现有行为若有独立问题，单独记录。
2. 在同一变更中移除类型、公开导出、调用点和 ES 逻辑，迁移旧测试。避免出现模块导入失败或仍接收旧参数但不执行过滤的中间版本。
3. 确认没有其他直接使用方后，从 [pyproject.toml](../pyproject.toml) 的 `rag` 和 [RAG/requirements.txt](../src/shed_agent/RAG/requirements.txt) 移除 `packaging` 直接依赖，重新生成 `uv.lock`。允许其他依赖继续间接引入它。更新 [README](../README.md) 的依赖与迁移说明。实际落地后再更新 [memory.md](../memory.md) §4.3、§7 和旧设计稿状态。

## 5. 验收

| 测试文件 | 关键断言 |
| --- | --- |
| `tests/coding/test_rag_search.py` | 默认参数序列化不再有 `scope`，旧参数报错，已有空元组语义不变 |
| `tests/coding/test_rag_chatmanage.py`、`test_rag_container.py` | 改写保留库和论文，查询变化时旧向量失效。自定义 `{{scope}}` 输出仍有效，且不含包版本字段 |
| `RAG/tests/test_elasticsearch_retrieve.py` | 用库和论文交集替换版本分页用例。单次单通道成功请求没有额外聚合，BM25 和向量均保留 ID 过滤、排除集及历史行解码 |
| `RAG/tests/test_hybrid_recall.py`、`test_hybrid_search_service.py` | 显式库优先于默认库，缺库报错。多库分组、旧行归属校验、重排下限仍覆盖 |
| `RAG/tests/test_multimodal_contracts.py`、`test_search_pipeline.py` | 图文请求转换、查询扩展和关键词降级后，点选论文仍只召回本篇 |
| `tests/coding/test_search_papers.py`、`tests/rag/test_retrieval_boundaries.py` | 验证工具真实参数、无匹配与不支持的区别，以及既有模型开关和重排行为 |

项目默认 `pytest` 只收集 `tests/`。实施后从仓库根目录显式运行两处测试。

```powershell
uv run --extra rag python -m pytest tests src/shed_agent/RAG
uv run ruff check src/shed_agent/RAG tests/coding tests/rag
```

最后检查生产代码无旧类型、参数和版本聚合引用。在专用测试库中验证同一篇论文经改写、补搜和图文检索仍有相同的归属与引文定位。若外部调用方仍依赖已删除接口，回退对应代码和依赖变更即可，无需回滚文献数据。
