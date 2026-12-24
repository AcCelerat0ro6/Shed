# Shed 文献检索范围 RetrievalScope

历史备选方案 · 2026-12-20 · 未采用。现行 [RetrievalScope](../src/shed_agent/RAG/retrieval/retriever.py) 仅包含知识库和文献 ID，参见 [检索范围](../README.md#检索范围)。

## 1. 先看一个请求

用户正在阅读论文 A，问「除了这篇，找一下精读标签下 2023 到 2025 年发表于 ACL 的论文，只看实验部分，哪些做了消融？」

| 信息 | 由谁处理 | 生效方式 |
| --- | --- | --- |
| 当前打开 A，「除了这篇」 | 阅读器和主 Agent | 解析为排除 A。单独打开 A 不锁定范围 |
| 已选择的知识库 | 宿主和 `SearchParams.knowledge_base_ids` | 确定去哪几个库查 |
| 精读、年份、ACL | `RetrievalScope` | 筛选论文 |
| 只看实验部分 | `RetrievalScope` | 限定可返回的原文分块 |
| 做了哪些消融 | `query` 和 `keyword_query_en` | 在上述范围内排序 |

假设「精读」已解析为标签 ID `t-read`，A 的 ID 为 `p-a`。以下是拟议的领域接口，示例 ID 均为虚构。

```python
scope = RetrievalScope(
    exclude_paper_ids=("p-a",),
    tag_ids=("t-read",),
    year_from=2023,
    year_to=2025,
    venues=("ACL",),
    sections=("experiments",),
)
```

如果问的是「库里有哪些论文」，目录工具应枚举符合条件的论文，再决定逐篇取证的顺序。一次分块检索的 Top-K 无法证明已查完整个目录。

## 2. 领域对象

建议在 `RAG/retrieval/scope.py` 定义只读值对象，从 `retrieval` 和 `RAG` 重新导出。下列代码展示类型契约，校验规则见下文。

```python
from dataclasses import dataclass
from typing import Literal

Section = Literal[
    "abstract", "introduction", "related_work", "methods",
    "experiments", "results", "discussion", "conclusion", "appendix",
]

@dataclass(frozen=True, slots=True, kw_only=True)
class RetrievalScope:
    paper_ids: tuple[str, ...] | None = None
    exclude_paper_ids: tuple[str, ...] = ()
    authors: tuple[str, ...] = ()
    venues: tuple[str, ...] = ()
    year_from: int | None = None
    year_to: int | None = None
    tag_ids: tuple[str, ...] = ()
    sections: tuple[Section, ...] = ()
```

`paper_ids` 对应 PostgreSQL 的 `knowledges.id` 和 ES 的 `knowledge_id`。知识库路由复用现有字段。查询词、向量、通道开关、阈值、Top-K、联网和引文资格各自由现有模块管理。模型服务只处理范围内的候选。

### 集合规则

- **不同字段取交集，同字段多个值取并集，最后扣除排除项**。例如 `authors=("甲", "乙")` 允许任一作者。首版不把「甲乙合著」翻译成这个参数。要求同时命中时应显式补充相应能力或说明限制。
- `paper_ids=None` 表示在已选库中不限定论文。`paper_ids=()` 表示允许集合为空，直接返回 `no_matches`。任何求交结果为空都不能通过 `ids or None` 回退全库。其他集合字段的空元组表示未设置该条件。
- 年份是发表年份，单边可省，双边为闭区间。拒绝布尔值、非整数、非四位正年份和反向区间。不得用导入时间、文件名或正文出现的年份补齐。
- ID 去首尾空白、保留大小写，集合去重并规范排序。拒绝空白元素和未知章节值。作者和会议做 Unicode NFKC、空白折叠及大小写归一，按完整名称或已登记别名匹配。保留原值用于展示。作者名只能说明同名命中。
- 单个请求内的 OR 与多个独立限制间的 AND 分开处理。例如界面硬选「精读」，本次又要求「图像」，分别匹配后取论文交集。不能合并成一个标签列表，也不能对两个标签 ID 字面求交。

### 工具和阅读器边界

保留 `search_papers` 的平铺参数。现有 `year_range=[a,b]` 转为两个端点，新增 `year_from`、`year_to` 支持单边查询。两种写法混用报参数错误。新增 `authors`、`venues`、`exclude_paper_ids`、`sections`。旧工具省略 `paper_ids` 或传默认空列表时在入口转成 `None`，显式非空输入经解析变空则短路。新 Python 接口遵守上述空集语义。

保留工具参数 `tags`，允许 ID 和名称。按库用标签目录或已登记别名解析，先比对精确 ID，再解析名称。仅有历史标签字符串的库可按规范化完整名称建立库内标签键。一个名称对应多个 ID 时请用户消歧。不同库的同名标签分别解析。逻辑标签和真实 ID 的转换只发生一次，`scope_tag_ids` 仅供旧链路追踪。

宿主若提供可访问库集合，它始终是上界。显式选库优先于阅读器默认库，再回退到宿主默认库。仅给定论文 ID 且无选库时，可在可访问范围内按归属反查库。没有任何可确定的目标时返回配置错误。阅读器选区、当前页和普通提及只提供线索。「只查 B」等明确限制应由宿主保留，工具只能缩小范围。找不到明确指向的论文时返回待解析状态，不能改查当前论文。详见[追问设计](research_query_resolution.md)。

## 3. 一次解析，所有通道复用

在预计算查询向量、选择模型和启动并行检索之前解析范围。工具、直接调用 `HybridSearchService` 和后续目录工具共用同一解析器。解析结果只在单次请求内复用。

```text
工具参数 / 阅读器 / 直接检索请求
    ↓ 规范化并确定选库
RetrievalScope + knowledge_base_ids
    ↓ ScopeResolver 读取 PostgreSQL
ScopePlan → 按库生成 SearchTarget
    ↓ GroupRequest.params_for
RetrieveParams → BM25 / 向量 / 图像补抽
    ↓ PostgreSQL 回查和范围复核
重排 → 合并与扩展 → 引文登记
```

### 解析结果

复用 [SearchTarget](../src/shed_agent/RAG/type/qa.py)，追加只读字段 `chunk_ids: tuple[str, ...] | None = None` 和 `exclude_knowledge_ids: tuple[str, ...] = ()`。每个库最多产生一个目标。建议将该类型的定义移到 `retrieval/scope.py`，原模块重新导出。这样检索层可以使用它，同时避免 `type.qa` 已导入 `retrieval.search` 造成的循环依赖。

| 请求 | 解析出的目标 | 召回阈值 |
| --- | --- | --- |
| 指定库，无额外限制 | `knowledge_base` | 保留 |
| 仅排除 A | `knowledge_base` 加排除 ID，无需枚举其他论文 | 保留 |
| 只查 A、B | `knowledge` 加已验证归属的论文 ID | 沿用显式精读的阈值策略 |
| 年份、作者、会议或标签 | `knowledge` 加筛选后的论文 ID | 保留，即使只剩一篇 |
| 章节 | `knowledge` 加论文 ID 和符合条件的分块 ID | 仅在用户明确点选论文时采用精读策略 |
| 某库交集为空 | 不生成该库目标 | 跳过 |

现有 [build_search_targets](../src/shed_agent/RAG/chat_pipeline/qa_resolution.py) 支持整库与另选论文并集，整库会覆盖库内点选。保留旧 QA 语义。research 入口从交集直接构造目标，不能把已筛选论文和整库再次交给这个函数。元数据筛出的 ID 不自动触发 `disable_recall_thresholds=True`。

以开头的问题为例，若 K1 只剩论文 B 的两块实验内容，K2 无符合条件的论文，计划只包含这一个目标。

```python
SearchTarget(
    type="knowledge",
    knowledge_base_id="K1",
    knowledge_ids=("p-b",),
    chunk_ids=("b-7", "b-8"),
    disable_recall_thresholds=False,
)
```

`ScopePlan` 存放 `targets`、`filter_status`、`unsupported_filters` 和 `incomplete_filters`。沿用工具诊断字段，并明确区分以下情形。

| 情形 | 行为 |
| --- | --- |
| 没有额外范围限制 | `none`，按选库检索 |
| 条件可执行且存在候选 | `applied`。后续语义零命中仍为 `applied` |
| 已证实交集为空 | `no_matches`，成功返回空结果，跳过 ES 和模型 |
| 缺少必要能力或非空候选集完全没有所需字段 | `unsupported`，指出缺少的字段，不扩大检索 |
| 部分论文缺少元数据 | 只保留已知满足条件者，记录 `incomplete_filters`，不能声称已排除所有未知项 |
| 数据库异常、超时或过滤集合过大 | 返回明确执行错误，可重试或缩小范围，不能伪装成零命中 |

先检查库归属、显式论文和排除项，得到基础候选集。对同一基础集分别统计各字段覆盖率，再应用组合条件，避免过滤顺序改变诊断。多库中某个库无可用字段时跳过该库并报告覆盖缺口。全范围都不具备某项必需字段时返回 `unsupported`。若只有部分覆盖且已知候选无匹配，返回 `no_matches` 并保留覆盖告警。

### 传递约束

- `SearchParams.scope` 保存声明条件。`ScopeResolver.resolve(...)` 生成不可变计划，`PipelineRequest.search_targets` 引用计划中的目标。直接调用检索服务时也从同一入口解析。范围解析失败时不创建可执行请求。
- [检索插件](../src/shed_agent/RAG/chat_pipeline/search.py) 的 `_scope_target_params` 将单库目标展开为内部请求的 `knowledge_base_ids`、`knowledge_ids`、`exclude_knowledge_ids`、`chunk_ids`。后两项为新增字段。已解析请求走内部执行方法，避免再次按旧字段解析。所有非空约束原样传递，空白名单禁止进入执行层。
- 现有整库合并分支会清空 `knowledge_ids`，因此只允许真正无限制的整库目标走该分支。补搜从相同目标重新派生请求，仅替换查询和检索策略。范围校验始终以原计划为准。模型提示和日志仅给出筛选条件、目标数和诊断，避免展开全部内部 ID。

## 4. PostgreSQL 与 ES 的分工

**首版由 PostgreSQL 解析学术条件，ES 用 ID 在打分前过滤。** [现有写入器](../src/shed_agent/RAG/elasticsearch_repository.py) 的 `tag_id` 固定为空，尚未持久化作者、年份、会议和章节。复用已有 ID 可以让旧索引参与检索，修改文献标签时也无需重新生成向量。

### PostgreSQL

在 [PostgresSearchResultRepository](../src/shed_agent/RAG/retrieval/postgres_search_result_repository.py) 旁增加批量范围查询，参数化 SQL 按库返回 ID 和覆盖统计。目录选文复用同一论文谓词，另取题名、简介和元数据。避免在工具里逐库读取全部正文或反复解析 JSON。

| 维度 | 首版来源与处理 |
| --- | --- |
| 可见性 | 排除已删除、禁用、取消、删除中及失败的记录。复核块的 `is_enabled`、`index_status` 和文献归属。正文已可检索时允许后台图片或摘要尚未完成 |
| 年份、作者、会议 | 沿用 `custom_metadata` 优先、`metadata` 补缺。规范字段为 `year`、`authors[]`、`venue`。兼容历史发表年份键及明确的发表日期，无法判断则记未知 |
| 标签 | 读取 `tag_ids[]` 和历史 `tags[]`。多词标签保留为一个完整值。标签别名和论文归属均按库验证 |
| 章节 | 入库时将可确认的分类写入 `chunks.metadata.section_kind`，继续保留原始 `context_header`。历史数据可用明确标题路径回填。章节号、`SourceLocator.section` 数字及正文关键词不能直接作为章节类别 |

先确定元数据规范并回填现有值。PDF 解析没有可靠产出作者、会议或年份时显式报告未知。章节只接受能证明整个分块位于所选类别的记录。标题映射可将 Methodology、方法归到 `methods`，避免用模糊匹配把「Related Work」中提到的实验算成实验章节。混合章节块首版跳过并标记覆盖缺口。

### ES

在 [GroupRequest.params_for](../src/shed_agent/RAG/retrieval/knowledgebase_search_storegroup.py) 将每个目标转换为物理参数。`RetrieveParams` 沿用 `knowledge_base_ids`、`knowledge_ids`、`exclude_knowledge_ids`，增加分块白名单 `chunk_ids`。按目标保留库与论文的配对。对单库受限目标独立发请求。

- 在 [ES 公共过滤函数](../src/shed_agent/RAG/retrieval/elasticsearch_repository.py) 对库、论文、分块 ID 使用 `terms`，排除项使用 `must_not`。沿用现有精确字段映射探测。BM25 与向量共用相同的过滤条件，按范围过滤后再取候选。
- 分块白名单使用 `chunk_id`，让派生问题命中对应的正文。不能用 ES 的 `_id` 代替，后者对应 `source_id`。图像子块拥有自己的 ID，只有能确认章节归属时才加入白名单。摘要不从首个正文父块推断章节。
- 查询扩展、图像补抽、向量失败后降级为关键词检索时保留同一目标。无法执行硬限制的扩展通道不得参与。限定本地论文或章节的调用不把网页结果混入证据，用户要求联网对照时另行查询并标明来源。
- 给每个目标设置可配置的 ID 数量和请求体预算。超限明确报错，禁止截断白名单或放开条件。后续根据实际规模和延迟，优先评估将稳定的章节分类冗余到 ES。

## 5. 过滤必须持续到引文登记

ES 过滤只约束首批命中。[回查](../src/shed_agent/RAG/retrieval/knowledgebase_search_results.py)、[合并](../src/shed_agent/RAG/chat_pipeline/merge.py)和[引文来源扩展](../src/shed_agent/RAG/chat_pipeline/citation_sources.py)还能引入父块、邻块与图像。

1. 回查主命中时按库、论文、分块和当前可见性复核。重排后沿用 `content_revision` 复核，并重新检查会变化的论文元数据。已失效的候选直接丢弃。
2. 章节受限时，首版关闭未验证的父邻块扩展和跨章节合并。图像补全、附图、模型可见正文和 `citation_sources` 执行同一规则。不能只在最终展示时删除越界引文。
3. 范围命中与可引用性独立判断。派生问题回到原始正文，生成摘要用于发现论文，不能仅凭命中就标为已核实原文。具体引文策略由证据模块负责。

精确页码、图号和历史引文回读留给阅读工具。首版不将打开的页码自动转成过滤项，跨页块也不能直接当作某页原文。

## 6. 迁移与验收

1. **领域接口**。将现有包版本过滤迁出 `RetrievalScope`，旧调用显式使用 `LegacyPackageScope`。隔离 PEP 440 和 `MigrationDocumentSearch`，迁移旧测试以保留原有行为覆盖。新路径移除 `scope.package` 的主库回退，更新 `SearchParams`、提示词序列化和公开导出。禁止把旧包名位置参数解释为论文 ID。
2. **论文范围**。先实现 ID、排除、标签、年份、作者和会议。将 [search_papers](../src/shed_agent/tools/search_papers.py) 中的范围解析迁入共享解析器。旧 `SearchParams.knowledge_ids` 与 `tag_ids` 在入口归一化，同时传两套矛盾条件时报错。已解析的论文 ID 只作为执行目标传递。清理 `PluginSearch`、`HybridSearchRecall` 和 ES 三处标签拒绝逻辑，底层收到未解析标签必须报错。替换召回后才做年份筛选的旧用例。
3. **章节范围**。完成章节回填、分块白名单和扩展复核后再向工具开放 `sections`。在此之前显式返回 `unsupported`。

| 必测场景 | 预期 |
| --- | --- |
| 选库 K1，点选仅在 K2 的 B，或同时包含和排除 A | `no_matches`，无模型及 ES 调用 |
| K1 选 A，K2 选 B，另有同名标签 | 每个目标均保留正确的库、论文和标签关系 |
| 显式点选 A 与按年份筛选恰好只剩 A | 命中范围相同，只有前者采用精读阈值 |
| 年份全缺、部分缺、已知但不匹配、查询超时 | 分别报告能力缺失、覆盖缺口、无匹配、执行错误 |
| 第一名为范围外论文，第二名符合条件，K=1 | BM25、向量和降级路径都能召回范围内的论文 |
| 只查实验章节，附近有方法段落、跨章父块和其他图片 | 重排输入、模型上下文、附图和引文均无越界内容 |
| 命中派生问题、摘要，或重排期间论文被禁用 | 派生问题回到正文，摘要不冒充原文，禁用论文不再返回 |
| 检索与目录工具使用相同论文条件 | 可参与检索的论文集合与目录筛选一致，最终 Top-K 可为其子集 |
