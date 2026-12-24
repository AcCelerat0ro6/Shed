# Shed

Shed 是一个用 Python 实现的**多模态文献阅读与知识管理 Agent 助手**，以自研的异步 Agent Harness（`shed_core`）为底座，结合自研分层的 ES 8 + PostgreSQL 多模态 RAG 引擎（`shed_agent/RAG`），目标是实现“多模态文献入库、跨篇精读对比、可溯源引用高亮与 MCP 生态扩展”的一体化研究工作台。

## 核心架构

Shed 坚持**“Harness 管对话与规划，RAG 管纯检索与证据，Worker 管离线异步入库”**的分层边界，避免多套上下文与记忆系统冲突：

```text
┌──────────────────────────────────────────────────────────────────────┐
│                   交互呈现层 (shed-tui / 规划中的 Web 阅读台)          │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ JSON-RPC 2.0 (stdio) / FastAPI + SSE
┌──────────────────────────────────▼───────────────────────────────────┐
│              Shed Agent Harness (shed_core + shed_agent)             │
│  Session 树形会话 · ContextManager(保 KV-Cache 压缩) · MemoryStore    │
│  异步 ReAct 循环 · Hooks 拦截 · 多模态 ToolResult · MCP 工具扩展      │
└──────────────────┬───────────────────────────────────▲───────────────┘
                   │ 检索工具调用                       │ 图文证据 + 引用坐标
┌──────────────────▼───────────────────────────────────┴───────────────┐
│           多模态 RAG 检索引擎 (src/shed_agent/RAG，ES 8 + PG)          │
│  并发扇出召回(向量/BM25/图像) ─▶ 加权归一化 RRF ─▶ 图文重排 + MMR     │
│                           ─▶ 原文回查与父/邻块扩展 ─▶ SourceLocator   │
└──────────────────▲───────────────────────────────────────────────────┘
                   │ 双存储索引 (PG + ES 8)
┌──────────────────┴───────────────────────────────────────────────────┐
│      独立后台入库 Worker (shed-rag-worker · PostgreSQL 五队列)         │
│  MinerU/PyMuPDF 解析 ─▶ 自适应分块 ─▶ SmartOCR 图注/OCR ─▶ 摘要/问题  │
└──────────────────────────────────────────────────────────────────────┘
```

- **`src/shed_llm/`**：多模型供应商流式适配层（OpenAI、Anthropic、DeepSeek、Antigravity），原生支持图像附件输入与认证配额管理。
- **`src/shed_core/`**：通用异步 Agent Harness，提供 ReAct 循环、Append-Only 保 KV-Cache 的双水位上下文压缩（[`context.py`](src/shed_core/context.py)）、树形会话持久化、Hooks 生命周期拦截、多模态 `ToolResult`、长期记忆与技能/插件/子代理机制。
- **`src/shed_agent/`**：Agent 门面装配、stdio JSON-RPC 服务端、独立文献入库后台进程（[`rag_worker.py`](src/shed_agent/rag_worker.py)）、图像安全预处理（[`image_processing.py`](src/shed_agent/image_processing.py)）、MCP 客户端（[`mcp.py`](src/shed_agent/mcp.py)）及分层多模态 RAG 引擎（[`RAG/`](src/shed_agent/RAG)）。
- **`shed-tui/`**：基于 Node.js / TypeScript 构建的 Pi-TUI 终端交互前端。

## 核心能力与进度

### 已完成
- **Agent Harness 与运行底座**
  - 完整的异步工具循环、取消传播、自动重试、树形 Session 持久化与成本/Token 统计。
  - KV-Cache 友好的双水位上下文管理（80% 触发 / 60% 目标、多模态工具结果落盘预览与未阅图片保护、真实 usage 动态校准比率与事务性预算修正）。
  - 原生图像预处理、多模态工具结果传递，以及通过 `.mcp.json` 自动加载外部 MCP 工具。
- **多模态文献入库、分块与后台 Worker**
  - **双引擎文档转换与定位**：支持 MinerU Cloud v4（主力 `vlm` 模型）与本地 PyMuPDF 双引擎 PDF 解析、Markdown 本地解码、内联图片事务落盘与 `SourceIndex` 字符级页码/坐标映射（[`RAG/ingest/`](src/shed_agent/RAG/ingest)）。
  - **三层自适应分块**：文档结构画像、中英语种检测、`HEADING / HEURISTIC / LEGACY` 三级回退切分、长表表头续接与父子双层索引构建（[`RAG/chunker/`](src/shed_agent/RAG/chunker)）。
  - **双存储索引与异步增强**：PostgreSQL 原子分块替换、Elasticsearch 8 幂等批量写入、SmartOCR 自适应图注/OCR 与可选图片向量索引、文献摘要/派生问题/知识库画像生成（[`RAG/indexing/`](src/shed_agent/RAG/indexing)、[`RAG/multimodal/`](src/shed_agent/RAG/multimodal)、[`RAG/post_process/`](src/shed_agent/RAG/post_process)）。
  - **云端模型适配与独立后台调度**：阿里云百炼 Qwen3-VL 图文检索与图注、硅基流动 PaddleOCR-VL 转录，以及基于 PostgreSQL `LISTEN/NOTIFY` 的五队列隔离后台进程 `shed-rag-worker`（[`RAG/worker/`](src/shed_agent/RAG/worker)）。
- **多模态 RAG 检索引擎与研究工具**
  - **混合与多库并发召回**：基于 Elasticsearch 8 的 BM25 + 余弦向量混合召回，支持按存储分组并发扇出、超时控制与部分失败容错（[`RAG/retrieval/hybrid_search.py`](src/shed_agent/RAG/retrieval/hybrid_search.py)）。
  - **融合与精排**：支持可配置权重的归一化 RRF（[`RAG/retrieval/knowledgebase_search_fusion.py`](src/shed_agent/RAG/retrieval/knowledgebase_search_fusion.py)）、三级阈值降级、复合打分、代码块保护的 Passage 清洗，以及倒排表加速的 MMR 多样性去重（[`RAG/retrieval/knowledgebase_search_rerank.py`](src/shed_agent/RAG/retrieval/knowledgebase_search_rerank.py)）。
  - **多模态图文检索与重排**：支持图像向量召回准入与池补抽（[`RAG/retrieval/knowledgebase_search_image.py`](src/shed_agent/RAG/retrieval/knowledgebase_search_image.py)）、二级子块回查与图表原图提取（[`RAG/retrieval/image_evidence.py`](src/shed_agent/RAG/retrieval/image_evidence.py)），以及多模态重排打分与纯图保底（[`RAG/retrieval/image_rerank.py`](src/shed_agent/RAG/retrieval/image_rerank.py)）。
  - **原文回查与事件编排**：PostgreSQL 批量回查与 `content_revision` 修订号一致校验、父块/相邻块去重叠扩展、`SourceLocator` 细粒度位置模型、资源装配容器（[`RAG/container.py`](src/shed_agent/RAG/container.py)）、事件驱动插件流水线（[`RAG/chat_pipeline/session_knowledge_qa.py`](src/shed_agent/RAG/chat_pipeline/session_knowledge_qa.py)）以及 `search_papers` 检索工具与流式引文渲染。

### 规划中（路线图）
1. **全库目录选文与历史引文回读**：基于 PostgreSQL 文献目录索引支持全库盘点选文、排除已读文献与按历史引文修订号精确回读原文。
2. **文献专用上下文压缩与结构化记忆**：面向文献阅读的对话摘要模板、`<discussed-papers>` 足迹记录与基于已核实引文的会话级阅读记忆。
3. **Web 阅读工作台与离线评测**：构建 FastAPI + 快照式 SSE 后端与双栏 PDF 原文阅读器（点击引文跳页高亮、划词追问与检索白盒面板），并建立文献检索评测集指导超参调优。

## 快速开始

运行终端需要 **Python 3.11+**、[`uv`](https://docs.astral.sh/uv/) 和 **Node.js 22.19+**。在仓库根目录执行：

```bash
uv sync --locked
npm ci
npm run build
npm start
```

首次进入终端可使用 `/login` 配置模型服务。在指定目录启动时传入 `--workspace`：

```bash
node shed-tui/bin/shed.js --workspace /path/to/workspace
```

### RAG 开发与存储配置

使用 `uv` 安装 RAG 扩展依赖（`asyncpg`、`jieba`、`pymupdf`）：

```bash
uv sync --locked --extra rag
```

首次配置时复制 [`.env.example`](.env.example) 为 `.env`，已有配置请只补齐缺少的字段。填写 PostgreSQL 和 Elasticsearch 8 连接信息，按顺序执行 [`search_result_schema.sql`](src/shed_agent/RAG/sql/search_result_schema.sql) 和 [`chunk_schema.sql`](src/shed_agent/RAG/chunk_schema.sql) 初始化 PostgreSQL 表结构。

### 运行文献入库 Worker

调用 `import_document()` 后，由独立的[文献入库 Worker](docs/research_worker.md) 消费 PostgreSQL 队列。已有数据库需重新应用 [`chunk_schema.sql`](src/shed_agent/RAG/chunk_schema.sql) 安装通知触发器。常驻进程使用 `LISTEN/NOTIFY` 唤醒各队列的 asyncio 协程，并定时检查到期任务。

```powershell
uv run --extra rag shed-rag-worker status --env-file .env
uv run --extra rag shed-rag-worker run --env-file .env --chat-model paper=openai/gpt-4o-mini
```

将 `SHED_RAG_ENV_FILE` 设为可信 `.env` 的绝对路径后，Worker 可省略 `--env-file`。直接创建的 `KnowledgeService` 和 Worker 默认都使用 MinerU Cloud 的 `vlm` 模型。令牌 `MINERU_API_TOKEN` 只保存在本地 `.env`。详见 [Windows 环境配置](docs/research_worker.md#配置文件与进程环境)。

全队列示例假定知识库的摘要模型 ID 为 `paper`，已配置对应的对话、图注和 OCR 密钥。仅处理纯文本且导入时已关闭增强的文献，可使用 `run --env-file .env --queues default,postprocess`。一次性处理当前到期任务可将 `run` 换成 `drain`。导入端和 Worker 需访问同一份原件和索引。

### 在 research 模式检索已入库的论文

先配置主对话模型，确认 PostgreSQL 中已有知识库和论文，且 Elasticsearch 8 索引已就绪。以下 PowerShell 示例把默认检索范围设为 `kb-research`，使用时请换成实际库 ID。

```powershell
$env:SHED_RESEARCH_KB_IDS = "kb-research"
uv run --extra rag shed --profile research
```

首次有效的 `search_papers` 调用才打开连接。内置工厂只读已有索引，不会初始化数据库或导入论文。工具参数 `kb_ids` 优先于阅读器范围，随后才使用默认库。默认库依次取自 RPC 初始化参数、`settings.json` 的 `researchKbIds` 和进程环境变量 `SHED_RESEARCH_KB_IDS`（多个 ID 用逗号分隔）。没有默认库时可单独传 `paper_ids`。

连接与检索模型配置优先使用进程环境。仅受信任的工作区会额外读取根目录下的 `.env`。默认 `projectTrust=ask` 时需有明确的目录信任记录。默认库和自定义工厂变量 `SHED_RESEARCH_RUNTIME_FACTORY` 请通过进程环境传入。外部工厂仍优先于内置工厂。

Python 宿主可用 `async with ShedAgent.create_research_agent(...)` 或在退出时调用 `await agent.aclose()`。已有容器的宿主可直接调用 [`build_search_papers_runtime`](src/shed_agent/research_runtime.py)，自行管理容器的生命周期。更多细节见[研究模式运行时设计文档](docs/research_runtime_design.md)。

### 检索范围

`SearchParams` 和 `RetrieveParams` 继承 [`RetrievalScope`](src/shed_agent/RAG/retrieval/retriever.py)，直接接收 `knowledge_base_ids` 和 `knowledge_ids`。两个条件同时指定时，只检索指定库中的目标文献。示例中的 ID 请替换为实际记录的 ID。

```python
from shed_agent.RAG import SearchParams

params = SearchParams(
    query_text="ablation study",
    knowledge_base_ids=("kb-research",),
    knowledge_ids=("paper-a", "paper-b"),
)
```

调用 `search.search(params)` 时，未指定知识库则使用服务默认库。两者都缺失会报错。空文献 ID 列表表示检索所选库的全部文献，已知筛选结果为空时应直接返回空结果。Agent 工具 `search_papers` 仍使用 `kb_ids`、`paper_ids`、`tags` 和 `year_range`。

### 百炼图文检索模型

将北京地域的两把密钥分别填入本地 `.env` 的 `EMBEDDING_API_KEY` 和 `RERANK_API_KEY`。进程环境变量优先。模型使用 DashScope 原生[多模态向量化](https://help.aliyun.com/zh/model-studio/multimodal-embedding-api-reference)和[重排序](https://help.aliyun.com/zh/model-studio/text-rerank-api)接口。启用后，相关查询、文献片段及参与计算的图片会发往百炼。

| 配置 | 默认值 | 用途 |
| --- | --- | --- |
| `BAILIAN_BASE_URL` | `https://dashscope.aliyuncs.com/api/v1` | 北京公共端点，也可填北京业务空间的专属原生端点 |
| `BAILIAN_TIMEOUT_SEC` | `30` | 单次 HTTP 请求的超时秒数 |
| `EMBEDDING_MODEL` | `qwen3-vl-embedding` | 查询、正文、图注和原图共享向量空间 |
| `EMBEDDING_DIMENSIONS` | `1024` | 支持 256、512、768、1024、1536、2048、2560 |
| `RERANK_MODEL` | `qwen3-vl-rerank` | 依据文本问题为段落和图表打分 |

在项目根目录运行 `uv run --extra rag python -m scripts.check_bailian` 可单独验证两把密钥和图文接口。该命令发送 5 次真实请求，只使用内置短句和纯色图片，消耗少量额度，无需连接数据库。离线测试运行 `uv run --extra rag pytest tests/rag/test_bailian.py`。

```python
import asyncio

from shed_agent.RAG import open_bailian_models
from shed_agent.RAG.retrieval.embedder import embed_query


async def main():
    async with open_bailian_models() as models:
        query = "注意力机制是什么？"
        docs = ["Attention computes a weighted sum of values.", "A note on image resizing."]
        query_vector = await embed_query(models.embedder, query)
        vectors = await models.embedder.batch_embed(docs)
        ranked = await models.reranker.rerank(query, docs)
        print(len(query_vector), len(vectors), ranked[0].index)


asyncio.run(main())
```

使用 `open_rag_container()` 时，`create_knowledge_service()`、`create_image_multimodal_service()` 和 `create_document_search()` 复用容器管理的模型连接。知识库需要绑定 `embedding_model_id="qwen3-vl-embedding"`，检索原图还需开启 `image_vector_enabled=True`。请在首次入库前确定向量维度。更换模型或维度时，需在新索引中重新生成文献和图片向量。

直接调用 `search.search(...)` 时在 `SearchParams` 中传入 `rerank=RerankOptions(top_k=6)` 开启重排。将容器创建的检索服务传给 `make_search_papers_tool(search_service=search, ...)` 时，工具会在召回之后执行独立的重排阶段。可用 `SearchPapersConfig(enable_rerank=False)` 关闭该阶段。

- `search_papers` 分别继承检索服务的重排模型服务、模型 ID 和生效阈值。工具配置优先，`rerank_threshold=0.0` 会保留零分候选。重排失败时沿用召回候选并执行 Top-K，全部被过滤时返回空结果和空引用。
- 纯关键词知识库设置 `vector_enabled=False, keyword_enabled=True`。即使保留原来的 `embedding_model_id`，查询和索引写入都无需调用 Embedding。重排、图片识别和摘要由各自开关控制。
- 适配器按 UTF-8 字节数保守估算 Token 上限。重排只裁剪发给模型的文档副本，每条最多 8,000 字节。重排查询超过 4,000 字节或单条 Embedding 输入超过 32,000 字节时，本地抛出 `ValueError`。长文请先分块。

### 论文图片的图注和 OCR

在本地 `.env` 分别设置 `CAPTION_API_KEY` 和 `OCR_API_KEY`，进程环境变量优先。两路接口共用 `IMAGE_MODEL_TIMEOUT_SEC`（默认 90 秒），各自使用独立的密钥。示例见 [`.env.example`](.env.example)。

| 用途 | 模型 | OpenAI 兼容端点 |
| --- | --- | --- |
| 观察图片属性并生成图注 | [百炼 qwen4-35b-a3b](https://help.aliyun.com/zh/model-studio/qwen4-35b-a3b) | `CAPTION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1` |
| 转录可见文字 | [硅基流动 PaddlePaddle/PaddleOCR-VL-1.5](https://docs.siliconflow.cn/docs/userguide/capabilities/vision) | `OCR_BASE_URL=https://api.siliconflow.cn/v1` |

使用 `open_rag_container()` 时，`create_image_multimodal_service()` 自动装配 SmartOCR。为知识库设置 `vlm_config=VLMConfig(enabled=True, model_id="qwen4-35b-a3b", description_language="中文")` 即可选用这组接口。其他模型或自定义端点需显式传入 `pipeline` 或 `resolve_pipeline`。单篇指定的模型不可用时，沿用原有的知识库模型回退规则。导入后由服务的 `consume_one()` 领取图片任务。

每张待处理图片先发送给百炼。默认在出现成块文字、数据图表或观察失败时，再发送给硅基流动。管线将有效结果分别写入 `image_caption` 和 `image_ocr` 子块。PaddleOCR-VL 对普通图片和扫描页都使用 [`OCR:` 任务指令](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5)，不保证重建整页版面。单独处理公式或表格时，可调用 `await pipeline.ocrer.ocr(image, "Formula Recognition:", thinking=False)` 或将指令改为 `"Table Recognition:"`。

```python
from shed_agent.RAG import ImageMultimodalPayload, open_image_pipeline


async def extract(image: bytes):
    task = ImageMultimodalPayload(
        knowledge_base_id="example", knowledge_id="paper", image_url="local://figure.png", language="zh-CN",
    )
    async with open_image_pipeline() as pipeline:
        result = await pipeline.run(task, image)
        return result.caption, result.ocr_text, result.ocr_result
```

运行 `uv run --extra rag python -m scripts.check_image_models` 可向两家服务分别发送一次合成测试图，消耗少量 API 额度。离线测试使用 `uv run --extra rag pytest tests/rag/test_image_models.py`。

## 测试与代码检查

```bash
# Python 单元测试（含 core / llm / agent / RAG）
uv run --extra rag pytest tests src/shed_agent/RAG

# TUI 前端测试
npm test

# 代码规范检查
uv run ruff check .
```

## 设计文档导览

| 文档 | 内容 |
| --- | --- |
| [`docs/rag_retrieval_architecture.md`](docs/rag_retrieval_architecture.md) | RAG 检索核子包分层架构、`RetrievalScope` 学术域契约与流水线阶段语义 |
| [`docs/rag_chunker_and_ingest_design.md`](docs/rag_chunker_and_ingest_design.md) | 双引擎 PDF/Markdown 转换、内联图片安全落盘、来源定位索引与三层自适应分块引擎 |
| [`docs/rag_indexing_multimodal_postprocess_design.md`](docs/rag_indexing_multimodal_postprocess_design.md) | PG+ES 双存储入库、SmartOCR 多模态理解与异步摘要/派生问题后处理 |
| [`docs/rag_cloud_models_design.md`](docs/rag_cloud_models_design.md) | 阿里云百炼 Qwen3-VL 图文检索与硅基流动 PaddleOCR-VL 云端视觉模型适配 |
| [`docs/rag_worker_architecture.md`](docs/rag_worker_architecture.md) | 独立文献入库后台 Worker 架构、五队列隔离协程池与 `LISTEN/NOTIFY` 调度 |
| [`docs/research_worker.md`](docs/research_worker.md) | `shed-rag-worker` CLI 配置、队列运维、状态巡检与双存储联调手册 |
| [`docs/search_papers_design_note.md`](docs/search_papers_design_note.md) | `search_papers` 检索工具、双语混合检索、意图路由与引文/阅读器接合点设计 |
| [`docs/research_runtime_design.md`](docs/research_runtime_design.md) | 研究模式内置检索运行时工厂、工作区信任边界与跨会话生命周期设计 |

## 目录导览

| 路径 | 说明 |
| --- | --- |
| [`src/shed_llm/`](src/shed_llm) | 多供应商 LLM 流式客户端、多模态输入与鉴权管理 |
| [`src/shed_core/`](src/shed_core) | 异步 Agent 循环、上下文预算管理、会话树、Hooks 与记忆仓储 |
| [`src/shed_agent/agent.py`](src/shed_agent/agent.py) | Agent 门面装配、权限门禁与 `.mcp.json` 自动加载 |
| [`src/shed_agent/research_runtime.py`](src/shed_agent/research_runtime.py) | 研究模式内置只读检索运行时工厂与工作区后端生命周期托管 |
| [`src/shed_agent/RAG/container.py`](src/shed_agent/RAG/container.py) | PostgreSQL / Elasticsearch 资源容器与检索服务装配入口 |
| [`src/shed_agent/rag_worker.py`](src/shed_agent/rag_worker.py) | 文献、图片、摘要和问题生成的独立后台进程，[命令和配置](docs/research_worker.md) |
| [`src/shed_agent/RAG/retrieval/hybrid_search_service.py`](src/shed_agent/RAG/retrieval/hybrid_search_service.py) | 混合检索、加权 RRF 融合、图文重排与上下文回填主入口 |
| [`src/shed_agent/RAG/chat_pipeline/session_knowledge_qa.py`](src/shed_agent/RAG/chat_pipeline/session_knowledge_qa.py) | 事件驱动多阶段检索编排与独立 QA 兜底服务 |
| [`shed-tui/`](shed-tui) | Node.js / TypeScript 终端交互界面 |
