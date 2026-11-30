# Shed

Shed 是一个用 Python 实现的**多模态文献阅读与知识管理 Agent 助手**，以自研的异步 Agent Harness（`shed_core`）为底座，结合对齐 WeKnora 架构的多模态 RAG 检索引擎（`shed_agent/RAG`），目标是实现“多模态文献精读、跨篇对比、可溯源引用高亮与 MCP 生态扩展”的一体化研究工作台。

## 核心架构

Shed 坚持**“Harness 管对话与规划，RAG 管纯检索与证据”**的分层边界，避免两套上下文与记忆系统冲突：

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
└──────────────────────────────────────────────────────────────────────┘
```

- **`src/shed_llm/`**：多模型供应商流式适配层（OpenAI、Anthropic、DeepSeek、Antigravity），原生支持图像附件输入与认证配额管理。
- **`src/shed_core/`**：通用异步 Agent Harness，提供 ReAct 循环、Append-Only 保 KV-Cache 的双水位上下文压缩（[`context.py`](src/shed_core/context.py)）、树形会话持久化、Hooks 生命周期拦截、多模态 `ToolResult`、长期记忆与技能/插件/子代理机制。
- **`src/shed_agent/`**：Agent 门面装配、stdio JSON-RPC 服务端、图像安全预处理（[`image_processing.py`](src/shed_agent/image_processing.py)）、MCP 客户端（[`mcp.py`](src/shed_agent/mcp.py)）及核心多模态 RAG 检索引擎（[`RAG/`](src/shed_agent/RAG)）。
- **`shed-tui/`**：基于 Node.js / TypeScript 构建的 Pi-TUI 终端交互前端。

## 当前进度

项目正由最初的编码/迁移 Agent 基底向**多模态文献阅读管理助手**演进，当前各模块状态如下：

### 已完成
- **Agent Harness 与运行底座**
  - 完整的异步工具循环、取消传播、自动重试、树形 Session 持久化与成本/Token 统计。
  - KV-Cache 友好的双水位上下文管理（80% 触发 / 60% 目标、超长工具输出落盘预览、真实 usage 动态校准比率与事务性预算修正）。
  - 原生图像预处理、多模态工具结果传递，以及通过 `.mcp.json` 自动加载外部 MCP 工具。
- **多模态 RAG 检索引擎（只读检索核心）**
  - **混合与多库并发召回**：基于 Elasticsearch 8 的 BM25 + 余弦向量混合召回，支持按存储分组并发扇出、超时控制与部分失败容错（[`hybrid_search.py`](src/shed_agent/RAG/hybrid_search.py)）。
  - **融合与精排**：支持可配置权重的归一化 RRF（[`knowledgebase_search_fusion.py`](src/shed_agent/RAG/knowledgebase_search_fusion.py)）、三级阈值降级、复合打分、代码块保护的 Passage 清洗，以及倒排表加速的 MMR 多样性去重（[`knowledgebase_search_rerank.py`](src/shed_agent/RAG/knowledgebase_search_rerank.py)）。
  - **多模态图文检索与重排**：支持图像向量召回准入与池补抽（[`knowledgebase_search_image.py`](src/shed_agent/RAG/knowledgebase_search_image.py)）、二级子块（`image_ocr` / `image_caption` / `image_vector`）回查与图表原图提取（[`image_evidence.py`](src/shed_agent/RAG/image_evidence.py)），以及多模态 ImageReranker 打分与纯文本重排时的非文本图像保底（[`image_rerank.py`](src/shed_agent/RAG/image_rerank.py)）。
  - **原文回查与编排骨架**：PostgreSQL 批量回查与 `content_revision` 修订号一致校验、父块/相邻块上下文扩展、`SourceLocator` 细粒度位置模型、资源装配容器（[`container.py`](src/shed_agent/RAG/container.py)）以及事件洋葱流水线编排框架（[`session_knowledge_qa.py`](src/shed_agent/RAG/session_knowledge_qa.py)）。

### 改造进行中（路线图）
1. **文献入库管线（DocReader & Indexing）**：双栏 PDF 版面解析、图表抽取与 OCR/VLM Caption、字符坐标写入 `source_locators`、入库派生问题与文档摘要索引、补全 ES 写入接口。
2. **学术检索域适配**：将现有检索作用域由依赖包版本过滤切换为文献元数据（作者、年份、会议、章节、专题标签 `tag_ids`），补齐中英跨语种关键词检索与全库目录盘点能力。
3. **Harness 深度融合与防幻觉**：将核心检索管线封装为多模态检索工具接入 Shed 主循环；建立短句柄引用表与生成后引文核查；升级 `ContextManager` 支持多模态历史工具结果免费层压缩与文献专用摘要模板。
4. **Web 阅读工作台与评测体系**：新增 FastAPI + 快照式 SSE 后端与双栏 PDF 阅读器（支持点击引用跳页高亮、划词追问与检索过程追踪），并建立文献检索离线评测集用于实证调优。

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

安装 RAG 扩展依赖（`asyncpg`、`jieba`、`packaging`）：

```bash
uv sync --locked --extra rag
```

复制 [`.env.example`](.env.example) 为 `.env` 并填写 PostgreSQL 与 Elasticsearch 8 连接信息，随后使用 [`search_result_schema.sql`](src/shed_agent/RAG/sql/search_result_schema.sql) 初始化 PostgreSQL 表结构。

## 测试与代码检查

```bash
# Python 单元测试（含 core / llm / agent / RAG）
uv run pytest

# TUI 前端测试
npm test

# 代码规范检查
uv run ruff check .
```

## 目录导览

| 路径 | 说明 |
| --- | --- |
| [`src/shed_llm/`](src/shed_llm) | 多供应商 LLM 流式客户端、多模态输入与鉴权管理 |
| [`src/shed_core/`](src/shed_core) | 异步 Agent 循环、上下文预算管理、会话树、Hooks 与记忆仓储 |
| [`src/shed_agent/agent.py`](src/shed_agent/agent.py) | Agent 门面装配、权限门禁与 `.mcp.json` 自动加载 |
| [`src/shed_agent/RAG/container.py`](src/shed_agent/RAG/container.py) | PostgreSQL / Elasticsearch 资源容器与检索服务装配入口 |
| [`src/shed_agent/RAG/hybrid_search_service.py`](src/shed_agent/RAG/hybrid_search_service.py) | 混合检索、加权 RRF 融合、图文重排与上下文回填主入口 |
| [`src/shed_agent/RAG/session_knowledge_qa.py`](src/shed_agent/RAG/session_knowledge_qa.py) | WeKnora 风格事件流水线编排与兜底服务 |
| [`shed-tui/`](shed-tui) | Node.js / TypeScript 终端交互界面 |
