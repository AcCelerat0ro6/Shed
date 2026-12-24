"""文献分块器产出、PostgreSQL 写入分块与检索索引窗口之间的模型契约与转换逻辑。

本模块是学术文献从“解析后的 Markdown 与定位索引”迈向“PostgreSQL 持久化与 ES 8 检索写入”的桥梁：
1. **领域写入模型**：定义带解析代次与画像字段的 ``Knowledge``、映射至 ``chunks`` 表的
   ``StoredChunk``，以及承载切分结果与批处理参数的 ``ParsedChunk`` / ``ParsedParentChunk`` /
   ``ProcessChunksOptions``；
2. **三步核心转换流水线**：
   - ``split_document``：在规范化换行符的同时重建源码定位索引，执行平铺或父子分块，并将
     原件哈希 ``source_hash`` 绑定至每一段正文和待处理图表坐标；
   - ``build_chunks``：清理非法 UTF-8 字节、滤除空白块、建立父子引用与平铺/父块双向邻接链；
   - ``build_index_window``：按检索索引格式拼接文献标题前缀、章节上下文面包屑与正文内容，
     同时保持 PostgreSQL 中原文与标题路径的独立存储。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from uuid import uuid4

from ..chunker import ChildChunk, Chunk, normalize_line_endings, split, split_parent_child
from ..chunker.models import TRIM_SPACE
from ..ingest.document_source import clean_invalid_utf8
from ..ingest.image_resolver import ResolvedDocument
from ..ingest.knowledge import Knowledge as DocumentKnowledge
from ..ingest.knowledge_process_config import (
    ChunkingConfig,
    build_parent_child_configs,
    build_splitter_config_from_chunking,
)
from ..ingest.models import StoredImage
from ..ingest.source_index import build_source_index
from ..retrieval.retriever import IndexInfo, SourceType
from ..retrieval.search import SourceLocators

# 分块索引完成状态码（对应 chunks.status）。
CHUNK_STATUS_INDEXED = 2
# 默认推荐参与检索的标志位（对应 chunks.flags）。
CHUNK_FLAG_RECOMMENDED = 1


# ---------------------------------------------------------------------------
# 1. 写入侧核心领域模型
# ---------------------------------------------------------------------------
@dataclass(slots=True, kw_only=True)
class Knowledge(DocumentKnowledge):
    """写入侧扩展文献记录模型。

    在转换层 ``DocumentKnowledge`` 基础上增加摘要状态、本地重解析代次（``0`` 表示尚未启动解析）、
    后处理待结算子任务计数及结构化文献画像字段。
    """

    summary_status: str = "none"
    parse_attempt: int = 0
    pending_subtasks_count: int = 0
    profile: dict[str, object] | None = None


@dataclass(slots=True, kw_only=True)
class StoredChunk:
    """与 PostgreSQL ``chunks`` 表直接对应的可写分块模型。

    独立于检索侧只读 ``SearchChunk``，涵盖正文、父块、图表 OCR/图注/图像向量子块及摘要块的
    完整元数据、双向邻接链与源码定位坐标。
    """

    id: str = field(default_factory=lambda: str(uuid4()))
    knowledge_id: str
    knowledge_base_id: str
    content: str
    chunk_index: int
    start_at: int
    end_at: int
    chunk_type: str = "text"
    context_header: str = ""
    is_enabled: bool = True
    parent_chunk_id: str = ""
    pre_chunk_id: str = ""
    next_chunk_id: str = ""
    source_locators: SourceLocators = ()
    source_content: str = ""
    content_revision: int = 0
    index_status: str = "ready"
    status: int = 0
    image_info: str = ""
    metadata: dict[str, object] | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    flags: int = CHUNK_FLAG_RECOMMENDED

    def embedding_content(self) -> str:
        """生成带章节面包屑前缀的向量化与全文索引文本。"""
        return Chunk(content=self.content, context_header=self.context_header).embedding_content()


@dataclass(slots=True, kw_only=True)
class ParsedImage:
    """旧版解析器内嵌图片元信息结构；新入库流程统一使用 ``StoredImage``。"""

    url: str = ""
    caption: str = ""
    ocr_text: str = ""
    original_url: str = ""
    start: int = 0
    end: int = 0


@dataclass(slots=True)
class ParsedChunk(ChildChunk):
    """分块器产出的待入库正文子块，附加源码定位坐标、兼容图片字段与回填后的分块 UUID。"""

    source_locators: SourceLocators = ()
    images: Sequence[ParsedImage] = ()
    chunk_id: str = ""


@dataclass(slots=True)
class ParsedParentChunk(Chunk):
    """父子分块模式下的大粒度父块结构，保留对应原文段落的 ``source_locators``。"""

    source_locators: SourceLocators = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class ProcessChunksOptions:
    """分块入库阶段的可选增强参数（派生问题、多模态图表、父块集合与解析元数据）。"""

    enable_question_generation: bool = False
    question_count: int = 0
    enable_multimodel: bool = False
    stored_images: Sequence[StoredImage] = ()
    parent_chunks: Sequence[ParsedParentChunk] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 2. 分块切分、持久化行组装与索引窗口构建
# ---------------------------------------------------------------------------
def split_document(
    document: ResolvedDocument, config: ChunkingConfig, *, source_hash: str = "",
) -> tuple[list[ParsedChunk], list[ParsedParentChunk], tuple[StoredImage, ...]]:
    """对已解析文献执行自适应分块，并同步对齐换行符、源码定位坐标与待处理图表清单。

    当换行符规范化改变了正文偏移时，先重建 ``source_index``，避免用规范化后的字符区间
    错位回查旧文本页码；若提供 ``source_hash``，则将其统一写入所有定位器以强化引文溯源。
    """
    text = normalize_line_endings(document.markdown_content)
    index, images = document.source_index, document.images
    if text != document.markdown_content and document.source_blocks:
        index, images = build_source_index(document.markdown_content, document.source_blocks, text, images)

    def bind_hash(items: SourceLocators) -> SourceLocators:
        if not source_hash:
            return items
        return tuple(loc if loc.source_hash == source_hash else replace(loc, source_hash=source_hash) for loc in items)

    def locators(chunk: Chunk) -> SourceLocators:
        return bind_hash(index.locators(chunk.start, chunk.end)) if index else ()

    base = build_splitter_config_from_chunking(config)
    parents = []
    parts: Sequence[Chunk]
    if config.enable_parent_child:
        result = split_parent_child(text, *build_parent_child_configs(config, base))
        parts = result.children
        parents = [
            ParsedParentChunk(content=p.content, seq=p.seq, start=p.start, end=p.end, source_locators=locators(p))
            for p in result.parents
        ]
    else:
        parts = split(text, base)
    children = [
        ParsedChunk(content=c.content, context_header=c.context_header, seq=c.seq, start=c.start, end=c.end,
                    parent_index=c.parent_index if isinstance(c, ChildChunk) else -1, source_locators=locators(c))
        for c in parts
    ]
    return children, parents, tuple(
        replace(image, source_locators=bind_hash(image.source_locators)) for image in images if not image.skip_multimodal
    )


def build_chunks(
    knowledge: DocumentKnowledge, chunks: Sequence[ParsedChunk], parents: Sequence[ParsedParentChunk] = (),
) -> tuple[list[StoredChunk], list[StoredChunk]]:
    """将解析分块与可选父块组装为 PostgreSQL 可写行列表。

    规则说明：
    1. 对全部文本字段执行非法 UTF-8 字节清洗，跳过纯空白正文块并回填有效块的 ``chunk_id``；
    2. 父块按输入数组位置与子块 ``parent_index`` 绑定，正文子块按 ``chunk_index`` 升序排列；
    3. 存在父块时仅为父块建立前后邻接链，平铺模式下为正文块建立双向邻接链，供检索阶段上下文合并使用。

    返回 ``(all_rows, text_chunks)``：前者含父块与正文块用于入库，后者仅含正文块用于写入检索索引。
    """
    def row(part: ParsedChunk | ParsedParentChunk, kind: str) -> StoredChunk:
        return StoredChunk(
            knowledge_id=knowledge.id, knowledge_base_id=knowledge.knowledge_base_id,
            content=part.content, chunk_index=part.seq, start_at=part.start, end_at=part.end,
            chunk_type=kind, source_locators=part.source_locators,
        )

    parent_rows = []
    for parent in parents:
        parent.content = clean_invalid_utf8(parent.content)
        parent_rows.append(row(parent, "parent_text"))
    texts = []
    for part in chunks:
        part.chunk_id = ""
        part.context_header = clean_invalid_utf8(part.context_header)
        for image in part.images:
            image.url = clean_invalid_utf8(image.url)
            image.caption = clean_invalid_utf8(image.caption)
            image.ocr_text = clean_invalid_utf8(image.ocr_text)
            image.original_url = clean_invalid_utf8(image.original_url)
        part.content = clean_invalid_utf8(part.content)
        if not part.content.strip(TRIM_SPACE):
            continue
        chunk = row(part, "text")
        chunk.context_header = part.context_header
        if 0 <= part.parent_index < len(parent_rows):
            chunk.parent_chunk_id = parent_rows[part.parent_index].id
        part.chunk_id = chunk.id
        texts.append(chunk)

    texts.sort(key=lambda c: c.chunk_index)
    chain = parent_rows or texts
    for left, right in zip(chain, chain[1:]):
        left.next_chunk_id, right.pre_chunk_id = right.id, left.id
    rows = sorted(parent_rows + texts, key=lambda c: c.chunk_index) if parent_rows else texts
    return rows, texts


def build_index_window(knowledge: DocumentKnowledge, texts: Sequence[StoredChunk]) -> list[IndexInfo]:
    """将一批正文分块构造为待写入检索引擎的 ``IndexInfo`` 窗口。

    文献标题前缀仅拼入索引文本以增强跨论文检索区分度，PostgreSQL 中的原文与章节路径字段
    仍保持独立存储，不污染引用展示文本。
    """
    title = clean_invalid_utf8(knowledge.title).strip(TRIM_SPACE)
    prefix = title + "\n" if title else ""
    return [
        IndexInfo(content=prefix + c.embedding_content(), source_id=c.id, source_type=SourceType.CHUNK,
                  chunk_id=c.id, knowledge_id=knowledge.id, knowledge_base_id=knowledge.knowledge_base_id,
                  knowledge_type=knowledge.type, is_enabled=c.is_enabled)
        for c in texts
    ]
