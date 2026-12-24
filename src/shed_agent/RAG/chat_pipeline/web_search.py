"""检索阶段的外部联网搜索提供商协议与检索证据标准化转换。

在文献深度调研需要补充外部网页资料（如 OpenReview 评审、技术博客、arXiv 摘要页）时，
本模块定义可插拔的联网搜索客户端协议，并将异构提供商返回的 ``WebSearchResult``
统一转换为带有 ``MatchType.WEB_SEARCH``、基准得分 ``0.6`` 及标准 RFC 3339 发布时间的
``SearchResult``，使其能够与本地文献库命中无缝进入同一重排与合并流水线。
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

from ..retrieval.retriever import MatchType
from ..retrieval.search import SearchResult

# 联网搜索未显式指定条数时的默认最大返回结果数。
DEFAULT_WEB_SEARCH_MAX_RESULTS = 10


# ---------------------------------------------------------------------------
# 联网搜索请求、原始结果模型与提供商协议
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class WebSearchRequest:
    """向外部联网搜索引擎发起单次查询的参数对象。"""

    query: str
    max_results: int = DEFAULT_WEB_SEARCH_MAX_RESULTS
    include_date: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class WebSearchResult:
    """外部联网搜索提供商返回的单条原始网页命中记录。"""

    title: str = ""
    url: str = ""
    snippet: str = ""
    content: str = ""
    source: str = ""
    published_at: datetime | None = None


class WebSearchClient(Protocol):
    """具体联网搜索提供商客户端协议。"""

    async def search(self, request: WebSearchRequest) -> Sequence[WebSearchResult | None]:
        """执行联网检索并返回原始网页命中列表。"""
        ...


class WebSearchService(Protocol):
    """按提供商 ID 解析可用 ``WebSearchClient`` 实例的注册服务协议。"""

    async def resolve(self, provider_id: str) -> WebSearchClient:
        """根据配置中的 ``provider_id`` 解析对应的联网检索客户端。"""
        ...


# ---------------------------------------------------------------------------
# 联网结果向 RAG 统一证据模型转换入口
# ---------------------------------------------------------------------------


def convert_web_search_results(
    rows: Sequence[WebSearchResult | None], *, seq_func: Callable[[int], int] | None = None,
) -> list[SearchResult]:
    """将原始联网命中转换为标准化 ``SearchResult`` 列表（跳过 ``None`` 占位项）。

    时间戳处理：
        - 无时区信息的 ``published_at`` 默认视为 UTC；
        - 存在非整分钟偏移的时区换算至 UTC，以确保输出的 ``published_at`` 严格符合 RFC 3339。
    """
    results = []
    for index, row in enumerate(rows):
        if row is None:
            continue
        chunk_id = row.url or f"web_search_{index}"
        content = "\n\n".join(filter(None, (row.title, row.snippet, row.content)))
        metadata = {"url": row.url, "source": row.source, "title": row.title, "snippet": row.snippet}
        if row.published_at is not None:
            published_at = row.published_at
            offset = published_at.utcoffset()
            if offset is None:
                published_at = published_at.replace(tzinfo=timezone.utc)
            elif offset % timedelta(minutes=1):
                # RFC 3339 仅允许整分钟粒度的时区偏移，含秒级偏移时统一归一化为 UTC。
                published_at = published_at.astimezone(timezone.utc)
            timestamp = published_at.isoformat(timespec="seconds")
            metadata["published_at"] = timestamp[:-6] + "Z" if timestamp.endswith("+00:00") else timestamp
        results.append(SearchResult(
            id=chunk_id, knowledge_id=chunk_id, content=content, knowledge_title=row.title, end_at=len(content),
            seq=1 if seq_func is None else seq_func(index), score=0.6, match_type=MatchType.WEB_SEARCH,
            sub_chunk_id=(), metadata=metadata,
            chunk_type="web_search", knowledge_source="web_search",
        ))
    return results
