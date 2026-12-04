"""Search-stage web provider contract and conversion to retrieval evidence."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

from ..retriever import MatchType
from ..search import SearchResult

DEFAULT_WEB_SEARCH_MAX_RESULTS = 10


@dataclass(frozen=True, slots=True, kw_only=True)
class WebSearchRequest:
    query: str
    max_results: int = DEFAULT_WEB_SEARCH_MAX_RESULTS
    include_date: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class WebSearchResult:
    title: str = ""
    url: str = ""
    snippet: str = ""
    content: str = ""
    source: str = ""
    published_at: datetime | None = None


class WebSearchClient(Protocol):
    async def search(self, request: WebSearchRequest) -> Sequence[WebSearchResult | None]: ...


class WebSearchService(Protocol):
    async def resolve(self, provider_id: str) -> WebSearchClient: ...


def convert_web_search_results(
    rows: Sequence[WebSearchResult | None], *, seq_func: Callable[[int], int] | None = None,
) -> list[SearchResult]:
    """Convert hits, using UTC for provider timestamps without a timezone."""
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
                # RFC 3339 only permits offsets in whole minutes.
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
