import asyncio
from typing import Protocol

from duckduckgo_search import DDGS

from cloud_evidence.schemas import SearchHit


class SearchProvider(Protocol):
    """Interface for web search backends (real DuckDuckGo or test mock)."""

    async def search(self, query: str, max_results: int = 5) -> list[SearchHit]: ...


class DuckDuckGoSearchProvider:
    """Free live web search using DuckDuckGo inside a worker thread."""

    @staticmethod
    def _sync_search(query: str, max_results: int) -> list[SearchHit]:
        hits: list[SearchHit] = []
        with DDGS() as ddgs:
            results = ddgs.text(keywords=query, max_results=max_results)
            for item in results:
                url = (item.get("href") or "").strip()
                title = (item.get("title") or url).strip()
                snippet = (item.get("body") or "").strip()
                if url:
                    hits.append(SearchHit(title=title, url=url, snippet=snippet))
        return hits

    async def search(self, query: str, max_results: int = 5) -> list[SearchHit]:
        """Run blocking DuckDuckGo HTTP calls off the main async event loop."""
        try:
            return await asyncio.to_thread(self._sync_search, query, max_results)
        except Exception:  # noqa: BLE001
            return []