import asyncio
import time

import httpx
from bs4 import BeautifulSoup

from cloud_evidence.schemas import FetchedSource, SearchHit


def _extract_clean_text(html: str, max_chars: int) -> str:
    """Strip scripts/navigation and return compact readable text."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return text[:max_chars]


class PageFetcher:
    """Concurrent async webpage downloader with Semaphore limits and TTL caching."""

    def __init__(
        self,
        *,
        concurrency: int = 4,
        timeout_seconds: int = 10,
        cache_ttl_seconds: int = 300,
        max_chars_per_source: int = 3500,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.concurrency = concurrency
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self.max_chars_per_source = max_chars_per_source
        self.transport = transport
        self._cache: dict[str, tuple[float, str]] = {}

    def _get_cached(self, url: str) -> str | None:
        entry = self._cache.get(url)
        if not entry:
            return None
        cached_at, text = entry
        if (time.monotonic() - cached_at) > self.cache_ttl_seconds:
            self._cache.pop(url, None)
            return None
        return text

    async def _fetch_one(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        source_id: str,
        hit: SearchHit,
    ) -> FetchedSource:
        cached_text = self._get_cached(hit.url)
        if cached_text is not None:
            return FetchedSource(
                source_id=source_id,
                title=hit.title,
                url=hit.url,
                excerpt=cached_text,
                fetch_status="ok",
            )

        async with semaphore:
            try:
                resp = await client.get(hit.url, follow_redirects=True)
                content_type = resp.headers.get("content-type", "")
                if resp.status_code == 200 and "html" in content_type.lower():
                    cleaned = _extract_clean_text(resp.text, self.max_chars_per_source)
                    if cleaned:
                        self._cache[hit.url] = (time.monotonic(), cleaned)
                        return FetchedSource(
                            source_id=source_id,
                            title=hit.title,
                            url=hit.url,
                            excerpt=cleaned,
                            fetch_status="ok",
                        )
            except httpx.HTTPError:
                pass

        if hit.snippet:
            return FetchedSource(
                source_id=source_id,
                title=hit.title,
                url=hit.url,
                excerpt=hit.snippet[: self.max_chars_per_source],
                fetch_status="snippet_only",
            )

        return FetchedSource(
            source_id=source_id,
            title=hit.title,
            url=hit.url,
            excerpt="",
            fetch_status="failed",
        )

    async def fetch_sources(self, hits: list[SearchHit]) -> list[FetchedSource]:
        """Deduplicate URLs and fetch pages concurrently."""
        unique_hits: list[SearchHit] = []
        seen_urls: set[str] = set()
        for hit in hits:
            if hit.url not in seen_urls:
                seen_urls.add(hit.url)
                unique_hits.append(hit)

        if not unique_hits:
            return []

        semaphore = asyncio.Semaphore(self.concurrency)
        headers = {"User-Agent": "CloudEvidenceBot/0.1 (+learning-project)"}
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            headers=headers,
            transport=self.transport,
        ) as client:
            tasks = [
                self._fetch_one(client, semaphore, f"S{idx}", hit)
                for idx, hit in enumerate(unique_hits, start=1)
            ]
            return list(await asyncio.gather(*tasks))