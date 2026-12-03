import httpx
from fastapi.testclient import TestClient

from cloud_evidence.api import app, get_fetcher, get_judge, get_search_provider
from cloud_evidence.fetcher import PageFetcher
from cloud_evidence.researcher import run_evidence_research
from cloud_evidence.schemas import (
    Citation,
    EvidenceSynthesis,
    FetchedSource,
    QueryPlan,
    SearchHit,
    Verdict,
    VerifiedClaim,
)


class FakeSearchProvider:
    def __init__(self, hits: list[SearchHit]) -> None:
        self._hits = hits

    async def search(self, query: str, max_results: int = 5) -> list[SearchHit]:
        return self._hits[:max_results]


class FakeJudge:
    def __init__(self, *, fabricate_fake_citation: bool = False) -> None:
        self.fabricate_fake_citation = fabricate_fake_citation
        self.synthesize_called = False

    async def plan_queries(self, question: str) -> tuple[QueryPlan, int]:
        return QueryPlan(queries=["redis 7.2 license change"]), 25

    async def synthesize(
        self, question: str, sources: list[FetchedSource]
    ) -> tuple[EvidenceSynthesis, int]:
        self.synthesize_called = True
        citations = [
            Citation(
                source_id="S1",
                url="https://example.com/redis-news",
                quote="Redis 7.4 switched to dual source-available licenses.",
            )
        ]
        if self.fabricate_fake_citation:
            citations = [
                Citation(
                    source_id="S99",
                    url="https://fake.invalid/hallucinated",
                    quote="Made up quote",
                )
            ]
        return (
            EvidenceSynthesis(
                summary="Grounded summary from retrieved web page.",
                overall_verdict=Verdict.SUPPORTED,
                claims=[
                    VerifiedClaim(
                        claim="Redis changed licensing in 7.4.",
                        verdict=Verdict.SUPPORTED,
                        explanation="Verified against S1.",
                        citations=citations,
                    )
                ],
                information_gaps=[],
            ),
            75,
        )


def _mock_transport(counter: dict[str, int]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        counter["calls"] += 1
        if str(request.url) == "https://example.com/redis-news":
            html = (
                "<html><head><script>alert(1)</script></head>"
                "<body><p>Redis 7.4 switched to dual source-available licenses.</p></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(403, text="Forbidden")

    return httpx.MockTransport(handler)


async def test_page_fetcher_cleans_html_falls_back_and_caches() -> None:
    calls = {"calls": 0}
    fetcher = PageFetcher(transport=_mock_transport(calls), cache_ttl_seconds=60)
    hits = [
        SearchHit(title="Redis News", url="https://example.com/redis-news", snippet="snippet 1"),
        SearchHit(title="Blocked Site", url="https://blocked.test/doc", snippet="fallback snippet"),
    ]

    first = await fetcher.fetch_sources(hits)
    assert first[0].fetch_status == "ok"
    assert "alert(1)" not in first[0].excerpt
    assert "dual source-available licenses" in first[0].excerpt
    assert first[1].fetch_status == "snippet_only"
    assert first[1].excerpt == "fallback snippet"
    assert calls["calls"] == 2

    # Second fetch for S1 should hit TTL cache without a new HTTP call
    second = await fetcher.fetch_sources([hits[0]])
    assert second[0].fetch_status == "ok"
    assert calls["calls"] == 2


async def test_research_strips_fabricated_citations() -> None:
    calls = {"calls": 0}
    fetcher = PageFetcher(transport=_mock_transport(calls))
    search = FakeSearchProvider(
        [SearchHit(title="Redis News", url="https://example.com/redis-news", snippet="s1")]
    )
    judge = FakeJudge(fabricate_fake_citation=True)

    res = await run_evidence_research(
        "Did Redis change its license?",
        search_provider=search,
        fetcher=fetcher,
        judge=judge,
    )

    assert res.report.claims[0].citations == []
    assert res.report.claims[0].verdict == Verdict.INSUFFICIENT_EVIDENCE


async def test_research_refuses_when_no_sources_found() -> None:
    judge = FakeJudge()
    fetcher = PageFetcher(transport=_mock_transport({"calls": 0}))
    search = FakeSearchProvider([])

    res = await run_evidence_research(
        "Verify unknown internal product specs",
        search_provider=search,
        fetcher=fetcher,
        judge=judge,
    )

    assert res.report.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert judge.synthesize_called is False


def test_api_research_endpoint_offline() -> None:
    calls = {"calls": 0}
    app.dependency_overrides[get_search_provider] = lambda: FakeSearchProvider(
        [SearchHit(title="Redis News", url="https://example.com/redis-news", snippet="s1")]
    )
    app.dependency_overrides[get_fetcher] = lambda: PageFetcher(transport=_mock_transport(calls))
    app.dependency_overrides[get_judge] = lambda: FakeJudge()

    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200

        resp = client.post("/research", json={"question": "Did Redis change its license?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["report"]["overall_verdict"] == "supported"
        assert body["report"]["claims"][0]["citations"][0]["source_id"] == "S1"
        assert body["total_tokens"] == 100
    finally:
        app.dependency_overrides.clear()