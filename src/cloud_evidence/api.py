from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException

from cloud_evidence.config import get_settings
from cloud_evidence.fetcher import PageFetcher
from cloud_evidence.researcher import (
    EvidenceJudge,
    GeminiEvidenceJudge,
    MissingAPIKeyError,
    run_evidence_research,
)
from cloud_evidence.schemas import ResearchRequest, ResearchResponse
from cloud_evidence.search_provider import DuckDuckGoSearchProvider, SearchProvider

app = FastAPI(
    title="CloudEvidence API",
    version="0.1.0",
    description="Layer 2: Evidence-backed web research & fact-checking API.",
)


def get_search_provider() -> SearchProvider:
    return DuckDuckGoSearchProvider()


def get_fetcher() -> PageFetcher:
    settings = get_settings()
    return PageFetcher(
        concurrency=settings.fetch_concurrency,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )


def get_judge() -> EvidenceJudge:
    try:
        return GeminiEvidenceJudge()
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "service": "cloud-evidence"}


@app.post("/research", response_model=ResearchResponse)
async def research_endpoint(
    payload: ResearchRequest,
    search_provider: Annotated[SearchProvider, Depends(get_search_provider)],
    fetcher: Annotated[PageFetcher, Depends(get_fetcher)],
    judge: Annotated[EvidenceJudge, Depends(get_judge)],
) -> ResearchResponse:
    """Verify a cloud, pricing, or CVE question using live web sources."""
    try:
        return await run_evidence_research(
            payload.question,
            max_sources=payload.max_sources,
            search_provider=search_provider,
            fetcher=fetcher,
            judge=judge,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Research failed: {exc}") from exc