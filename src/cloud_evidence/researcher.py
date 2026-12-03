import asyncio
import time
from typing import Protocol, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from cloud_evidence.config import Settings, get_settings
from cloud_evidence.fetcher import PageFetcher
from cloud_evidence.schemas import (
    EvidenceSynthesis,
    FetchedSource,
    QueryPlan,
    ResearchResponse,
    SearchHit,
    Verdict,
)
from cloud_evidence.search_provider import DuckDuckGoSearchProvider, SearchProvider

T = TypeVar("T", bound=BaseModel)


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing."""


class EvidenceJudge(Protocol):
    """Interface for query planning and evidence synthesis."""

    async def plan_queries(self, question: str) -> tuple[QueryPlan, int]: ...

    async def synthesize(
        self, question: str, sources: list[FetchedSource]
    ) -> tuple[EvidenceSynthesis, int]: ...


QUERY_PLANNER_PROMPT = """
You generate focused web search queries to fact-check cloud, pricing, or CVE questions.
Return 1 to 3 concise search queries targeting primary docs, advisories, or pricing pages.
""".strip()

SYNTHESIS_PROMPT = """
You are an evidence-strict technical fact-checker.
Evaluate the user's question ONLY using the provided numbered sources ([S1], [S2], ...).

Strict Rules:
1. NEVER use memory outside the provided sources.
2. Every claim MUST cite valid source IDs (e.g., S1) with exact matching URL and short quote.
3. If sources do NOT contain enough proof, mark verdict as `insufficient_evidence`
   and explain the gap in `information_gaps`.
4. If sources contradict the user's premise or disagree, mark `contradicted` and cite proof.
""".strip()


class GeminiEvidenceJudge:
    """Native google-genai structured judge for planning queries and verifying claims."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.gemini_api_key.strip():
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is missing. Copy .env.example to .env and add your key."
            )
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=self.settings.request_timeout_seconds * 1000
            ),
        )

    def _call_structured_sync(
        self, prompt: str, system_instruction: str, response_model: type[T]
    ) -> tuple[T, int]:
        resp = self._client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=response_model,
            ),
        )
        if not resp.text:
            raise RuntimeError("Gemini returned an empty response.")
        parsed = response_model.model_validate_json(resp.text)
        meta = resp.usage_metadata
        tokens = (getattr(meta, "total_token_count", 0) or 0) if meta else 0
        return parsed, tokens

    async def plan_queries(self, question: str) -> tuple[QueryPlan, int]:
        return await asyncio.to_thread(
            self._call_structured_sync,
            f"Question to verify:\n{question}",
            QUERY_PLANNER_PROMPT,
            QueryPlan,
        )

    async def synthesize(
        self, question: str, sources: list[FetchedSource]
    ) -> tuple[EvidenceSynthesis, int]:
        formatted_sources = "\n\n".join(
            f"[{s.source_id}] {s.title}\nURL: {s.url}\nExcerpt: {s.excerpt}"
            for s in sources
            if s.excerpt
        )
        prompt = f"Question:\n{question}\n\nRetrieved Sources:\n{formatted_sources}"
        return await asyncio.to_thread(
            self._call_structured_sync,
            prompt,
            SYNTHESIS_PROMPT,
            EvidenceSynthesis,
        )


def _enforce_valid_citations(
    report: EvidenceSynthesis, sources: list[FetchedSource]
) -> EvidenceSynthesis:
    """Drop fabricated citation IDs/URLs not present in retrieved sources."""
    source_map = {s.source_id: s.url for s in sources if s.excerpt}
    for claim in report.claims:
        valid = []
        for c in claim.citations:
            if c.source_id in source_map:
                c.url = source_map[c.source_id]
                valid.append(c)
        claim.citations = valid
        if not valid and claim.verdict != Verdict.INSUFFICIENT_EVIDENCE:
            claim.verdict = Verdict.INSUFFICIENT_EVIDENCE
    return report


async def run_evidence_research(
    question: str,
    *,
    max_sources: int = 5,
    search_provider: SearchProvider | None = None,
    fetcher: PageFetcher | None = None,
    judge: EvidenceJudge | None = None,
) -> ResearchResponse:
    """Execute the full Layer 2 pipeline: Plan -> Search -> Fetch -> Grounded Synthesis."""
    start = time.perf_counter()
    settings = get_settings()
    active_search = search_provider or DuckDuckGoSearchProvider()
    active_fetcher = fetcher or PageFetcher(
        concurrency=settings.fetch_concurrency,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )
    active_judge = judge or GeminiEvidenceJudge(settings)

    plan, plan_tokens = await active_judge.plan_queries(question)

    search_tasks = [
        active_search.search(q, max_results=settings.search_max_results)
        for q in plan.queries
    ]
    query_results = await asyncio.gather(*search_tasks)

    all_hits: list[SearchHit] = []
    seen_urls: set[str] = set()
    for hits in query_results:
        for hit in hits:
            if hit.url not in seen_urls:
                seen_urls.add(hit.url)
                all_hits.append(hit)
            if len(all_hits) >= max_sources:
                break
        if len(all_hits) >= max_sources:
            break

    sources = await active_fetcher.fetch_sources(all_hits)
    usable_sources = [s for s in sources if s.excerpt.strip()]

    if not usable_sources:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return ResearchResponse(
            question=question,
            queries_used=plan.queries,
            sources=sources,
            report=EvidenceSynthesis(
                summary="Insufficient evidence: no readable web sources were retrieved.",
                overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
                claims=[],
                information_gaps=["No web pages or snippets could be retrieved."],
            ),
            latency_ms=latency_ms,
            total_tokens=plan_tokens,
        )

    raw_report, synth_tokens = await active_judge.synthesize(question, usable_sources)
    verified_report = _enforce_valid_citations(raw_report, usable_sources)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return ResearchResponse(
        question=question,
        queries_used=plan.queries,
        sources=sources,
        report=verified_report,
        latency_ms=latency_ms,
        total_tokens=plan_tokens + synth_tokens,
    )