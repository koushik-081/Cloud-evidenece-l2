from enum import Enum

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class SearchHit(BaseModel):
    """Raw search result returned by the web search provider."""

    title: str
    url: str
    snippet: str = ""


class FetchedSource(BaseModel):
    """Web page content retrieved and cleaned for grounding."""

    source_id: str = Field(description="Short citation ID such as S1, S2.")
    title: str
    url: str
    excerpt: str = Field(description="Cleaned text excerpt extracted from page or snippet.")
    fetch_status: str = Field(description="ok, snippet_only, or failed.")


class QueryPlan(BaseModel):
    """Decomposed web search queries generated from a user question."""

    queries: list[str] = Field(
        min_length=1,
        max_length=3,
        description="Focused web search queries to gather independent evidence.",
    )


class Citation(BaseModel):
    """Exact evidence reference backing a claim."""

    source_id: str = Field(description="Must match a retrieved source_id like S1.")
    url: str = Field(description="Exact URL of the cited source.")
    quote: str = Field(description="Short supporting or contradicting quote from the excerpt.")


class VerifiedClaim(BaseModel):
    """A single factual claim evaluated strictly against retrieved sources."""

    claim: str
    verdict: Verdict
    explanation: str
    citations: list[Citation] = Field(default_factory=list)


class EvidenceSynthesis(BaseModel):
    """Structured research report grounded strictly in retrieved sources."""

    summary: str = Field(description="Concise summary grounded ONLY in cited sources.")
    overall_verdict: Verdict
    claims: list[VerifiedClaim] = Field(default_factory=list)
    information_gaps: list[str] = Field(
        default_factory=list,
        description="Parts of the question that lack sufficient evidence in the sources.",
    )


class ResearchRequest(BaseModel):
    """API input payload."""

    question: str = Field(
        min_length=8,
        max_length=2000,
        description="Tech, cloud pricing, or CVE claim/question to verify.",
    )
    max_sources: int = Field(default=5, ge=1, le=10)


class ResearchResponse(BaseModel):
    """Full API and CLI output with queries, retrieved sources, and cited report."""

    question: str
    queries_used: list[str]
    sources: list[FetchedSource]
    report: EvidenceSynthesis
    latency_ms: float
    total_tokens: int = 0