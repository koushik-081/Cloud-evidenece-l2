# Layer 2 — CloudEvidence (`ai-l2-research-evidence`)

Part of an 8-layer AI Engineering progression. **Layer 2** adds **grounded live web research with strict source citations** so the system never answers cloud, pricing, or CVE security questions from stale model memory.

## Pipeline Architecture
```text
Question ──► [1. Query Planner] ──► [2. DuckDuckGo Search] ──► [3. Async Fetcher + TTL Cache]
                                                                          │
Question + Numbered Sources ([S1], [S2], ...) ◄───────────────────────────┘
         │
         ▼
[4. Grounded Synthesis + Citation Guard] ──► Claim-vs-Evidence Report + Citations
```

## What This Layer Teaches
- **Free Live Web Search:** `duckduckgo-search` executed off the async event loop via `asyncio.to_thread`
- **Concurrent Backend Fetching:** `httpx.AsyncClient` + `asyncio.gather` + `asyncio.Semaphore` + in-memory TTL cache
- **HTML Extraction & Graceful Degradation:** `BeautifulSoup` strips scripts/navbars and falls back to search snippets when sites return `403` or timeout
- **Anti-Hallucination Guardrails:** Refuses (`insufficient_evidence`) when no sources are retrieved and deterministically strips fabricated citation IDs

## Quick Start

```bash
uv sync
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

### Run Offline Linter & Tests
```bash
uv run ruff check .
uv run pytest -v
```

### Run Live Web Fact-Check (CLI)
```bash
uv run python -m cloud_evidence.cli "Verify Redis 7.4 license change and any recent critical Redis CVEs"
```

### Run FastAPI Server
```bash
uv run uvicorn cloud_evidence.api:app --reload
# Open http://127.0.0.1:8000/docs