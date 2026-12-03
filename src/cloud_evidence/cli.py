import argparse
import asyncio
import sys

from cloud_evidence.researcher import MissingAPIKeyError, run_evidence_research


async def _run(question: str, max_sources: int, as_json: bool) -> None:
    result = await run_evidence_research(question, max_sources=max_sources)

    if as_json:
        print(result.model_dump_json(indent=2))
        return

    print(f"\nQuestion: {result.question}")
    print(f"Queries:  {result.queries_used}")
    print(f"Verdict:  {result.report.overall_verdict.value.upper()}")
    print(f"Latency:  {result.latency_ms} ms | Tokens: {result.total_tokens}\n")
    print(f"Summary:\n{result.report.summary}\n")

    if result.report.claims:
        print("Verified Claims:")
        for idx, item in enumerate(result.report.claims, start=1):
            print(f"  {idx}. [{item.verdict.value}] {item.claim}")
            print(f"     {item.explanation}")
            for cit in item.citations:
                print(f'     -> [{cit.source_id}] {cit.url} ("{cit.quote}")')

    if result.report.information_gaps:
        print("\nInformation Gaps:")
        for gap in result.report.information_gaps:
            print(f"  - {gap}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify tech, pricing, or CVE claims with cited web evidence."
    )
    parser.add_argument("question", help="Claim or question to verify.")
    parser.add_argument("--max-sources", type=int, default=5, help="Max URLs to fetch.")
    parser.add_argument("--json", action="store_true", help="Print full JSON response.")
    args = parser.parse_args()

    try:
        asyncio.run(_run(args.question, args.max_sources, args.json))
    except MissingAPIKeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()