
"""Command-line interface for Talent Market Scout."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from scout.graph import run_scout
from scout.utils.renderer import (
    render_brief_json,
    render_brief_markdown,
)


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _interrupt_value(item: Any) -> dict:
    value = getattr(item, "value", item)
    return value if isinstance(value, dict) else {}


def _resume_from_cli(interrupt_data: dict) -> Any:
    interrupt_type = interrupt_data.get("type")

    if interrupt_type == "clarification":
        questions = interrupt_data.get("questions", [])
        answers = {}

        print("\nClarification required:")
        for question in questions:
            answer = input(f"\n{question}\n> ").strip()
            if answer:
                answers[question] = answer

        return {"answers": answers}

    if interrupt_type == "plan_approval":
        print("\nSearch plan awaiting approval:")
        print(json.dumps(interrupt_data.get("plan", {}), indent=2))

        approved = input("\nApprove this search plan? [Y/n]: ").strip().lower()
        return {"approved": approved not in {"n", "no"}}

    raise ValueError(f"Unsupported interrupt type: {interrupt_type}")


def _export_result(result: dict) -> tuple[Path, Path]:
    brief = result.get("market_brief")

    if brief is None:
        raise RuntimeError("The graph completed without producing a MarketBrief.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / "brief.json"
    markdown_path = OUTPUT_DIR / "brief.md"

    json_path.write_text(
        render_brief_json(brief),
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_brief_markdown(brief),
        encoding="utf-8",
    )

    return json_path, markdown_path


def run_interactive(request: str) -> dict:
    thread_id = str(uuid.uuid4())

    result = run_scout(
        request,
        thread_id=thread_id,
    )

    # Resolve one or more HITL pauses until the graph completes.
    while result.get("__interrupt__"):
        interrupts = result["__interrupt__"]

        if not interrupts:
            break

        resume_payload = _resume_from_cli(
            _interrupt_value(interrupts[0])
        )

        result = run_scout(
            "",
            thread_id=thread_id,
            resume=resume_payload,
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evidence-backed talent market research agent."
    )
    parser.add_argument(
        "--request",
        type=str,
        help='Hiring request, e.g. "Data Analyst, Bangalore".',
    )
    args = parser.parse_args()

    request = args.request or input(
        "Enter a hiring request (e.g. Data Analyst, Bangalore): "
    ).strip()

    if not request:
        parser.error("A non-empty hiring request is required.")

    print("\nStarting Talent Market Scout...\n")

    result = run_interactive(request)
    brief = result.get("market_brief")

    if brief is None:
        raise RuntimeError(
            "No final brief was produced. Inspect the graph result."
        )

    json_path, markdown_path = _export_result(result)

    print("\n" + "=" * 65)
    print("TALENT MARKET SCOUT — COMPLETED")
    print("=" * 65)
    print(f"\nRole: {brief.role}")
    print(f"Location: {brief.location}")
    print(f"Relevant postings: {brief.total_postings}")
    print(f"Hiring outlook: {brief.hiring_outlook}")
    print(f"\n{brief.summary}")
    print("\nTop employers:")
    for employer in brief.top_employers[:5]:
        print(f"  - {employer.employer}: {employer.posting_count}")

    print("\nTop skills:")
    for skill in brief.top_skills[:10]:
        print(
            f"  - {skill.skill}: {skill.posting_count} "
            f"({skill.frequency_pct:.1f}%)"
        )

    print("\nFiles exported:")
    print(f"  JSON: {json_path}")
    print(f"  Markdown: {markdown_path}")


if __name__ == "__main__":
    main()
