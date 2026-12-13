"""CLI entry point for Talent Market Scout (interrupt/resume + `--out` export)."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from talent_scout.config import RECURSION_LIMIT, get_settings
from talent_scout.graph.builder import build_graph
from talent_scout.logging_setup import setup_logging
from talent_scout.schemas.request import HiringRequest, Seniority, WorkMode


def _prompt_clarification(payload: dict[str, Any]) -> dict[str, Any]:
    """Display clarification questions in the terminal and collect user answers."""
    print(f"\n--- Clarification Needed (Round {payload.get('round', 1)}) ---")
    answers: dict[str, str] = {}
    for q in payload.get("questions", []):
        qid = q["id"]
        print(f"\n[{qid}] {q['question']}")
        options = q.get("options") or []
        for idx, opt in enumerate(options, start=1):
            print(f"  {idx}. {opt}")
        raw = input("Your answer (number or text): ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            answers[qid] = options[int(raw) - 1]
        else:
            answers[qid] = raw
    return {"answers": answers}


def _prompt_plan_review(payload: dict[str, Any]) -> dict[str, Any]:
    """Display the generated search plan and ask for approval."""
    plan = payload.get("plan", {})
    print("\n--- Search Plan Review ---")
    print(f"Title variants : {plan.get('title_variants')}")
    print(f"Country / Where: {plan.get('country_code')} / {plan.get('where') or '(country-wide)'}")
    print(f"Target postings: {plan.get('target_postings')}")
    input("Press Enter to approve plan...")
    return {"action": "approve"}


def write_outputs(out_dir: Path, request: HiringRequest, state: dict[str, Any]) -> None:
    """Write `brief.json`, `brief.md`, `request.json`, and `questions.json` to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = state["brief"]
    markdown = state["brief_markdown"]
    qa_log = state.get("qa_log", [])

    (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(markdown, encoding="utf-8")
    (out_dir / "request.json").write_text(request.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "questions.json").write_text(
        json.dumps([q.model_dump(mode="json") for q in qa_log], indent=2),
        encoding="utf-8",
    )


def run_cli(
    argv: list[str] | None = None,
    *,
    llm: Any = None,
    search_tool: Any = None,
) -> int:
    """Parse CLI arguments, run the graph, handle interrupts, and optionally write `--out`."""
    parser = argparse.ArgumentParser(description="Joveo Talent Market Scout Agent CLI")
    parser.add_argument("--role", default="", help="Target job role")
    parser.add_argument("--location", default="", help="Target city, region, or country")
    parser.add_argument("--seniority", default="any", choices=[s.value for s in Seniority])
    parser.add_argument("--work-mode", default="any", choices=[w.value for w in WorkMode])
    parser.add_argument("--currency", default=None, help="3-letter ISO currency code (e.g. USD, INR)")
    parser.add_argument("--target", type=int, default=150, help="Target postings (30-500)")
    parser.add_argument("--review-plan", action="store_true", help="Pause to review the search plan")
    parser.add_argument("--out", default=None, help="Directory to write brief.json, brief.md, request.json, questions.json")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(
        settings.log_level,
        secrets=(settings.adzuna_app_id, settings.adzuna_app_key, settings.google_api_key),
    )

    request = HiringRequest(
        role=args.role,
        location=args.location,
        seniority=Seniority(args.seniority),
        work_mode=WorkMode(args.work_mode),
        currency=args.currency,
        target_postings=args.target,
    )

    graph = build_graph(llm=llm, search_tool=search_tool)
    thread_id = str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }

    out = graph.invoke({"request": request, "review_plan": args.review_plan}, config)
    while "__interrupt__" in out:
        payload = out["__interrupt__"][0].value
        if isinstance(payload, dict) and payload.get("type") == "plan_review":
            resume_val = _prompt_plan_review(payload)
        else:
            resume_val = _prompt_clarification(payload)
        out = graph.invoke(Command(resume=resume_val), config)

    if out.get("failure"):
        print(f"\nRun failed: {out['failure']}")
        return 1

    if args.out and out.get("brief") is not None:
        out_path = Path(args.out)
        write_outputs(out_path, request, out)
        print(f"\nWrote outputs to {out_path}")
    elif out.get("brief_markdown"):
        print("\n" + out["brief_markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
