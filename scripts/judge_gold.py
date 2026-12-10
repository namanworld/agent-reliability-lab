"""M3.3: build a gold set from stored answers, then measure the judge against it.

    # 1. Export the answers ARL stored (keep_answers) as unlabelled gold items:
    uv run python scripts/judge_gold.py export evals/suites/judge_pulse.yaml \
        --db traces/arl.db --out traces/gold_unlabelled.jsonl

    # 2. Label every fact of every item BY HAND, before looking at any judge output:
    #    fill "human": {"F1": "supported", ...}. Add constructed and adversarial items
    #    (format: src/arl/judge_gold.py). Then save the file, e.g. evals/judge_gold/pulse.jsonl

    # 3. Judge every item N times and compare with your labels (calls the API: N x items calls):
    uv run python scripts/judge_gold.py eval evals/judge_gold/pulse.jsonl \
        --model claude-sonnet-5-5 --repeats 5

Step 3 prints each metric with its n, and the PROPOSED go/no-go gates (design doc 7.6).
Nothing is stored: this measures the judge, it doesn't judge runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from arl.judge import JudgeClient, Judgment, build_prompt, new_boundary, parse_judgment
from arl.judge_gold import GoldError, gate_results, gold_metrics, load_gold
from arl.store import TraceStore
from arl.suite import JudgeSpec, load_suite


def export(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite.read_text(encoding="utf-8"))
    cases = {case.id: case for case in suite.cases if case.facts}
    if not cases:
        print("no case in this suite has facts", file=sys.stderr)
        return 4
    store = TraceStore(args.db)
    try:
        answers = store.answers_for_cases(sorted(cases))
    finally:
        store.close()
    lines = []
    for answer in answers:
        if answer.truncated or not answer.text.strip():
            continue
        case = cases[answer.case_id]
        lines.append(json.dumps({
            "id": f"{answer.case_id}-{answer.run_id}",
            "kind": "real",
            "question": case.question,
            "facts": [{"id": f.id, "text": f.text} for f in case.facts],
            "answer": answer.text,
            "human": {},
        }))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"exported {len(lines)} answers to {args.out}: label them before running eval")
    return 0


async def judge_all(items, client: JudgeClient, repeats: int):
    judged = {}
    for item in items:
        judged[item.id] = []
        for _ in range(repeats):
            message = build_prompt(item.question, item.facts, item.answer, new_boundary(item.answer))
            reply = await client.call(message)
            if reply.error is not None:
                judged[item.id].append(Judgment("abstain", reply.error, ()))
            else:
                judged[item.id].append(parse_judgment(reply.tool_input, item.facts, item.answer))
        verdicts = ", ".join(j.verdict for j in judged[item.id])
        print(f"{item.id}  human {item.human_verdict}  judge {verdicts}")
    return judged


def evaluate(args: argparse.Namespace) -> int:
    try:
        items = load_gold(args.gold)
    except (OSError, GoldError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 4
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        print("usage error: ANTHROPIC_API_KEY is not set", file=sys.stderr)
        return 4
    print(f"{len(items)} items x {args.repeats} repeats = {len(items) * args.repeats} judge calls")
    client = JudgeClient(JudgeSpec(args.model, args.timeout_s, args.max_tokens), api_key=key,
                         upstream=args.upstream)
    judged = asyncio.run(judge_all(items, client, args.repeats))
    metrics = gold_metrics(items, judged)
    kinds = {kind: sum(item.kind == kind for item in items) for kind in ("real", "constructed", "adversarial")}
    print(f"\nitems: {kinds}; human verdicts: "
          f"pass {sum(i.human_verdict == 'pass' for i in items)}, "
          f"fail {sum(i.human_verdict == 'fail' for i in items)}")
    for name, rate in metrics.items():
        print(f"{name:<15} {rate}")
    print("\nPROPOSED gates (design doc 7.6; proposals, not facts):")
    for name, rate, gate, ok in gate_results(metrics):
        print(f"{'ok ' if ok else 'NO '} {name:<15} {rate}   gate {gate}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="judge_gold")
    commands = parser.add_subparsers(dest="command", required=True)
    ex = commands.add_parser("export")
    ex.add_argument("suite", type=Path)
    ex.add_argument("--db", type=Path, default=Path("traces/arl.db"))
    ex.add_argument("--out", type=Path, default=Path("traces/gold_unlabelled.jsonl"))
    ev = commands.add_parser("eval")
    ev.add_argument("gold", type=Path)
    ev.add_argument("--model", required=True)
    ev.add_argument("--repeats", type=int, default=5)
    ev.add_argument("--timeout-s", type=float, default=60.0)
    ev.add_argument("--max-tokens", type=int, default=1024)
    ev.add_argument("--upstream", default="https://api.anthropic.com")
    args = parser.parse_args()
    return export(args) if args.command == "export" else evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
