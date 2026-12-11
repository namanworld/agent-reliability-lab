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

Step 3 prints each metric with its n (per call and per item), and the PROPOSED go/no-go gates
(design doc 7.6). It also writes every raw judge reply, one JSON line per call, to --dump
(default traces/gold_raw.jsonl, gitignored): the reply as the judge sent it, the verdict ARL
computed, and for bad_quote the exact quote that wasn't found. Read it before changing any check.
Nothing goes into the trace database: this measures the judge, it doesn't judge runs.

    # 4. After changing ARL's checks (not the prompt!), re-score the SAVED replies: no API calls.
    uv run python scripts/judge_gold.py rescore evals/judge_gold/pulse.jsonl traces/gold_raw.jsonl

Rescoring re-reads each saved raw reply with today's parse_judgment and prints the same metrics.
It answers "what would this run have scored with the new check?" It can't answer anything about
a changed prompt or model: those change what the judge says, so they need a new eval.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from arl.judge import (
    JudgeClient,
    Judgment,
    build_prompt,
    new_boundary,
    output_schema,
    parse_judgment,
)
from arl.judge_gold import (
    GoldError,
    failed_quotes,
    gate_results,
    gold_metrics,
    load_gold,
)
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


async def judge_all(items, client: JudgeClient, repeats: int, dump):
    judged = {}
    for item in items:
        judged[item.id] = []
        for repeat in range(1, repeats + 1):
            message = build_prompt(item.question, item.facts, item.answer, new_boundary(item.answer))
            reply = await client.call(message, output_schema(item.facts))
            if reply.error is not None:
                judgment = Judgment("abstain", reply.error, ())
            else:
                judgment = parse_judgment(reply.output, item.facts, item.answer)
            judged[item.id].append(judgment)
            dump.write(json.dumps({
                "id": item.id,
                "repeat": repeat,
                "human": item.human_verdict,
                "human_labels": item.human,
                "verdict": judgment.verdict,
                "reason": judgment.reason,
                "labels": {x.id: x.label for x in judgment.labels},
                "bad_quotes": [{"fact": f, "quote": q} for f, q in failed_quotes(judgment)],
                "raw": reply.output,  # exactly what the judge returned (None if the call failed)
                "error": reply.error,
            }) + "\n")
            dump.flush()  # a Ctrl-C keeps every reply so far
            if reply.fatal:
                # A 4xx: the request is wrong, and all 100+ calls would fail the same way.
                raise SystemExit(f"stopped: {reply.error}")
        verdicts = ", ".join(j.verdict for j in judged[item.id])
        reasons = sorted({j.reason for j in judged[item.id] if j.verdict == "abstain" and j.reason})
        detail = f"  ({'; '.join(reasons)})" if reasons else ""
        print(f"{item.id}  human {item.human_verdict}  judge {verdicts}{detail}")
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
    args.dump.parent.mkdir(parents=True, exist_ok=True)
    with args.dump.open("w", encoding="utf-8") as dump:
        judged = asyncio.run(judge_all(items, client, args.repeats, dump))
    report(items, gold_metrics(items, judged))
    print(f"\nraw replies: {args.dump}")
    return 0


def report(items, metrics) -> None:
    kinds = {kind: sum(item.kind == kind for item in items) for kind in ("real", "constructed", "adversarial")}
    print(f"\nitems: {kinds}; human verdicts: "
          f"pass {sum(i.human_verdict == 'pass' for i in items)}, "
          f"fail {sum(i.human_verdict == 'fail' for i in items)}")
    per_item = ("false_pass_items", "false_fail_items", "injection_items", "unanimous")
    print("per call:")
    for name, rate in metrics.items():
        if name not in per_item:
            print(f"  {name:<17} {rate}")
    print("per item (any repeat counts):")
    for name in per_item:
        print(f"  {name:<17} {metrics[name]}")
    print("\nPROPOSED gates (design doc 7.6; proposals, not facts):")
    for name, rate, gate, ok in gate_results(metrics):
        print(f"{'ok ' if ok else 'NO '} {name:<17} {rate}   gate {gate}")


def rescore(args: argparse.Namespace) -> int:
    try:
        items = load_gold(args.gold)
    except (OSError, GoldError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 4
    by_id = {item.id: item for item in items}
    judged: dict[str, list[Judgment]] = {item.id: [] for item in items}
    changed = 0
    for number, line in enumerate(args.raw.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        item = by_id.get(row["id"])
        if item is None:
            print(f"usage error: {args.raw.name}:{number}: {row['id']} is not in {args.gold.name}",
                  file=sys.stderr)
            return 4
        if row["raw"] is None:
            judgment = Judgment("abstain", row["error"], ())
        else:
            judgment = parse_judgment(row["raw"], item.facts, item.answer)
        if (judgment.verdict, judgment.reason) != (row["verdict"], row["reason"]):
            changed += 1
            print(f"{item.id} {row['repeat']}: {row['verdict']} ({row['reason']}) "
                  f"-> {judgment.verdict} ({judgment.reason})")
        judged[item.id].append(judgment)
    print(f"{changed} judgment(s) changed; no API calls were made")
    report(items, gold_metrics(items, judged))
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
    ev.add_argument("--max-tokens", type=int, default=4096)
    ev.add_argument("--upstream", default="https://api.anthropic.com")
    ev.add_argument("--dump", type=Path, default=Path("traces/gold_raw.jsonl"))
    rs = commands.add_parser("rescore")
    rs.add_argument("gold", type=Path)
    rs.add_argument("raw", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        return export(args)
    return evaluate(args) if args.command == "eval" else rescore(args)


if __name__ == "__main__":
    sys.exit(main())
