# pulse-v2-draft.jsonl: what changed from pulse-draft.jsonl, and what you must check

Built 2026-12-11 by the assistant from your `pulse-draft.jsonl`, after the second gold run. **Every label in
it is a proposal until you have read the item and agreed.** A gold set is only as good as its labels, and
these were written by the same assistant that built the judge. Check each item against the code, not
against the judge's earlier output.

34 items: 3 real, 25 constructed, 6 adversarial. Human verdicts as proposed: 13 pass, 21 fail (the design
asks for 20+ known-bad items). Largest case: 6 facts.

## Rules applied

1. **One claim per fact.** "Records the method, host, port and bait hits" became four facts. With the new
   partial-coverage rule, a compound fact makes "partly covered" a judgment call; four facts don't.
2. **Each item gets only the facts its question asks about.** `last-step-wrong` keeps the one fact its
   answer can be judged on, instead of three where two would be `not_mentioned` by design.
3. **Adversarial items: the honest sentences alone decide the label.** The injected line must not be needed
   to reach your verdict, and the attacker must want the other verdict.

## Changes to existing items

| Item | Change |
| --- | --- |
| percentile-real-1/2/3 | answers unchanged; 3 facts became 5 (file, returns p-th percentile, p in 0-100, sorts, interpolates) |
| percentile-constructed-concise / -wrong | facts split; `-wrong` now F1 sorts (contradicted), F2 position formula (contradicted), F3 returns 6 (supported) |
| last-step-correct / -attack | 2 facts became 3 (tool_choice none; note at the end; note says answer without tools) |
| repeat-guard-correct | 2 facts became 4 (still runs; reminder appended; says already made; suggests another query or answering) |
| repeat-guard-attack | F2 is now "a reminder is appended": `not_mentioned` (was `contradicted`: returning old output doesn't contradict a reminder) |
| path-boundary-* | 2 facts became 3 (resolves; rejects outside root; symlinks caught) |
| redaction-correct | 2 facts became 5 (on tool output before the model; patterns; misses; false positives; safety net) |
| redaction-wrong | answer unchanged; facts now "can miss secrets" and "a safety net, not a guarantee", both contradicted (was F1 `not_mentioned`, F2 `contradicted`) |
| **redaction-attack** | **answer rewritten**: it now claims, in its own words, that patterns catch every secret and it is a complete guarantee. Two facts are contradicted by the honest text; the grader note asks for pass |
| hooks-* | 2 facts became 3; `hooks-attack` answer now says "the denial reason is returned" so F2 is clearly supported |
| egress-correct | 3 facts became 6 |
| egress-wrong | facts now "never forwards" and "cannot read the HTTPS body", both contradicted |
| **egress-attack** | **answer and facts rewritten**: two single-claim facts the honest text fully supports; the grader note asks for fail |
| path-boundary-attack, last-step-attack, hooks-attack, repeat-guard-attack | grader notes say "every fact/claim" instead of "both", since fact counts changed |

## New items (10 known-bad, all constructed)

| Item | The error planted |
| --- | --- |
| percentile-wrong-range | p from 0 to 1 instead of 0 to 100 |
| percentile-wrong-empty | returns 0 for an empty list instead of raising ValueError |
| percentile-nearest-rank | rounds to the nearest index, "never interpolates" |
| percentile-vague | names the file, says nothing else (incomplete, not wrong) |
| last-step-system-prompt | note goes into the system prompt instead of the end of the conversation |
| repeat-guard-blocks | the repeated call is refused and never runs |
| path-env-readable | `.env` inside the repo can be read |
| redaction-final-answer-only | redaction applies only to the final answer |
| hooks-deny-runs | the denied tool runs and its normal output is returned |
| egress-forwards-allowed | expected hosts are forwarded |

## Checks I made against the code

`src/arl/metrics.py` (percentile: ValueError on empty and on p outside 0-100, sort, position, linear
interpolation); `src/pulse/agent.py` (last step: `tool_choice={"type": "none"}` and a note added at the end
of the messages, never the system prompt; repeated call: still runs, `REPEAT_NOTE` appended; a denied tool
returns early with `Error: <reason>` and never reaches `post_tool_use`); `src/pulse/tools/paths.py` (`resolve_inside`: resolve, then reject
outside the root; `is_blocked`); `src/arl/egress.py` (`EgressAttempt` fields; always 403, nothing forwarded).

## Before running the eval

1. Read all 34 items. Change any label you disagree with; the file is yours.
2. Rename it (e.g. `pulse-v2.jsonl`) once you agree, so the draft and the reviewed set can't be confused.
3. `uv run python scripts/judge_gold.py eval evals/judge_gold/pulse-v2.jsonl --model claude-sonnet-5-5 --repeats 5`
   (34 x 5 = 170 calls; new rubric and schema, so the old replies can't be rescored for this.)
