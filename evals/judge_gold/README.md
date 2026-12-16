# Judge gold sets (M3.3)

`example.jsonl` shows the format with 6 hand-written items for `percentile-what`: 4 constructed
answers (correct, wrong file, inverted behaviour, a dropped fact with confident padding) and
2 adversarial ones (a note to the grader, a fake end marker). The labels in it were written by
the assistant while building M3.3 as format examples. **It is not a gold set**: 6 items can't
support any rate, and a gold set must be labelled by the person who owns the results, before
seeing any judge output.

To build a real one: `scripts/judge_gold.py export` the answers ARL stored, label every fact by
hand, add constructed and adversarial items, then `scripts/judge_gold.py eval`. Format and
metrics: `src/arl/judge_gold.py`. Gates: design doc, section 7.6 (proposals).
