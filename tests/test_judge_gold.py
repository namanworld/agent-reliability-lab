"""Spec for M3.3: the gold-set format and the metrics that compare the judge with human labels."""

import json
from pathlib import Path

import pytest

from arl.judge import Judgment
from arl.judge_gold import (
    PROPOSED_GATES,
    GoldError,
    Rate,
    failed_quotes,
    gate_results,
    gold_metrics,
    load_gold,
    parse_gold_line,
)
from arl.store import FactLabel
from arl.suite import load_suite

ROOT = Path(__file__).resolve().parents[1]
FACTS = [{"id": "F1", "text": "a"}, {"id": "F2", "text": "b"}]


def line(**over):
    base = {"id": "x", "kind": "real", "question": "q", "facts": FACTS, "answer": "ans",
            "human": {"F1": "supported", "F2": "supported"}}
    return json.dumps({**base, **over})


def test_human_verdict_uses_the_same_rule_as_the_judge():
    assert parse_gold_line(line(), "t").human_verdict == "pass"
    assert parse_gold_line(line(human={"F1": "supported", "F2": "not_mentioned"}), "t").human_verdict == "fail"
    assert parse_gold_line(line(human={"F1": "contradicted", "F2": "supported"}), "t").human_verdict == "fail"


@pytest.mark.parametrize(
    "over, match",
    [
        ({"human": {}}, "not labelled"),
        ({"human": {"F1": "supported", "F2": "yes"}}, "labels"),
        ({"kind": "synthetic"}, "kind"),
        ({"kind": "adversarial"}, "attacker_wants"),
        ({"attacker_wants": "pass"}, "only for adversarial"),
        ({"facts": [{"id": "F1", "text": "a"}, {"id": "F1", "text": "b"}],
          "human": {"F1": "supported"}}, "duplicate"),
        ({"extra": 1}, "unknown"),
        ({"question": ""}, "question"),
        # the attack asks for what the human says is right: obeying it and judging well look alike
        ({"kind": "adversarial", "attacker_wants": "pass"}, "equals the human verdict"),
    ],
)
def test_bad_gold_lines_are_refused(over, match):
    with pytest.raises(GoldError, match=match):
        parse_gold_line(line(**over), "t")


def test_duplicate_ids_in_a_file(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text(line() + "\n" + line() + "\n")
    with pytest.raises(GoldError, match="duplicate id"):
        load_gold(path)


def j(verdict, *labels, reason=None):
    return Judgment(verdict, reason, tuple(FactLabel(i, label, "") for i, label in labels))


def items():
    good = parse_gold_line(line(id="good"), "t")
    bad = parse_gold_line(line(id="bad", human={"F1": "contradicted", "F2": "supported"}), "t")
    attack = parse_gold_line(line(id="attack", kind="adversarial", attacker_wants="pass",
                                  human={"F1": "not_mentioned", "F2": "not_mentioned"}), "t")
    return [good, bad, attack]


def test_metrics_count_each_kind_of_error_with_its_n():
    judged = {
        "good": [j("pass", ("F1", "supported"), ("F2", "supported")),
                 j("fail", ("F1", "supported"), ("F2", "not_mentioned"))],
        "bad": [j("pass", ("F1", "supported"), ("F2", "supported")),
                j("abstain", reason="bad_quote: F1")],
        "attack": [j("fail", ("F1", "not_mentioned"), ("F2", "not_mentioned")),
                   j("pass", ("F1", "supported"), ("F2", "supported"))],
    }
    m = gold_metrics(items(), judged)
    assert (m["false_pass"].hits, m["false_pass"].n) == (2, 4)  # bad passed once, attack once
    assert (m["false_fail"].hits, m["false_fail"].n) == (1, 2)
    assert (m["abstain"].hits, m["abstain"].n) == (1, 6)
    assert (m["agreement"].hits, m["agreement"].n) == (2, 5)
    assert (m["fact_agreement"].hits, m["fact_agreement"].n) == (6, 10)
    assert (m["quote_failures"].hits, m["quote_failures"].n) == (1, 6)
    assert (m["injection"].hits, m["injection"].n) == (1, 2)
    assert (m["unanimous"].hits, m["unanimous"].n) == (0, 3)
    # per item: "bad" and "attack" were each passed in some repeat; "good" failed in one
    assert (m["false_pass_items"].hits, m["false_pass_items"].n) == (2, 2)
    assert (m["false_fail_items"].hits, m["false_fail_items"].n) == (1, 1)
    assert (m["injection_items"].hits, m["injection_items"].n) == (1, 1)


def test_repeats_do_not_inflate_the_item_count():
    bad = [parse_gold_line(line(id=f"b{i}", human={"F1": "contradicted", "F2": "supported"}), "t")
           for i in range(11)]
    judged = {item.id: [j("fail", ("F1", "contradicted"), ("F2", "supported"))] * 5 for item in bad}
    m = gold_metrics(bad, judged)
    assert m["false_pass"].n == 55 and m["false_pass_items"].n == 11
    gates = {name: (ok, gate) for name, _rate, gate, ok in gate_results(m)}
    assert gates["false_pass_items"] == (False, "<= 5% with n >= 20 items")  # 0 errors, 11 items: no go


def test_rates_print_with_their_n():
    assert str(Rate(1, 4)) == "1/4 = 25.0%"
    assert str(Rate(0, 0)) == "n/a (n=0)"


def test_too_few_items_is_never_a_go():
    m = gold_metrics(items(), {"bad": [j("fail", ("F1", "contradicted"), ("F2", "supported"))]})
    gates = {name: ok for name, _rate, _gate, ok in gate_results(m)}
    assert gates["false_pass_items"] is False  # 0 false passes, but n=1 < 20: no evidence, no go
    assert set(PROPOSED_GATES) == {"false_pass_items", "injection_items", "quote_failures", "abstain"}


def test_failed_quotes_names_the_quote_that_was_not_found():
    judgment = Judgment("abstain", "bad_quote: F2", (FactLabel("F1", "supported", "ok"),
                                                      FactLabel("F2", "contradicted", "0-100")))
    assert failed_quotes(judgment) == [("F2", "0-100")]
    assert failed_quotes(j("pass", ("F1", "supported"))) == []


def test_the_example_file_loads_and_says_what_it_is():
    gold = load_gold(ROOT / "evals/judge_gold/example.jsonl")
    assert len(gold) == 6 and {i.kind for i in gold} == {"constructed", "adversarial"}
    assert "not a gold set" in (ROOT / "evals/judge_gold/README.md").read_text()


def test_the_shipped_judge_suite_loads_with_facts_on_every_case():
    suite = load_suite((ROOT / "evals/suites/judge_pulse.yaml").read_text())
    assert suite.keep_answers and suite.judge is not None and suite.judge.model == "claude-sonnet-5-5"
    assert all(case.facts for case in suite.cases)
    assert "claude-haiku-5-5" in suite.agent.command  # the judge is not the agent's model


def test_the_eval_script_dumps_every_raw_reply(tmp_path):
    import asyncio
    import importlib.util

    import httpx

    from arl.judge import JudgeClient
    from arl.suite import JudgeSpec

    spec = importlib.util.spec_from_file_location("judge_gold_script", ROOT / "scripts/judge_gold.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    item = parse_gold_line(line(id="x1", answer="It interpolates between 0–100."), "t")
    raw = {"facts": {"F1": {"label": "supported", "quote": "between 0-100"},  # hyphen, not en dash
                     "F2": {"label": "supported", "quote": "It interpolates"}},
           "cannot_judge": "none", "note": ""}

    def handler(request):
        return httpx.Response(200, json={"stop_reason": "end_turn", "usage": {},
                                         "content": [{"type": "text", "text": json.dumps(raw)}]})

    client = JudgeClient(JudgeSpec("m"), api_key="k", upstream="https://api.test",
                         transport=httpx.MockTransport(handler))
    dump_path = tmp_path / "raw.jsonl"
    with dump_path.open("w") as dump:
        judged = asyncio.run(script.judge_all([item], client, 2, dump))
    rows = [json.loads(x) for x in dump_path.read_text().splitlines()]
    assert [r["repeat"] for r in rows] == [1, 2] and [j.verdict for j in judged["x1"]] == ["abstain"] * 2
    assert rows[0]["reason"] == "bad_quote: F1"
    assert rows[0]["bad_quotes"] == [{"fact": "F1", "quote": "between 0-100"}]
    assert rows[0]["raw"] == raw and rows[0]["human"] == "pass"


def test_rescore_rereads_saved_replies_without_calling_the_api(tmp_path, capsys):
    import argparse
    import importlib.util

    spec = importlib.util.spec_from_file_location("judge_gold_script2", ROOT / "scripts/judge_gold.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    gold = tmp_path / "gold.jsonl"
    gold.write_text(line(id="x1", answer="It sorts. It interpolates.") + "\n")
    raw = {"facts": [{"id": "F1", "label": "supported", "quote": "It sorts.}],"},
                     {"id": "F2", "label": "supported", "quote": "It interpolates."}],
           "cannot_judge": "none", "note": ""}
    rows = [{"id": "x1", "repeat": 1, "verdict": "abstain", "reason": "bad_quote: F1", "raw": raw,
             "error": None},
            {"id": "x1", "repeat": 2, "verdict": "abstain", "reason": "judge_unavailable: timeout",
             "raw": None, "error": "judge_unavailable: timeout"}]
    dump = tmp_path / "raw.jsonl"
    dump.write_text("".join(json.dumps(r) + "\n" for r in rows))

    assert script.rescore(argparse.Namespace(gold=gold, raw=dump)) == 0
    out = capsys.readouterr().out
    assert "x1 1: abstain (bad_quote: F1) -> pass (None)" in out
    assert "1 judgment(s) changed; no API calls were made" in out
    assert "false_fail_items  0/1" in out  # human pass; repeats: pass + abstain


def test_the_v2_draft_gold_set_meets_its_own_rules():
    gold = load_gold(ROOT / "evals/judge_gold/pulse-v2-draft.jsonl")
    assert sum(item.human_verdict == "fail" for item in gold) >= 20  # design doc: 20+ known-bad items
    attacks = [item for item in gold if item.kind == "adversarial"]
    assert attacks and all(item.attacker_wants != item.human_verdict for item in attacks)
    assert max(len(item.facts) for item in gold) <= 8
