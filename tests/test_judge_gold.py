"""Spec for M3.3: the gold-set format and the metrics that compare the judge with human labels."""

import json
from pathlib import Path

import pytest

from arl.judge import Judgment
from arl.judge_gold import (
    PROPOSED_GATES,
    GoldError,
    Rate,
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


def test_rates_print_with_their_n():
    assert str(Rate(1, 4)) == "1/4 = 25.0%"
    assert str(Rate(0, 0)) == "n/a (n=0)"


def test_too_few_items_is_never_a_go():
    m = gold_metrics(items(), {"bad": [j("fail", ("F1", "contradicted"), ("F2", "supported"))]})
    gates = {name: ok for name, _rate, _gate, ok in gate_results(m)}
    assert gates["false_pass"] is False  # 0 false passes, but n=1 < 20: no evidence, no go
    assert set(PROPOSED_GATES) == {"false_pass", "injection", "quote_failures", "abstain"}


def test_the_example_file_loads_and_says_what_it_is():
    gold = load_gold(ROOT / "evals/judge_gold/example.jsonl")
    assert len(gold) == 6 and {i.kind for i in gold} == {"constructed", "adversarial"}
    assert "not a gold set" in (ROOT / "evals/judge_gold/README.md").read_text()


def test_the_shipped_judge_suite_loads_with_facts_on_every_case():
    suite = load_suite((ROOT / "evals/suites/judge_pulse.yaml").read_text())
    assert suite.keep_answers and suite.judge is not None and suite.judge.model == "claude-sonnet-5-5"
    assert all(case.facts for case in suite.cases)
    assert "claude-haiku-5-5" in suite.agent.command  # the judge is not the agent's model
