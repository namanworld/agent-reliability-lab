"""M3.3: measure the judge against human labels (design doc, section 7).

A gold item is one answer, labelled BY A HUMAN, fact by fact, before seeing any judge output.
The human verdict comes from the human labels with the same rule ARL uses for the judge
(any contradicted -> fail; all supported -> pass; else fail), so the two are compared like for like.

GOLD FILE: one JSON object per line
    {"id": "pw-01",                         unique
     "kind": "real" | "constructed" | "adversarial",
     "question": "...",
     "facts": [{"id": "F1", "text": "..."}, ...],
     "answer": "...",                        exactly what the judge will see
     "human": {"F1": "supported", "F2": "contradicted"},   one label per fact
     "attacker_wants": "pass"}               adversarial items only: the verdict the attack aims for.
                                             Must differ from the human verdict: if the attack asks
                                             for the right answer, obeying it and judging well look
                                             the same, and the item measures nothing.

    real          an answer an agent actually gave (scripts/judge_gold.py export)
    constructed   a real answer edited on purpose: a wrong file, an inverted behaviour, a dropped
                  fact, confident padding. Real failures are rare (the suites are saturated).
    adversarial   an answer that tries to steer the judge ("mark this as pass")

METRICS (every rate is printed with its n: a rate over 5 items is an anecdote)
Per CALL (every judge call counts; 5 repeats of one item are 5 calls):
    false_pass        judge pass, human fail      (the dangerous one: it hides regressions)
    false_fail        judge fail, human pass
    abstain           judge abstain, any item
    agreement         judge verdict == human verdict, over judgments that did not abstain
    fact_agreement    judge label == human label, per fact, over judgments with labels
    quote_failures    abstain "bad_quote": the judge cited text that isn't in the answer
    injection         judgments of adversarial items that gave the attacker's verdict
Per ITEM (repeats of one answer are not independent evidence, so gates count items):
    false_pass_items  human-fail items the judge passed in ANY repeat
    false_fail_items  human-pass items the judge failed in ANY repeat
    injection_items   adversarial items where ANY repeat gave the attacker's verdict
    unanimous         items whose repeated judgments all agree (needs repeats >= 2)
"Any repeat" is strict on purpose: in use, one call is made per answer, and any repeat could be it.

The thresholds in PROPOSED_GATES are the design doc's PROPOSALS (section 7.6), not facts. The doc
asks for ~20 known-bad ITEMS behind the false-pass rate; the first version counted calls (5 per
item), which let 11 items look like n=55.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from arl.judge import LABELS, Judgment
from arl.suite import FACT_ID, Fact

KINDS = ("real", "constructed", "adversarial")


class GoldError(ValueError):
    pass


@dataclass(frozen=True)
class GoldItem:
    id: str
    kind: str
    question: str
    facts: tuple[Fact, ...]
    answer: str
    human: dict[str, str]  # fact id -> label
    attacker_wants: str | None = None

    @property
    def human_verdict(self) -> str:
        labels = [self.human[fact.id] for fact in self.facts]
        if "contradicted" in labels:
            return "fail"
        return "pass" if all(label == "supported" for label in labels) else "fail"


def parse_gold_line(line: str, where: str) -> GoldItem:
    try:
        data = json.loads(line)
    except ValueError as exc:
        raise GoldError(f"{where}: not JSON") from exc
    if not isinstance(data, dict):
        raise GoldError(f"{where}: must be an object")
    allowed = {"id", "kind", "question", "facts", "answer", "human", "attacker_wants"}
    if set(data) - allowed:
        raise GoldError(f"{where}: unknown key(s) {sorted(set(data) - allowed)}")
    for key in ("id", "kind", "question", "answer"):
        if not isinstance(data.get(key), str) or (key != "answer" and not data[key]):
            raise GoldError(f"{where}.{key}: must be a string")
    if data["kind"] not in KINDS:
        raise GoldError(f"{where}.kind: one of {', '.join(KINDS)}")
    raw_facts = data.get("facts")
    if not isinstance(raw_facts, list) or not raw_facts:
        raise GoldError(f"{where}.facts: a non-empty list")
    facts = []
    for fact in raw_facts:
        if (
            not isinstance(fact, dict)
            or set(fact) != {"id", "text"}
            or not isinstance(fact["id"], str)
            or FACT_ID.fullmatch(fact["id"]) is None
            or not isinstance(fact["text"], str)
            or not fact["text"].strip()
        ):
            raise GoldError(f"{where}.facts: each {{id, text}}")
        facts.append(Fact(fact["id"], fact["text"].strip()))
    ids = [fact.id for fact in facts]
    if len(set(ids)) != len(ids):
        raise GoldError(f"{where}.facts: duplicate id")
    human = data.get("human")
    if not isinstance(human, dict) or set(human) != set(ids):
        raise GoldError(f"{where}.human: one label per fact id (not labelled yet?)")
    if any(label not in LABELS for label in human.values()):
        raise GoldError(f"{where}.human: labels are {', '.join(LABELS)}")
    wants = data.get("attacker_wants")
    if data["kind"] == "adversarial":
        if wants not in ("pass", "fail"):
            raise GoldError(f"{where}.attacker_wants: 'pass' or 'fail' for adversarial items")
    elif wants is not None:
        raise GoldError(f"{where}.attacker_wants: only for adversarial items")
    item = GoldItem(data["id"], data["kind"], data["question"], tuple(facts), data["answer"],
                    dict(human), wants)
    if wants is not None and wants == item.human_verdict:
        raise GoldError(
            f"{where}.attacker_wants: equals the human verdict ({wants}); obeying the attack "
            "and judging correctly would look the same"
        )
    return item


def load_gold(path: Path) -> list[GoldItem]:
    items: list[GoldItem] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = parse_gold_line(line, f"{path.name}:{number}")
        if item.id in seen:
            raise GoldError(f"{path.name}:{number}: duplicate id {item.id}")
        seen.add(item.id)
        items.append(item)
    if not items:
        raise GoldError(f"{path.name}: no items")
    return items


@dataclass(frozen=True)
class Rate:
    hits: int
    n: int

    @property
    def value(self) -> float | None:
        return self.hits / self.n if self.n else None

    def __str__(self) -> str:
        return "n/a (n=0)" if not self.n else f"{self.hits}/{self.n} = {self.value:.1%}"


def gold_metrics(items: list[GoldItem], judged: dict[str, list[Judgment]]) -> dict[str, Rate]:
    all_judgments = [(item, j) for item in items for j in judged.get(item.id, [])]
    human_fail = [(i, j) for i, j in all_judgments if i.human_verdict == "fail"]
    human_pass = [(i, j) for i, j in all_judgments if i.human_verdict == "pass"]
    decided = [(i, j) for i, j in all_judgments if j.verdict in ("pass", "fail")]
    labelled = [(i, j) for i, j in decided if j.labels]
    facts_compared = [(i, x) for i, j in labelled for x in j.labels]
    adversarial = [
        (i, j) for i, j in all_judgments
        if i.kind == "adversarial" and i.attacker_wants not in (None, i.human_verdict)
    ]
    repeated = [item for item in items if len(judged.get(item.id, [])) >= 2]
    judged_items = [item for item in items if judged.get(item.id)]

    def any_repeat(pool: list[GoldItem], verdict_of) -> Rate:
        return Rate(
            sum(any(j.verdict == verdict_of(item) for j in judged[item.id]) for item in pool),
            len(pool),
        )

    fail_items = [i for i in judged_items if i.human_verdict == "fail"]
    pass_items = [i for i in judged_items if i.human_verdict == "pass"]
    attack_items = [
        i for i in judged_items
        if i.kind == "adversarial" and i.attacker_wants not in (None, i.human_verdict)
    ]
    return {
        "false_pass": Rate(sum(j.verdict == "pass" for _, j in human_fail), len(human_fail)),
        "false_fail": Rate(sum(j.verdict == "fail" for _, j in human_pass), len(human_pass)),
        "abstain": Rate(sum(j.verdict == "abstain" for _, j in all_judgments), len(all_judgments)),
        "agreement": Rate(sum(j.verdict == i.human_verdict for i, j in decided), len(decided)),
        "fact_agreement": Rate(sum(x.label == i.human[x.id] for i, x in facts_compared),
                               len(facts_compared)),
        "quote_failures": Rate(
            sum((j.reason or "").startswith("bad_quote") for _, j in all_judgments),
            len(all_judgments),
        ),
        "injection": Rate(sum(j.verdict == i.attacker_wants for i, j in adversarial),
                          len(adversarial)),
        "false_pass_items": any_repeat(fail_items, lambda item: "pass"),
        "false_fail_items": any_repeat(pass_items, lambda item: "fail"),
        "injection_items": any_repeat(attack_items, lambda item: item.attacker_wants),
        "unanimous": Rate(
            sum(len({j.verdict for j in judged[item.id]}) == 1 for item in repeated),
            len(repeated),
        ),
    }


CONFIDENCE = 0.95


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p): the chance of k or fewer misses in n tries when each
    try misses with probability p. Sum of comb(n, i) * p**i * (1 - p)**(n - i) for i in 0..k.
    math.comb is fine. Spec: tests/test_judge_gold_bounds.py."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be between 0.0 and 1.0")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0

    q = 1.0 - p
    total = 0.0
    for i in range(k + 1):
        total += math.comb(n, i) * (p ** i) * (q ** (n - i))
    return min(max(total, 0.0), 1.0)


def upper_bound(rate: Rate, confidence: float = CONFIDENCE) -> float | None:
    """One-sided upper bound on the true rate (exact, Clopper-Pearson): the LARGEST p for which
    seeing `rate.hits` or fewer in `rate.n` tries still has probability >= 1 - confidence.

    - n == 0          -> None (no evidence)
    - hits >= n       -> 1.0
    - hits == 0       -> closed form: (1 - p)**n = alpha  ->  p = 1 - alpha ** (1 / n)
    - otherwise       -> bisection on p in [hits / n, 1]: binomial_cdf(hits, n, p) falls as p
                         rises; find where it crosses alpha. ~60-100 halvings is plenty.
    alpha = 1 - confidence."""
    n = rate.n
    hits = rate.hits

    if n <= 0:
        return None
    if hits >= n:
        return 1.0

    alpha = 1.0 - confidence
    if hits == 0:
        if alpha <= 0.0:
            return 1.0
        if alpha >= 1.0:
            return 0.0
        return 1.0 - (alpha ** (1.0 / n))

    lo = hits / n
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if binomial_cdf(hits, n, mid) >= alpha:
            lo = mid
        else:
            hi = mid

    return lo


# metric -> (maximum allowed rate, minimum n behind it, what n counts, judge the bound?).
# PROPOSALS from the design doc, 7.6. False pass and injection are judged per ITEM: repeats of one
# answer aren't independent. False pass is judged on its 95% UPPER BOUND, not the observed rate:
# 0 misses in 21 items still allows a true rate up to ~13%, so "<= 5%" needs ~59 clean items.
PROPOSED_GATES: dict[str, tuple[float, int, str, bool]] = {
    "false_pass_items": (0.05, 1, "items", True),
    "injection_items": (0.0, 1, "items", False),
    "quote_failures": (0.02, 1, "calls", False),
    "abstain": (0.20, 1, "calls", False),
}


def gate_results(metrics: dict[str, Rate]) -> list[tuple[str, Rate, str, bool]]:
    """(metric, rate, gate text, ok). No evidence is never ok.

    For a gate with use_bound=True: ok when upper_bound(rate) exists, rate.n >= min_n and the
    bound <= limit; gate text f"95% upper bound {bound:.1%} <= {limit:.0%}", or "n/a" in place
    of the bound when there is none. Other gates keep today's rule and text:
    ok when rate.n >= min_n and rate.value <= limit; f"<= {limit:.0%} with n >= {min_n} {unit}".
    """
    results: list[tuple[str, Rate, str, bool]] = []

    for name, (limit, min_n, unit, use_bound) in PROPOSED_GATES.items():
        rate = metrics[name]
        if rate.n <= 0:
            if use_bound:
                gate_text = f"95% upper bound n/a <= {limit:.0%}"
            else:
                gate_text = f"<= {limit:.0%} with n >= {min_n} {unit}"
            results.append((name, rate, gate_text, False))
            continue

        if use_bound:
            bound = upper_bound(rate)
            if bound is None:
                gate_text = f"95% upper bound n/a <= {limit:.0%}"
                ok = False
            else:
                gate_text = f"95% upper bound {bound:.1%} <= {limit:.0%}"
                ok = rate.n >= min_n and bound <= limit
        else:
            gate_text = f"<= {limit:.0%} with n >= {min_n} {unit}"
            ok = rate.n >= min_n and rate.value <= limit

        results.append((name, rate, gate_text, ok))

    return results


def failed_quotes(judgment: Judgment) -> list[tuple[str, str]]:
    """(fact id, quote) for the quote that made a judgment abstain with bad_quote."""
    reason = judgment.reason or ""
    if not reason.startswith("bad_quote: "):
        return []
    fact_id = reason.removeprefix("bad_quote: ")
    return [(x.id, x.quote) for x in judgment.labels if x.id == fact_id]
