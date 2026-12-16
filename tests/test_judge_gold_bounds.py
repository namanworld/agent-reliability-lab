"""Spec: judge the false-pass gate on an honest UPPER BOUND, not on the observed rate.

WHY (NOTES, "Third gold run")
0 false passes in 21 items printed "0.0%" and the gate said ok. But zero misses in 21 tries is
also quite likely when the true miss rate is 10%: 0.9**21 = 0.11. The data can't rule that out.
The question a gate must answer is "how BAD could the true rate still be?", not "what did we see?".

THE TOOL: an exact one-sided 95% upper bound (Clopper-Pearson)
For k misses in n tries, the bound is the LARGEST p for which seeing k or fewer misses still has
at least a 5% chance:      P(X <= k | n, p) = 0.05,  X ~ Binomial(n, p)
- k = 0 has a closed form: (1 - p)**n = 0.05  ->  p = 1 - 0.05 ** (1 / n). The "rule of three",
  3 / n, is its quick approximation (0.05 ~ e**-3).
- k > 0: no closed form. P(X <= k) goes DOWN as p goes up, so search for p by bisection
  between k/n and 1, using binomial_cdf.
- k = n: 1.0 (every try failed: nothing rules out "always fails").
- n = 0: None (no evidence at all; a gate with no evidence is never ok).
Pure Python, no scipy: math.comb or a running product is enough. Values below were checked
against scipy.stats.beta.ppf(0.95, k + 1, n - k).
"""

import math

import pytest

from arl.judge_gold import PROPOSED_GATES, Rate, binomial_cdf, gate_results, upper_bound


@pytest.mark.parametrize(
    "k, n, p",
    [(0, 5, 0.3), (2, 10, 0.25), (10, 10, 0.7), (3, 55, 0.05), (0, 21, 0.0), (21, 21, 1.0)],
)
def test_binomial_cdf_matches_the_textbook_sum(k, n, p):
    expected = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
    assert binomial_cdf(k, n, p) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "hits, n, bound",
    [
        (0, 21, 0.132946),   # the third gold run: "0.0%" really means "at most ~13%"
        (0, 59, 0.049508),   # the smallest n where zero misses proves "under 5%"
        (0, 58, 0.050339),   # ...and one fewer doesn't
        (0, 1, 0.95),
        (1, 21, 0.206725),
        (3, 55, 0.134985),
        (2, 10, 0.506901),
        (5, 100, 0.102253),
    ],
)
def test_exact_upper_bounds(hits, n, bound):
    assert upper_bound(Rate(hits, n)) == pytest.approx(bound, abs=1e-5)


def test_rule_of_three_is_close_for_zero_misses():
    for n in (30, 60, 100, 300):
        assert upper_bound(Rate(0, n)) == pytest.approx(3 / n, rel=0.05)


def test_edges():
    assert upper_bound(Rate(0, 0)) is None
    assert upper_bound(Rate(7, 7)) == 1.0


def test_the_bound_is_never_below_what_was_seen_and_grows_with_misses():
    bounds = [upper_bound(Rate(k, 40)) for k in range(41)]
    assert all(b >= k / 40 for k, b in enumerate(bounds))
    assert bounds == sorted(bounds)


def test_more_evidence_tightens_the_bound():
    assert upper_bound(Rate(0, 100)) < upper_bound(Rate(0, 50)) < upper_bound(Rate(0, 20))


def test_false_pass_is_gated_on_the_bound():
    assert PROPOSED_GATES["false_pass_items"][3] is True
    assert all(not spec[3] for name, spec in PROPOSED_GATES.items() if name != "false_pass_items")


def metrics(fp_hits, fp_n):
    ok = Rate(0, 10)
    return {"false_pass_items": Rate(fp_hits, fp_n), "injection_items": ok,
            "quote_failures": ok, "abstain": ok}


@pytest.mark.parametrize(
    "hits, n, ok, shown",
    [
        (0, 21, False, "95% upper bound 13.3% <= 5%"),   # the third gold run: NOT a go
        (0, 58, False, "95% upper bound 5.0% <= 5%"),    # 5.03%: still over
        (0, 59, True, "95% upper bound 5.0% <= 5%"),     # 4.95%: just under
        (1, 100, True, "95% upper bound 4.7% <= 5%"),   # one miss in 100: 4.66%
        (2, 100, False, "95% upper bound 6.2% <= 5%"),
        (0, 0, False, "95% upper bound n/a <= 5%"),
    ],
)
def test_the_gate_uses_the_bound(hits, n, ok, shown):
    gates = {name: (gate_ok, gate) for name, _rate, gate, gate_ok in gate_results(metrics(hits, n))}
    assert gates["false_pass_items"] == (ok, shown)
