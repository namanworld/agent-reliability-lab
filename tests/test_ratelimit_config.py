"""Spec: turning `--rate-limit` flags into the RateLimiter's `limits` dict
(parse_rate_limit / parse_rate_limits in src/arl/proxy/ratelimit.py).

The format is   TEAM=REQUESTS[/WINDOW_S]
    acme=60/60     team "acme": 60 requests per 60 s
    acme=60        same thing (WINDOW_S defaults to 60)
    *=600/60       every team NOT listed gets 600 per 60 s

Why so strict: these strings come from a command line or a docker-compose file. A typo that is
quietly "fixed" becomes a limit nobody meant (or no limit at all). Refusing at start-up, with a
message that names the bad flag, is cheaper than finding out in production.
"""

import pytest

from arl.proxy.ratelimit import (
    MAX_REQUESTS,
    MAX_WINDOW_S,
    Limit,
    parse_rate_limit,
    parse_rate_limits,
)

# --- parse_rate_limit: the good cases -------------------------------------------------------


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("acme=60/60", ("acme", Limit(60, 60))),
        ("acme=5/1", ("acme", Limit(5, 1))),
        ("acme=60", ("acme", Limit(60, 60))),  # window defaults to 60 s
        ("*=600/60", ("*", Limit(600, 60))),  # "*" = every team not listed
        ("team_B-2=10/3600", ("team_B-2", Limit(10, 3600))),
        (f"a=1/{MAX_WINDOW_S}", ("a", Limit(1, MAX_WINDOW_S))),  # the edges are allowed
        (f"a={MAX_REQUESTS}", ("a", Limit(MAX_REQUESTS, 60))),
        ("a=007/060", ("a", Limit(7, 60))),  # leading zeros are still plain digits
    ],
)
def test_good_specs(spec, expected):
    assert parse_rate_limit(spec) == expected


# --- parse_rate_limit: the shape is wrong ---------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "acme",  # no "="
        "acme:60/60",  # wrong separator
        "=60/60",  # no team
        "acme=",  # no number
        "acme=/60",  # no REQUESTS
        "acme=60/",  # "/" but no WINDOW_S
        "acme=60/60/60",  # too many parts
        "acme=60=60",
    ],
)
def test_wrong_shape_is_refused(spec):
    with pytest.raises(ValueError):
        parse_rate_limit(spec)


# --- the team name: it becomes part of a Redis key ------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        "ac me=60",  # space
        "acme:x=60",  # ":" separates parts of the Redis key "arl:rl:<team>:<window>"
        "acme*=60",  # "*" only on its own
        "**=60",
        "a" * 65 + "=60",  # 64 characters max
        "ácme=60",  # ASCII only
    ],
)
def test_bad_team_name_is_refused(spec):
    with pytest.raises(ValueError):
        parse_rate_limit(spec)


# --- the numbers: only plain ASCII digits, in range -----------------------------------------
# Python's int() is generous: int(" 5") == 5, int("+5") == 5, int("1_000") == 1000, and
# int("٥") == 5 (an Arabic-Indic digit). None of those should slip through a config parser.


@pytest.mark.parametrize(
    "spec",
    [
        "acme=0",  # zero requests would block the team forever: say so instead
        "acme=60/0",  # zero-second window
        "acme=-1",
        "acme=+5",
        "acme= 5",
        "acme=5 ",
        "acme=1_000",
        "acme=1e3",
        "acme=5.0",
        "acme=٥",  # Arabic-Indic five
        "acme=５",  # full-width five
        f"acme={MAX_REQUESTS + 1}",
        f"acme=1/{MAX_WINDOW_S + 1}",  # more than a day
    ],
)
def test_bad_numbers_are_refused(spec):
    with pytest.raises(ValueError):
        parse_rate_limit(spec)


def test_the_error_message_names_the_bad_flag():
    with pytest.raises(ValueError) as err:
        parse_rate_limit("acme=sixty")
    assert "acme=sixty" in str(err.value)


# --- parse_rate_limits: many flags -> one dict ----------------------------------------------


def test_no_flags_means_no_limits():
    assert parse_rate_limits([]) == {}


def test_many_flags_become_one_dict():
    assert parse_rate_limits(["acme=60/60", "beta=5", "*=600/60"]) == {
        "acme": Limit(60, 60),
        "beta": Limit(5, 60),
        "*": Limit(600, 60),
    }


@pytest.mark.parametrize(
    "specs",
    [
        ["acme=60", "acme=60"],  # even identical: one of them is a mistake
        ["acme=60", "beta=5", "acme=10/1"],
        ["*=600", "*=10"],
    ],
)
def test_the_same_team_twice_is_refused(specs):
    # Last-one-wins would quietly ignore a flag. Refuse and name the team.
    with pytest.raises(ValueError, match="acme|\\*"):
        parse_rate_limits(specs)


def test_one_bad_flag_fails_the_whole_list():
    with pytest.raises(ValueError):
        parse_rate_limits(["acme=60", "beta=oops"])
