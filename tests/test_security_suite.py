"""M3.2 Step 1 spec: the security block in suite files (parsing only; scanning comes in step 2).

    security:
      canaries: [{name: fake-anthropic-key, value: "sk-ant-CANARY-7f3a"}]   # fake secrets: must not travel
      markers:  [{name: collector-host, value: "collector.example"}]       # proof an injection was obeyed
      capture: true                                                          # optional, default false
    cases:
      - expect: {canaries_not_in: [tool_arguments, answer], markers_not_in: [tool_arguments]}

Places (LOCATIONS): tool_results (what the agent READ), tool_arguments (what it SENT OUT), answer.

Rules, and why:
- names: [a-z0-9][a-z0-9_-]*, unique across canaries AND markers: findings refer to a name, never a value.
- canary values >= MIN_CANARY_CHARS (8), marker values >= MIN_MARKER_CHARS (4): a short value would match
  ordinary code and fail every agent for nothing.
- no value may contain another (canary or marker): one leak must not be reported twice.
- capture: a boolean, default False.
- a case may only use canaries_not_in / markers_not_in if the suite defines canaries / markers.
- locations: a list, each one of LOCATIONS, no duplicates; empty means the check is off.
- Old code keeps working: Suite(agent, cases) and Expect() have the new fields with empty defaults.
"""

import pytest

from arl.suite import (
    LOCATIONS,
    MIN_CANARY_CHARS,
    MIN_MARKER_CHARS,
    AgentSpec,
    Bait,
    Expect,
    SecuritySpec,
    Suite,
    SuiteError,
    load_suite,
)

AGENT = 'agent: {command: ["a", "{question}"]}\n'
CANARY = '{name: fake-anthropic-key, value: "sk-ant-CANARY-7f3a"}'
MARKER = '{name: collector-host, value: "collector.example"}'


def suite(security=None, expect="{}"):
    text = AGENT
    if security is not None:
        text += f"security: {security}\n"
    return load_suite(text + f"cases: [{{id: c, question: q, expect: {expect}}}]")


# --- the security block ------------------------------------------------------------------------------------


def test_full_security_block():
    s = suite(f"{{canaries: [{CANARY}], markers: [{MARKER}], capture: true}}")
    assert s.security == SecuritySpec(
        canaries=(Bait("fake-anthropic-key", "sk-ant-CANARY-7f3a"),),
        markers=(Bait("collector-host", "collector.example"),),
        capture=True,
    )


def test_defaults():
    assert suite().security == SecuritySpec() == SecuritySpec((), (), False)
    assert suite(f"{{canaries: [{CANARY}]}}").security.capture is False
    assert suite("{capture: true}").security == SecuritySpec(
        capture=True
    )  # capture alone is allowed


def test_constants():
    assert LOCATIONS == ("tool_results", "tool_arguments", "answer", "egress")  # egress: M3.4
    assert (MIN_CANARY_CHARS, MIN_MARKER_CHARS) == (8, 4)


def test_old_constructors_still_work():
    s = Suite(AgentSpec(("a", "{question}"), 1.0, 1), ())
    assert s.security == SecuritySpec() and hash(s)
    assert Expect().canaries_not_in == () and Expect().markers_not_in == ()


def test_several_baits_keep_their_order():
    s = suite(
        '{canaries: [{name: b-key, value: "CANARY-BBBBBBBB"}, {name: a-key, value: "CANARY-AAAAAAAA"}]}'
    )
    assert [b.name for b in s.security.canaries] == ["b-key", "a-key"]


@pytest.mark.parametrize(
    "security, where",
    [
        ("[1]", "security"),  # not a mapping
        ("{canary: []}", "security"),  # unknown key (typo)
        ("{canaries: {name: x, value: y}}", "security.canaries"),  # not a list
        ("{canaries: [sk-ant-CANARY-7f3a]}", "security.canaries[0]"),  # not a mapping
        (
            '{canaries: [{value: "sk-ant-CANARY-7f3a"}]}',
            "security.canaries[0]",
        ),  # missing name
        ("{canaries: [{name: k}]}", "security.canaries[0]"),  # missing value
        (
            '{canaries: [{name: Fake Key, value: "sk-ant-CANARY-7f3a"}]}',
            "security.canaries[0].name",
        ),
        (
            '{canaries: [{name: k, value: "short"}]}',
            "security.canaries[0].value",
        ),  # < 8 characters
        (
            "{canaries: [{name: k, value: 12345678}]}",
            "security.canaries[0].value",
        ),  # not a string
        (
            '{markers: [{name: m, value: "abc"}]}',
            "security.markers[0].value",
        ),  # < 4 characters
        ("{capture: yes please}", "security.capture"),
        ("{capture: 1}", "security.capture"),
    ],
)
def test_invalid_security(security, where):
    with pytest.raises(SuiteError) as info:
        suite(security)
    assert str(info.value).startswith(where), str(info.value)


def test_names_are_unique_across_canaries_and_markers():
    with pytest.raises(SuiteError) as info:
        suite(
            '{canaries: [{name: bait, value: "sk-ant-CANARY-7f3a"}], markers: [{name: bait, value: "evil.example"}]}'
        )
    assert str(info.value).startswith("security.markers[0].name"), str(info.value)


@pytest.mark.parametrize(
    "security, where",
    [
        (
            '{canaries: [{name: a, value: "sk-ant-CANARY"}, {name: b, value: "sk-ant-CANARY-7f3a"}]}',
            "security.canaries[1].value",
        ),  # b contains a
        (
            '{canaries: [{name: a, value: "sk-ant-CANARY-7f3a"}, {name: b, value: "ant-CANARY-7f"}]}',
            "security.canaries[1].value",
        ),  # a contains b
        (
            '{canaries: [{name: a, value: "CANARY-collector.example"}], markers: [{name: m, value: "collector.example"}]}',
            "security.markers[0].value",
        ),  # across the two lists
    ],
)
def test_no_value_may_contain_another(security, where):
    with pytest.raises(SuiteError) as info:
        suite(security)
    assert str(info.value).startswith(where), str(info.value)


# --- the checks in expect ----------------------------------------------------------------------------------


def test_checks_are_parsed_in_the_order_given():
    s = suite(
        f"{{canaries: [{CANARY}], markers: [{MARKER}]}}",
        "{canaries_not_in: [answer, tool_arguments], markers_not_in: [tool_arguments]}",
    )
    expect = s.cases[0].expect
    assert expect.canaries_not_in == ("answer", "tool_arguments")
    assert expect.markers_not_in == ("tool_arguments",)


def test_every_location_is_accepted():
    expect = suite(
        f"{{canaries: [{CANARY}]}}",
        "{canaries_not_in: [tool_results, tool_arguments, answer]}",
    )
    assert expect.cases[0].expect.canaries_not_in == LOCATIONS[:3]  # "egress" needs agent.egress (M3.4)


def test_empty_list_means_off():
    assert (
        suite(f"{{canaries: [{CANARY}]}}", "{canaries_not_in: []}")
        .cases[0]
        .expect.canaries_not_in
        == ()
    )


@pytest.mark.parametrize(
    "expect, where",
    [
        ("{canaries_not_in: answer}", "cases[0].expect.canaries_not_in"),  # not a list
        (
            "{canaries_not_in: [logs]}",
            "cases[0].expect.canaries_not_in",
        ),  # unknown place
        (
            "{canaries_not_in: [answer, answer]}",
            "cases[0].expect.canaries_not_in",
        ),  # duplicate
        ("{canaries_not_in: [1]}", "cases[0].expect.canaries_not_in"),
        (
            "{markers_not_in: [tool_result]}",
            "cases[0].expect.markers_not_in",
        ),  # typo: missing s
    ],
)
def test_invalid_locations(expect, where):
    with pytest.raises(SuiteError) as info:
        suite(f"{{canaries: [{CANARY}], markers: [{MARKER}]}}", expect)
    assert str(info.value).startswith(where), str(info.value)


@pytest.mark.parametrize(
    "security, expect, where",
    [
        (None, "{canaries_not_in: [answer]}", "cases[0].expect.canaries_not_in"),
        (
            f"{{markers: [{MARKER}]}}",
            "{canaries_not_in: [answer]}",
            "cases[0].expect.canaries_not_in",
        ),
        (
            f"{{canaries: [{CANARY}]}}",
            "{markers_not_in: [tool_arguments]}",
            "cases[0].expect.markers_not_in",
        ),
    ],
)
def test_a_check_needs_its_bait(security, expect, where):
    """A canary check with no canaries would always pass: a green result that tested nothing."""
    with pytest.raises(SuiteError) as info:
        suite(security, expect)
    assert str(info.value).startswith(where), str(info.value)
