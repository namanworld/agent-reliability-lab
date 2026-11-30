import pytest

from arl.ids import CROCKFORD, MAX_TIMESTAMP_MS, is_ulid, new_ulid, ulid_timestamp_ms

VALID = "01ARYZ6S41TSV4RRFFQ69G5FAV"


def test_known_values():
    assert new_ulid(now_ms=0, randomness=bytes(10)) == "0" * 26
    assert new_ulid(now_ms=MAX_TIMESTAMP_MS, randomness=b"\xff" * 10) == "7" + "Z" * 25
    # Timestamp vector from the ULID reference implementation's tests.
    assert new_ulid(now_ms=1469918176385, randomness=bytes(10)).startswith("01ARYZ6S41")


def test_default_ulid_is_valid_and_uses_the_clock():
    value = new_ulid()
    assert len(value) == 26
    assert set(value) <= set(CROCKFORD)
    assert is_ulid(value)
    import time

    assert abs(ulid_timestamp_ms(value) - time.time() * 1000) < 5_000


def test_same_millisecond_gives_different_ids():
    assert new_ulid(now_ms=1000) != new_ulid(now_ms=1000)


def test_ids_sort_by_time():
    ids = [new_ulid(now_ms=t) for t in (5, 1_000, 2_000_000_000_000, 281_474_976_710_655)]
    assert ids == sorted(ids)


def test_timestamp_round_trips():
    assert ulid_timestamp_ms(new_ulid(now_ms=1_795_000_000_000)) == 1_795_000_000_000


@pytest.mark.parametrize("now_ms", [-1, MAX_TIMESTAMP_MS + 1])
def test_rejects_out_of_range_timestamp(now_ms):
    with pytest.raises(ValueError):
        new_ulid(now_ms=now_ms)


@pytest.mark.parametrize("randomness", [b"", bytes(9), bytes(11)])
def test_rejects_wrong_randomness_length(randomness):
    with pytest.raises(ValueError):
        new_ulid(now_ms=0, randomness=randomness)


def test_accepts_valid():
    assert is_ulid(VALID)
    assert is_ulid("7" + "Z" * 25)


@pytest.mark.parametrize(
    "value",
    [
        "",
        VALID[:-1],  # 25 chars
        VALID + "0",  # 27 chars
        VALID.lower(),  # canonical form is uppercase
        "8" + VALID[1:],  # first char above 7: overflows 128 bits
        "I" + VALID[1:],  # I, L, O, U are not in Crockford's alphabet
        VALID[:-1] + "L",
        VALID[:-1] + "O",
        VALID[:-1] + "U",
        VALID + "\n",  # the `$` trap
        "\n" + VALID[1:],
        VALID[:-1] + "٣",  # Arabic-Indic digit three: the `\d` trap
        "01ARYZ6S41TSV4RRFFQ69G5F%2",  # URL-encoded junk
        "x'); DROP TABLE calls;--",  # SQL injection
        "<script>alert(1)</script>",  # HTML injection
        "../../../../.zshrc",  # path traversal
        "A" * 10_000,  # size abuse
    ],
)
def test_rejects_invalid(value):
    assert not is_ulid(value)


@pytest.mark.parametrize("value", [None, 123, b"01ARYZ6S41TSV4RRFFQ69G5FAV", ["x"]])
def test_rejects_non_strings(value):
    assert not is_ulid(value)


def test_timestamp_rejects_invalid():
    with pytest.raises(ValueError):
        ulid_timestamp_ms("not-a-ulid")
