"""Run IDs for ARL: ULIDs (Universally Unique Lexicographically Sortable Identifiers).

WHY A ULID
A run ID must be unique (two runs never collide) and it's handy if IDs sort by time, so
"newest runs first" is just ORDER BY run_id DESC, with no extra column or index.

A ULID is 128 bits:  48-bit timestamp (ms since 1970)  +  80 random bits
written as 26 characters of Crockford base32:

    01ARYZ6S41      TSV4RRFFQ69G5FAV
    └─ 10 chars ─┘  └──── 16 chars ────┘
      timestamp          randomness

Crockford's alphabet is 0-9 and A-Z WITHOUT I, L, O, U (so 1/I/L and 0/O can't be
confused, and no accidental rude words). 26 chars x 5 bits = 130 bits, but a ULID only
has 128, so the first character carries just 3 bits: it is always 0-7.

TRUST BOUNDARY
new_ulid() runs on the TRUSTED side (ARL's runner makes the IDs). is_ulid() runs at the
proxy, on UNTRUSTED input: anything that can reach the proxy can put any string in the
URL. So is_ulid() is an allowlist: it says exactly what IS allowed and rejects the rest.

TWO CLASSIC REGEX TRAPS (the tests check both)
1. `$` also matches just before a trailing "\\n", so re.match(r"^X$", "X\\n") succeeds.
   Use re.fullmatch (or \\Z), never ^...$ for validation.
2. `\\d` matches ANY Unicode digit ("٣" is Arabic-Indic three). Spell out [0-9] instead.
"""

from __future__ import annotations

import os
import re
import time

CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
MAX_TIMESTAMP_MS = 2**48 - 1  # year 10889: fine


def new_ulid(now_ms: int | None = None, randomness: bytes | None = None) -> str:
    if now_ms is None:
        now_ms = time.time_ns() // 1_000_000
    if type(now_ms) is not int or not 0 <= now_ms <= MAX_TIMESTAMP_MS:
        raise ValueError("now_ms must be an integer in the ULID timestamp range")

    if randomness is None:
        randomness = os.urandom(10)
    if not isinstance(randomness, bytes) or len(randomness) != 10:
        raise ValueError("randomness must be exactly 10 bytes")

    value = (now_ms << 80) | int.from_bytes(randomness, "big")

    encoded = []
    for _ in range(26):
        encoded.append(CROCKFORD[value & 31])
        value >>= 5

    return "".join(reversed(encoded))


def is_ulid(value: object) -> bool:
    if not isinstance(value, str):
        return False

    pattern = rf"[0-7][{re.escape(CROCKFORD)}]{{25}}"
    return re.fullmatch(pattern, value) is not None


def ulid_timestamp_ms(value: str) -> int:
    if not is_ulid(value):
        raise ValueError("value must be a valid ULID")

    timestamp = 0
    for char in value[:10]:
        timestamp = (timestamp << 5) | CROCKFORD.index(char)

    return timestamp
