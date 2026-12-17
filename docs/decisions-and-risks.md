# Decisions and risks

The main design choices in ARL, why they were made, and what they cost. How to operate the system
is in [RUNBOOK.md](../RUNBOOK.md); the full history and measurements are in [NOTES.md](../NOTES.md).

## Decisions

| # | Decision | Why | Cost / what we gave up |
|---|---|---|---|
| D1 | Observe agents through an **HTTP proxy** on the model API, not by instrumenting their code | Works with any agent that takes a base URL (PulseAgent, Claude Code, Goose) with no code change | Sees only model traffic. Tool calls are inferred from `tool_use` / `tool_result` blocks; Claude Code's own tool events need hooks |
| D2 | Store **no prompt or tool content by default**: tool arguments are kept only as an HMAC, plus sizes and statuses | Traces can be kept and shared without leaking code or secrets; equal arguments still compare equal | Can't read back what a tool was called with unless `--capture-tool-content` is on (redacted, truncated) |
| D3 | **Deterministic checks decide pass/fail.** Signals and the LLM judge are advisory and never change a status or exit code | A test result must be reproducible and explainable line by line | Some wrong answers pass the substring checks; the judge flags them but doesn't fail them |
| D4 | The judge **quotes the answer for each reference fact; code checks the quote and computes the verdict** | A verdict without verifiable evidence can't be audited, and a model can be talked into "pass" by the answer it grades | More abstentions: an unverifiable quote becomes "can't judge", not a guess |
| D5 | Judge quality is gated by **items, not calls**, with an exact 95% upper bound on the false-pass rate | Repeated calls on the same item aren't independent evidence; the bound shows how little a small set proves | With 14 bad items, even 1 false pass gives an upper bound of 29.7%: the judge stays in shadow mode |
| D6 | Per-team rate limit: **fixed window in Redis, fail open**, team from the `x-arl-tenant` header, `0` refused as a limit | Simplest correct shared counter (atomic INCR + EXPIRE in one transaction); the proxy must not go down with Redis; `0` is ambiguous ("unlimited" in many tools) and a dropped digit shouldn't lock a team out | Bursts up to 2x the limit across a window boundary; no limits while Redis is down; blocking a team needs its own flag (403) |
| D7 | **Loopback by default**: the proxy binds `127.0.0.1`; plain-HTTP upstreams only to localhost | The proxy forwards callers' API keys; nothing else on the network should reach it, and keys must not cross a network unencrypted | Remote use needs TLS and authentication in front (not built) |
| D8 | Docker: **non-root, read-only, all capabilities dropped**; COPY only named paths plus `.dockerignore`; data in a volume; Redis not published | A compromised proxy can do little; secrets can't enter the image by accident | Image modes must be fixed at build (two bugs found, see NOTES); writes go only to `/data` and `/tmp` |
| D9 | Offline demo uses a **scripted model with one planned failure**, run with `network_mode: none` | Anyone can see the full path (proxy, checks, signals, report) with no key and $0; a demo that is all green shows nothing | It demonstrates ARL, not agent quality: the answers are written in advance |
| D10 | Judge API errors: **429/5xx retried, any other 4xx stops the phase** | A 4xx means the request itself is wrong (e.g. an unsupported parameter); retrying it just repeats the error on every item | One bad setting stops all judging until fixed. Added after the first live run, where every call failed with the same 400 and every case ended as `judge_unavailable` |

## Risks

| # | Risk | Impact | Mitigation now | Next step |
|---|---|---|---|---|
| R1 | The proxy keeps **every call record in memory** until restart | A long-running proxy grows without limit (slowly: one small record per call) | Restart the proxy (RUNBOOK §6) | Bound it (keep the last N records) |
| R2 | **No retention**: `arl.db` and `proxy_calls.jsonl` grow forever | Disk fills; old private data kept longer than needed | Manual cleanup (`docker compose down -v`) | A retention setting and cleanup job |
| R3 | **The team header is self-declared**: any client can send any `x-arl-tenant` | Rate limits protect against accidents, not against a client trying to get around them | Proxy is loopback-only (D7) | Derive the team from an authenticated identity |
| R4 | **Fail open**: while Redis is down there are no limits, and a warning is logged per call | Spend can exceed limits during an outage; the log can flood | Health check on Redis; `restart: unless-stopped` | Alert on the warning; log once per interval; fail-closed option for hard spend caps |
| R5 | **Refused (429) calls are not recorded** | Traces under-count real demand during throttling | `retry-after` lets clients retry; the SDK does | Record refused calls with their own outcome |
| R6 | Judge accuracy is measured on **small sets** (hold-out: 1/14 false pass, upper bound 29.7%; 2/7 false fail) | Can't promise a low false-pass rate | Judge stays advisory (D3); results reported with bounds | Larger hold-out set, written before the next rubric change |
| R7 | The **HMAC key lives in the same volume as the data** | Anyone with the volume can test guesses against the stored HMACs | Volume is private; key file must be mode 600; rotation steps in RUNBOOK §7 | Keep the key in a secret store, not next to the data |
| R8 | **One SQLite file per proxy**: Redis is shared, traces are not | Several proxy replicas each keep their own partial store | Single instance only | Send records to a shared store (Postgres/ClickHouse) or OpenTelemetry |
| R9 | **Base images pinned by tag**, not digest (`python:3.12-slim`, `uv:0.11`, `redis:7-alpine`) | A re-tagged image could change what gets built | `uv.lock` pins every Python package | Pin images by digest; scan images in CI |
| R10 | Load numbers are from **one laptop**; above ~100 concurrent streams the test rig, not the proxy, saturated | Capacity beyond 100 streams is unknown | Results reported only up to where the rig was healthy | Load generator on a separate machine |
