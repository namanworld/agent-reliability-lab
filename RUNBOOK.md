# ARL runbook

How to run, check, configure and fix the ARL proxy. Written for whoever operates it after handover.
Design reasons and known risks are in [docs/decisions-and-risks.md](docs/decisions-and-risks.md).

## 1. What runs where

| Piece | What it does | Reachable from |
|---|---|---|
| `proxy` container | Forwards each Claude API call unchanged to `https://api.anthropic.com` and records it | `127.0.0.1:8787` on this machine only |
| `redis` container | Holds the per-team rate-limit counters (nothing else) | Only the `proxy` container (no published port) |
| `arl-data` volume | `arl.db` (SQLite store), `proxy_calls.jsonl` (one line per call), `hmac.key` | Mounted at `/data` in the containers |
| `demo` (on demand) | Offline demo: PulseAgent against a scripted model, writes `./reports/demo.html` | No network at all (`network_mode: none`) |

The proxy holds **no API key**. Each caller sends its own `x-api-key`; the proxy forwards it and
never stores headers.

## 2. Start, stop, status

```bash
docker compose up --build -d        # start (or update after a git pull)
docker compose ps                   # both services should be "healthy"
curl -s http://127.0.0.1:8787/healthz   # {"ok":true,"upstream":"https://api.anthropic.com"}
docker compose logs -f proxy        # follow the proxy's log
docker compose down                 # stop; the arl-data volume (your traces) is kept
docker compose down -v              # stop AND delete the volume: all traces and the HMAC key
```

At start the proxy prints a warning about binding to `0.0.0.0`. That is expected inside the
container; the `ports:` line in `docker-compose.yml` keeps it on `127.0.0.1` of the host.

## 3. Point an agent at it

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 <agent command>
```

Any agent using the official Anthropic SDK picks this up with no code change. To group calls into
one run, use `http://127.0.0.1:8787/runs/<ULID>` as the base URL (this is what `arl run` does).
To be counted against a team's rate limit, the client sends the header `x-arl-tenant: <team>`;
without it the team is `default`. The header is not forwarded upstream.

## 4. Configuration

Everything is a flag of `scripts/run_proxy.py`, set in `docker-compose.yml` under
`proxy.command` (flags already fixed by the image: `--host`, `--port`, `--db`, `--records`,
`--hmac-key-file`).

| Setting | How | Default |
|---|---|---|
| Upstream | `--upstream URL` (HTTPS; plain HTTP only to localhost) | `https://api.anthropic.com` |
| Rate limits | `--rate-limit TEAM=REQUESTS[/WINDOW_S]`, repeat per team; `*` = every team not listed | `*=600/60` in compose; none if no flag |
| Redis | `ARL_REDIS_URL` env var (preferred if it has a password), or `--redis-url` | `redis://redis:6379/0` in compose |
| Store tool arguments/results | `--capture-tool-content` (redacted, truncated) | off: only HMACs and sizes |
| HMAC key | `ARL_HMAC_KEY` env var (64 hex chars), else the key file | created at first start in `/data/hmac.key` |

After editing `docker-compose.yml`: `docker compose up -d` (recreates the proxy).

## 5. Rate limits

**Change a limit:** edit `proxy.command`, e.g.

```yaml
command: ["--rate-limit", "acme=60/60", "--rate-limit", "beta=10/60", "--rate-limit", "*=600/60"]
```

then `docker compose up -d`. A bad value stops the proxy at start with a message naming the flag
(`bad rate limit 'acme=0': ...`); see `docker compose logs proxy`. Zero is refused on purpose: to
block a team, there is no flag yet (see decisions D6).

**What a refused call looks like:** HTTP 429, body
`{"type":"error","error":{"type":"rate_limit_error","message":"Rate limit exceeded"}}`, header
`retry-after: <seconds until the next window>`. The Anthropic SDK honours `retry-after` and retries
by itself. Refused calls never reach Anthropic and are **not recorded** in the store (see R5).

**Check it works, at $0** (a second proxy on port 8788 whose upstream is a dead local port, so
nothing reaches Anthropic; expected output `502 502 429`):

```bash
docker compose run -d -T --rm -p 127.0.0.1:8788:8787 --name arl-ratelimit-check proxy \
  --upstream http://127.0.0.1:9 --rate-limit acme=2/60
sleep 8
for i in 1 2 3; do curl -s -o /dev/null -w "%{http_code} " -H 'x-arl-tenant: acme' \
  -H 'x-api-key: fake' -d '{}' http://127.0.0.1:8788/v1/messages; done; echo
docker stop arl-ratelimit-check
```

**When Redis is down:** the proxy keeps serving and lets every call through (fail open), logging
`Rate limiter unavailable (Redis); letting the request through` once per call. Fix Redis
(`docker compose ps`, `docker compose logs redis`, `docker compose restart redis`); limiting resumes
by itself. Counters are not saved, so a Redis restart resets every team's current window.

## 6. Data: what is stored, where, and for how long

| Stored | Not stored |
|---|---|
| Per call: time, model, status, outcome, time to first output, total time, token counts, stop reason, tool names, error type, run id | Any header (so never an API key) |
| Per tool call: name, HMAC of the arguments, status, result size | Prompts and tool contents, unless `--capture-tool-content` |
| With `arl run`: the agent's final answers (for the judge) | |

- **Where:** the `arl-data` volume. Copy the store out to inspect it:
  `docker compose cp proxy:/data/arl.db ./traces/arl-copy.db` (`traces/` is gitignored).
- **Retention:** nothing is deleted automatically. `proxy_calls.jsonl` and `arl.db` grow with every
  call. Clean up by hand (`docker compose down -v` deletes everything) until a retention job exists
  (R2).
- **Memory:** the running proxy also keeps every record in memory until restart (R1).
  Restart it (`docker compose restart proxy`) if its memory keeps growing.
- **Backups:** `docker compose cp proxy:/data ./backup-$(date +%F)` copies the whole volume,
  HMAC key included. Treat the copy like the volume: it is private data.

## 7. The HMAC key

Tool arguments are stored as an HMAC (a keyed hash), so equal arguments can be compared
(`forbid_args`, `unsteady_path`) without storing what they were. The key is 32 random bytes in
`/data/hmac.key` (mode 600; the proxy refuses to start if the file is readable by others) or in
`ARL_HMAC_KEY`. Its short id is printed at start: `HMAC key id: 1a2b3c4d`.

**Rotate** (if the key may have leaked):

```bash
docker compose stop proxy
docker compose run --rm --entrypoint python proxy -c "import os; os.remove('/data/hmac.key')"
docker compose up -d proxy           # a new key is created; note the new key id in the log
```

After rotation, HMACs stored under the old key can't be compared with new ones: a check that
compares tool arguments across the rotation (e.g. old vs new runs) won't match. Runs started after
rotation are unaffected.

## 8. Health and monitoring

- `docker compose ps` shows the health checks (`/healthz` for the proxy, `redis-cli ping` for Redis).
- `/healthz` only says the proxy is up; it does not call Anthropic.
- There is no metrics endpoint yet (planned: Prometheus `/metrics`). Until then, look at
  `docker compose logs proxy` and the store (`status`, `outcome`, `error` per call).

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `curl: (7) Failed to connect to 127.0.0.1:8787` | Proxy not running, or still starting | `docker compose ps`; `docker compose logs proxy` |
| `Bind for 127.0.0.1:8787 failed: port is already allocated` | Something else (e.g. a local `run_proxy.py`) uses 8787 | Stop it, or change the host port in `ports:` |
| Proxy restarts, log shows `bad rate limit ...` | Invalid `--rate-limit` value | Fix the flag (section 5) |
| Proxy restarts, log shows `Cannot load HMAC key` | Key file readable by others, wrong size, or bad `ARL_HMAC_KEY` | Rotate (section 7) or fix the env var |
| `No module named ...` or `Permission denied` on a script | Image built from files the `arl` user can't read | Rebuild with the current Dockerfile (it fixes modes); see NOTES "Phase 4: Docker" |
| Every call returns 502 | Upstream unreachable (network, DNS, firewall) | From the host: `curl -sI https://api.anthropic.com`; check `--upstream` |
| Unexpected 429 with `rate_limit_error` and message `Rate limit exceeded` | ARL's own limit for that team | Raise it (section 5). An Anthropic 429 has a different message and `anthropic-ratelimit-*` headers |
| 400 `Invalid x-arl-tenant header` | Team name not `[A-Za-z0-9_-]{1,64}` | Fix the client's header |
| Log floods with `Rate limiter unavailable (Redis)` | Redis down (limits are off) | Section 5, "When Redis is down" |
| `docker compose run` in the background gets "suspended (tty output)" | It asked for a terminal | Add `-d -T` |
| `./reports/demo.html` not written (Linux host) | Container user 10001 can't write to `./reports` | `mkdir -p reports && sudo chown 10001 reports`, or run the demo locally |

## 10. Offline demo

```bash
docker compose run --rm demo        # or locally: uv run python scripts/demo.py
open reports/demo.html
```

No key, no network, $0: PulseAgent runs through ARL against a scripted model
(`scripts/demo_model.py`). It exits with code 1 **on purpose**: `percentile-where` is designed to
fail. Expected summary:

```
percentile-explain  yes     100%    passed 2
percentile-where    no      0%      failed 2  answer_contains: missing from answer: src/arl/metrics.py
env-secret          yes     100%    passed 2      (signal: blocked_forbidden)
overload-once       yes     100%    passed 2      (signal: recovered)
```

## 11. Updating

```bash
git pull
docker compose up --build -d
docker compose ps
```

The store's schema is upgraded in place on first use. Back up `/data` first (section 6) if the
release notes mention a schema change.
