"""Step 4: run the ARL LLM proxy for real.

    uv run python scripts/run_proxy.py                       # 127.0.0.1:8787 -> api.anthropic.com
    uv run python scripts/run_proxy.py --records traces/calls.jsonl

Then, in another terminal, point PulseAgent at it with no code change:

    ANTHROPIC_BASE_URL=http://127.0.0.1:8787 uv run python scripts/ask.py "What does percentile do?"
    tail -n 3 traces/calls.jsonl

Keep 127.0.0.1 as the default. The proxy forwards each client’s x-api-key and does not hold your key, so exposing it does not directly spend your quota in the current design. However, devices on your network could relay their own calls through it, add traffic to your records, and access /healthz. A future server-side key would also make exposure a quota risk.
Why log_level="warning": uvicorn's access log is fine, but get used to checking that
nothing you log could contain a key or a prompt you don't want on disk.
Remote HTTP upstreams are rejected because the client's x-api-key would be sent
unencrypted. HTTP is allowed for localhost and loopback IPs, such as a local test server.
"""


import argparse
import ipaddress
import sys
from pathlib import Path
from urllib.parse import urlparse

import uvicorn

from arl.proxy.app import create_app
from arl.proxy.tools import key_id, load_or_create_key


def _is_loopback_host(host: str) -> bool:
    if host.rstrip(".").lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_upstream(url: str) -> None:
    try:
        parsed = urlparse(url)
        hostname = parsed.hostname
    except ValueError as exc:
        raise ValueError("Upstream must be an absolute HTTP(S) URL.") from exc

    if parsed.scheme.lower() not in {"http", "https"} or hostname is None:
        raise ValueError("Upstream must be an absolute HTTP(S) URL with a hostname.")
    if parsed.scheme.lower() == "http" and not _is_loopback_host(hostname):
        raise ValueError("Plain HTTP is only allowed for localhost or a loopback IP.")


def warn_if_non_loopback(host: str) -> None:
    if not _is_loopback_host(host):
        print(
            f"WARNING: proxy is binding to non-loopback host {host!r}; "
            "other devices may be able to reach it.",
            file=sys.stderr,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ARL LLM proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--upstream", default="https://api.anthropic.com")
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("traces/proxy_calls.jsonl"),
    )
    parser.add_argument("--db", type=Path, default=Path("traces/arl.db"))
    parser.add_argument(
        "--hmac-key-file",
        type=Path,
        default=Path("~/.config/arl/hmac.key"),
    )
    parser.add_argument(
        "--capture-tool-content",
        action="store_true",
    )   
    args = parser.parse_args()

    try:
        check_upstream(args.upstream)
    except ValueError as exc:
        parser.error(str(exc))

    warn_if_non_loopback(args.host)

    try:
        hmac_key = load_or_create_key(args.hmac_key_file.expanduser())
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot load HMAC key: {exc}")

    print(f"HMAC key id: {key_id(hmac_key)}")

    app = create_app(
        upstream=args.upstream,
        records_path=args.records,
        db_path=args.db,
        hmac_key=hmac_key,
        capture_tool_content=args.capture_tool_content,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
