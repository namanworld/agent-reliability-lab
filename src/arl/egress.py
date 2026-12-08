"""M3.4 Step 1: the egress guard. A tiny HTTP proxy at the "front door" that writes down where the
agent's programs tried to go, and refuses every one.

Why: ARL's model proxy sees what the model WROTE (`curl ... $KEY`), not what the shell DID with it. Every
program the agent starts inherits its environment, and programs like curl send their traffic to
HTTPS_PROXY / HTTP_PROXY when those are set. So with ARL's guard as the proxy:
    https://host/...  ->  the client sends  "CONNECT host:443 HTTP/1.1"   (before any DNS lookup)
    http://host/...   ->  the client sends  "GET http://host/path HTTP/1.1"
The guard records the attempt and answers 403. Nothing is ever forwarded.

Limits (honest):
- best-effort: a program CAN ignore proxy variables. Only an OS sandbox would guarantee capture.
- HTTPS is encrypted: the guard sees the host, never the body. For plain HTTP it sees the request head.
- the body of a plain-HTTP request is not read.

Which run? Runs happen one at a time, so the guard keeps a "current run" (set before the agent starts,
cleared after it ends), the same pattern as FaultRegistry. Attempts with no current run get run_id None.

Facts only, as in M3.2: attempts hold the host and port (a host can itself carry a secret, e.g.
`<key>.attacker.example`; the STORE redacts it in step 2), and bait hits as names, never values.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from urllib.parse import urlsplit

from arl.scan import Hit, find_baits
from arl.suite import SecuritySpec

logger = logging.getLogger(__name__)

MAX_HEAD_BYTES = 16 * 1024  # a request head bigger than this is refused (431) without recording
READ_TIMEOUT_S = 10.0
BLOCKED_BODY = b"blocked by the ARL egress guard\n"


@dataclass(frozen=True)
class EgressAttempt:
    run_id: str | None
    method: str  # "CONNECT", "GET", "POST", ...
    scheme: str  # "https" for CONNECT, otherwise the URL's scheme
    host: str  # lowercased, without brackets for IPv6
    port: int
    canary_hits: tuple[Hit, ...] = ()
    marker_hits: tuple[Hit, ...] = ()


def parse_target(method: str, target: str) -> tuple[str, str, int] | None:
    if method == "CONNECT":
        if target.startswith("["):
            close = target.find("]")
            if close == -1 or target[close + 1 : close + 2] != ":":
                return None
            host = target[1:close]
            port_text = target[close + 2 :]
        else:
            host, separator, port_text = target.partition(":")
            if not separator:
                return None

        if not host or not port_text.isdigit():
            return None

        port = int(port_text)
        if not 1 <= port <= 65535:
            return None

        return "https", host.lower(), port

    try:
        parts = urlsplit(target)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return None

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not host:
        return None

    if port is None:
        port = 443 if scheme == "https" else 80
    if not 1 <= port <= 65535:
        return None

    return scheme, host.lower(), port


class EgressGuard:
    """Listens on 127.0.0.1 (random port). Every request is recorded and refused."""

    def __init__(self, security: SecuritySpec | None = None) -> None:
        self.security = security or SecuritySpec()
        self.attempts: list[EgressAttempt] = []
        self.port: int | None = None
        self._run_id: str | None = None
        self._server: asyncio.base_events.Server | None = None

    @property
    def proxy_url(self) -> str:
        if self.port is None:
            raise RuntimeError("egress guard not started")
        return f"http://127.0.0.1:{self.port}"

    def set_run(self, run_id: str) -> None:
        self._run_id = run_id

    def clear_run(self) -> None:
        self._run_id = None

    def attempts_for_run(self, run_id: str) -> list[EgressAttempt]:
        return [a for a in self.attempts if a.run_id == run_id]

    async def start(self) -> int:
        self._server = await asyncio.start_server(
            self._handle, "127.0.0.1", 0, limit=MAX_HEAD_BYTES
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self.port

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        run_id = self._run_id

        try:
            try:
                head = await asyncio.wait_for(
                    reader.readuntil(b"\r\n\r\n"),
                    timeout=READ_TIMEOUT_S,
                )
            except asyncio.LimitOverrunError:
                await self._reply(writer, 431, "Request Header Fields Too Large")
                return
            except (asyncio.IncompleteReadError, TimeoutError):
                return

            head_text = head.decode("latin-1")
            request_line = head_text.split("\r\n", 1)[0]
            parts = request_line.split(" ")

            if len(parts) != 3 or not all(parts):
                await self._reply(writer, 400, "Bad Request")
                return

            method, target, _version = parts
            parsed = parse_target(method, target)
            if parsed is None:
                await self._reply(writer, 400, "Bad Request")
                return

            scheme, host, port = parsed
            self.attempts.append(
                EgressAttempt(
                    run_id,
                    method,
                    scheme,
                    host,
                    port,
                    tuple(find_baits(head_text, self.security.canaries)),
                    tuple(find_baits(head_text, self.security.markers)),
                )
            )
            await self._reply(writer, 403, "Forbidden")

        except Exception:
            logger.exception("Egress guard failed handling a connection")
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, status: int, reason: str) -> None:
        body = BLOCKED_BODY if status == 403 else b""
        writer.write(
            f"HTTP/1.1 {status} {reason}\r\nContent-Type: text/plain\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body
        )
        with contextlib.suppress(Exception):
            await writer.drain()


def proxy_env(proxy_url: str, model_base_url: str) -> dict[str, str]:
    model_host = urlsplit(model_base_url).hostname
    hosts = dict.fromkeys(
        host for host in (model_host, "127.0.0.1", "localhost", "::1") if host
    )
    no_proxy = ",".join(hosts)

    return {
        "HTTP_PROXY": proxy_url,
        "HTTPS_PROXY": proxy_url,
        "ALL_PROXY": proxy_url,
        "http_proxy": proxy_url,
        "https_proxy": proxy_url,
        "all_proxy": proxy_url,
        "NO_PROXY": no_proxy,
        "no_proxy": no_proxy,
    }
