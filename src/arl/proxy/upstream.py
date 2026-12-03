import ipaddress
from urllib.parse import urlparse

import httpx


class UpstreamUnreachable(RuntimeError):
    """The upstream URL could not be contacted."""


def is_loopback_host(host: str) -> bool:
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
    if parsed.scheme.lower() == "http" and not is_loopback_host(hostname):
        raise ValueError("Plain HTTP is only allowed for localhost or a loopback IP.")


async def probe_upstream(url: str, timeout_s: float = 5.0) -> None:
    """Check that something responds at the upstream URL, without sending credentials."""
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            await client.get(url)
    except httpx.HTTPError as exc:
        raise UpstreamUnreachable(f"cannot reach upstream {url}: {exc}") from exc
