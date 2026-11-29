from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

spec = spec_from_file_location(
    "run_proxy",
    Path(__file__).resolve().parents[1] / "scripts" / "run_proxy.py",
)
assert spec is not None and spec.loader is not None
run_proxy = module_from_spec(spec)
spec.loader.exec_module(run_proxy)

check_upstream = run_proxy.check_upstream
warn_if_non_loopback = run_proxy.warn_if_non_loopback


@pytest.mark.parametrize(
    "url",
    [
        "https://api.anthropic.com",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://[::1]:8080",
    ],
)
def test_check_upstream_allows_https_and_loopback_http(url):
    check_upstream(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.com",
        "http://192.168.1.10:8080",
        "ftp://api.example.com",
        "http:///missing-host",
    ],
)
def test_check_upstream_rejects_plain_http_remote_and_invalid_urls(url):
    with pytest.raises(ValueError):
        check_upstream(url)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "proxy.example.com"])
def test_warns_when_binding_to_non_loopback_host(host, capsys):
    warn_if_non_loopback(host)
    assert host in capsys.readouterr().err


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_does_not_warn_for_loopback_host(host, capsys):
    warn_if_non_loopback(host)
    assert capsys.readouterr().err == ""
