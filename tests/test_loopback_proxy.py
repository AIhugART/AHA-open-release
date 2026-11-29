"""A configured HTTP proxy must not come between this machine and itself.

Root cause it guards: `urllib` sends every request to `HTTP_PROXY`, loopback included, unless `NO_PROXY` says otherwise. So
`aha-open start` said "did not start" about a gateway that was running, and `aha-open check` handed the client token to the proxy.
"""

from __future__ import annotations

import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from aha_open import cli, launcher
from aha_open.config import Config


def serve(status: int, seen: list[tuple[str, str]]):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization", "")))
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def gateway_and_proxy(monkeypatch):
    at_gateway: list[tuple[str, str]] = []
    at_proxy: list[tuple[str, str]] = []
    gateway, proxy = serve(200, at_gateway), serve(502, at_proxy)
    for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_port}")
    monkeypatch.setattr(urllib.request, "_opener", None)  # `urlopen` keeps the opener it built from an earlier environment
    yield gateway.server_port, at_gateway, at_proxy
    for server in (gateway, proxy):
        server.shutdown()
        server.server_close()


def test_the_launcher_asks_its_own_gateway_directly(gateway_and_proxy, tmp_path):
    port, at_gateway, at_proxy = gateway_and_proxy
    assert launcher.health_ok(Config(data_dir=tmp_path, profile="local", listen=f"127.0.0.1:{port}"))
    assert at_proxy == [] and [path for path, _ in at_gateway] == ["/v1/health"]


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_check_never_hands_a_loopback_request_to_a_proxy(gateway_and_proxy, host):
    port, at_gateway, at_proxy = gateway_and_proxy
    status, _, _ = cli._get(f"http://{host}:{port}/v1/manifest", {"Authorization": "Bearer needle-token"}, None, timeout=5)
    assert at_proxy == [], "the proxy was given the request, and with it the token"
    assert status == 200 and at_gateway == [("/v1/manifest", "Bearer needle-token")]


def test_check_still_uses_the_proxy_for_another_machine(gateway_and_proxy):
    """A person behind a proxy reaches a remote server through it: only loopback is exempt."""
    _, _, at_proxy = gateway_and_proxy
    status, _, _ = cli._get("http://aha-open.example/v1/health", {}, None, timeout=5)
    assert status == 502 and [path for path, _ in at_proxy] == ["http://aha-open.example/v1/health"]
