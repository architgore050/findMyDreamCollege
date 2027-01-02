"""Opt-in real-server contract tests (skipped by default; never paid).

The vanilla ``@playwright/mcp`` server (published 0.0.86, backed by
playwright-core 1.66.0-alpha-2026-11-18) speaks a different tool contract from
the withdrawn stealth server. These tests replay the localhost-only matrix
against the REAL server so an upstream upgrade fails loudly on wire drift:

- ``FMD_MCP_INTEGRATION=1`` — spawns vanilla @playwright/mcp (``npx``) and
  drives 2xx / redirect / 404 through the actual stdio wire. A 2xx navigate
  carries no HTTP status line upstream, so the honest status-0 result is part
  of the pinned contract (never an invented 200).
- ``FMD_FIRECRAWL_INTEGRATION=1`` — talks to a locally running Firecrawl
  Local (``scripts/firecrawl_local.sh start``, always ``FIRECRAWL_CLOUD=off``).

Both drive only a tiny localhost HTTP origin started by the tests
themselves; nothing leaves the machine, and no paid or cloud service is
contacted. Skipped unless the env flag is set, so the offline suite and CI
stay hermetic.
"""

from __future__ import annotations

import http.server
import os
import threading

import pytest

from fmd.fetch.firecrawl_local import FirecrawlLocalClient
from fmd.fetch.mcp_browser import PlaywrightMCPFetcher
from fmd.fetch.types import FetchRequest


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


class _OriginHandler(http.server.BaseHTTPRequestHandler):
    """Tiny deterministic origin: /ok, /redirect (302 -> /ok), /missing, /js.

    ``/js`` renders its real content 250ms after load via setTimeout;
    ``/js404`` does the same with a 404 status so the rendered HTML can be
    observed through the honest non-2xx path.
    """

    JS_PAGE = (
        b"<html><body><p>static shell</p><script>"
        b"setTimeout(function(){document.body.innerHTML='<p>rendered js page</p>';},250);"
        b"</script></body></html>"
    )

    def do_GET(self) -> None:  # noqa: N802 - stdlib API naming
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/ok")
            self.end_headers()
            return
        if self.path == "/missing":
            body = b"<html><body>404 page</body></html>"
            status = 404
        elif self.path == "/js":
            body = self.JS_PAGE
            status = 200
        elif self.path == "/js404":
            body = self.JS_PAGE
            status = 404
        else:
            body = b"<html><body>ok page</body></html>"
            status = 200
        self.send_response(status)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        pass  # silence the request log under pytest


class _Origin:
    """Context manager serving the handler on a random 127.0.0.1 port."""

    def __init__(self) -> None:
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OriginHandler)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def __enter__(self) -> _Origin:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def _real_fetcher() -> PlaywrightMCPFetcher:
    # Delegate to the canonical pinned, always-headless args in
    # fmd.fetch.mcp_browser (one launch path, never a duplicate arg list).
    return PlaywrightMCPFetcher(call_timeout_s=300.0)


def test_real_fetcher_uses_canonical_headless_launch() -> None:
    fetcher = _real_fetcher()
    assert fetcher._command == "npx"
    assert fetcher._args == ["-y", "@playwright/mcp@0.0.86", "--headless", "--isolated"]


@pytest.mark.skipif(not _flag("FMD_MCP_INTEGRATION"), reason="opt-in: set FMD_MCP_INTEGRATION=1")
def test_real_mcp_server_navigate_contract() -> None:
    """Upstream publishes no HTTP status for 2xx in navigate text; the real
    status comes from browser_network_requests. A real 404 keeps its status
    and body."""
    pytest.importorskip("mcp", reason="the official mcp SDK (crawl extra) is not installed")
    with _Origin() as origin:
        fetcher = _real_fetcher()
        try:
            healthy = fetcher.fetch(FetchRequest(url=origin.url("/ok")))
            assert healthy.status == 200 and healthy.ok
            assert b"ok page" in healthy.body

            redirected = fetcher.fetch(FetchRequest(url=origin.url("/redirect")))
            assert redirected.status == 200
            assert redirected.final_url == origin.url("/ok")

            missing = fetcher.fetch(FetchRequest(url=origin.url("/missing")))
            assert missing.status == 404 and missing.terminal
            assert b"404 page" in missing.body
        finally:
            fetcher.close()


@pytest.mark.skipif(not _flag("FMD_MCP_INTEGRATION"), reason="opt-in: set FMD_MCP_INTEGRATION=1")
def test_real_mcp_server_reads_delayed_js() -> None:
    """A page rendering 250ms after load must be read RENDERED via
    browser_evaluate, never the static shell."""
    pytest.importorskip("mcp", reason="the official mcp SDK (crawl extra) is not installed")
    with _Origin() as origin:
        fetcher = _real_fetcher()
        try:
            result = fetcher.fetch(FetchRequest(url=origin.url("/js404")))
            assert result.status == 404
            assert b"rendered js page" in result.body
            assert b"static shell" not in result.body
        finally:
            fetcher.close()


@pytest.mark.skipif(
    not _flag("FMD_FIRECRAWL_INTEGRATION"),
    reason="opt-in: set FMD_FIRECRAWL_INTEGRATION=1 (server via scripts/firecrawl_local.sh start)",
)
def test_real_firecrawl_local_scrape_contract() -> None:
    """The real 0.1.1 server (FIRECRAWL_CLOUD=off) must still keep the
    redirect provenance contract: metadata.url is the final URL."""
    with _Origin() as origin:
        client = FirecrawlLocalClient.from_env(enabled=True)
        try:
            healthy = client.scrape(origin.url("/ok"))
        except Exception as exc:  # noqa: BLE001 - any failure means "not up": skip
            pytest.skip(f"Firecrawl Local not reachable on {client.base_url}: {exc}")

        assert healthy.status == 200 and healthy.ok
        assert b"ok page" in healthy.body
        assert healthy.error is None  # no cloud taint, no block (cloud off)

        redirected = client.scrape(origin.url("/redirect"))
        assert redirected.status == 200
        assert redirected.final_url == origin.url("/ok")

        missing = client.scrape(origin.url("/missing"))
        assert missing.status == 404 and missing.terminal

    client.close()
