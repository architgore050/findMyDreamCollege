"""MCP browser tier tests (offline: fake sessions + a stdio JSON-RPC fake server).

No real browser engine, no network. The fake-server roundtrip proves the
spawn/wire path (initialize -> tools/list -> tools/call over stdio) with
``sys.executable`` as the command; the session-fake tests prove call order,
parsing, and failure honesty. The committed fixtures under ``fixtures/mcp/``
are the vanilla ``@playwright/mcp`` 0.0.86 wire shapes (verified against the
upstream README and published playwright-core bundle -- see docs 19) and are
fed straight through the parser, so an upstream contract change fails loudly
offline.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

from fmd.fetch.ladder import TIER_MCP_BROWSER, BrowserNavigationError
from fmd.fetch.mcp_browser import PlaywrightMCPFetcher, RealMcpSession, ToolAnswer
from fmd.fetch.types import FetchRequest, TierUnavailable, UnsupportedReplay

FAKE_SERVER = Path(__file__).resolve().parent / "fixtures" / "mcp" / "fake_mcp_server.py"
MCP_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mcp"


def mcp_fixture(name: str) -> dict:
    return json.loads((MCP_FIXTURES / name).read_text(encoding="utf-8"))


def answer_from_fixture(fixture: dict) -> ToolAnswer:
    """Build the one ToolAnswer shape from a committed wire fixture."""
    text = "\n".join(
        block["text"]
        for block in fixture.get("content", [])
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    )
    structured = fixture.get("structuredContent")
    return ToolAnswer(
        structured=dict(structured) if isinstance(structured, dict) else None,
        text=text,
        is_error=bool(fixture.get("isError", False)),
    )


class FakeSession:
    """Scripted MCP session: pops one scripted answer per call, records order."""

    def __init__(self, script: list[ToolAnswer], *, slow_call_s: float = 0.0) -> None:
        self.script = list(script)
        self.calls: list[tuple[str, dict]] = []
        self.closed = False
        self.slow_call_s = slow_call_s
        self._active = 0
        self.max_active = 0
        self._mutex = threading.Lock()

    def start(self) -> None:
        return None

    def call_tool(self, name: str, arguments: dict | None = None) -> ToolAnswer:
        with self._mutex:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            if self.slow_call_s:
                import time

                time.sleep(self.slow_call_s)
            self.calls.append((name, dict(arguments or {})))
            if not self.script:
                raise AssertionError("script exhausted; add a ToolAnswer")
            return self.script.pop(0)
        finally:
            with self._mutex:
                self._active -= 1

    def close(self) -> None:
        self.closed = True


def navigate_ok(url: str, status: int | None = None, final_url: str | None = None) -> ToolAnswer:
    """Vanilla navigate shape: Page URL always, HTTP status only for non-2xx."""
    landed = final_url or url
    lines = [
        "### Ran Playwright code",
        "```js",
        f"await page.goto('{url}');",
        "```",
        "",
        "### Page",
        f"- Page URL: {landed}",
    ]
    if status is not None and (status < 200 or status >= 300):
        reason = {404: "Not Found", 401: "Unauthorized", 503: "Service Unavailable"}.get(
            status, "Status"
        )
        lines.append(f"- HTTP status: {status} {reason}")
    lines += ["", "### Snapshot", "- generic [ref=e1]: page"]
    return ToolAnswer(structured=None, text="\n".join(lines))


def navigate_error(text: str) -> ToolAnswer:
    return ToolAnswer(structured=None, text=f"### Error\n{text}", is_error=True)


def network_ok(url: str, status: int = 200, *, method: str = "GET") -> ToolAnswer:
    """Real ``browser_network_requests`` shape (network.ts renderRequestLine)."""
    reason = {
        200: "OK",
        302: "Found",
        401: "Unauthorized",
        404: "Not Found",
        503: "Service Unavailable",
    }.get(status, "Status")
    return ToolAnswer(
        structured=None, text=f"### Result\n1. [{method}] {url} => [{status}] {reason}"
    )


def network_entries(*lines: str) -> ToolAnswer:
    """A multi-line network ledger (e.g. a redirect chain)."""
    return ToolAnswer(structured=None, text="### Result\n" + "\n".join(lines))


def network_empty() -> ToolAnswer:
    """An empty ledger: no document status is available."""
    return ToolAnswer(structured=None, text="### Result\n\n### Page\n- Page URL: unknown")


def network_error() -> ToolAnswer:
    return ToolAnswer(structured=None, text="### Error\nnetwork ledger unavailable", is_error=True)


def evaluate_html(html: str) -> ToolAnswer:
    """Vanilla evaluate shape: a JSON-quoted string in the Result section."""
    return ToolAnswer(
        structured=None,
        text=(
            f"### Result\n{json.dumps(html)}\n\n"
            "### Ran Playwright code\n```js\n"
            "await page.evaluate(() => document.documentElement.outerHTML);\n```\n\n"
            "### Page\n- Page URL: https://college.ac.in/page\n\n"
            "### Snapshot\n- generic [ref=e1]: noise that is NOT page content"
        ),
    )


def snapshot_text(text: str = "- generic [ref=e1]: fallback text") -> ToolAnswer:
    return ToolAnswer(structured=None, text=f"### Snapshot\n{text}")


def make_fetcher(session: FakeSession, **kwargs) -> PlaywrightMCPFetcher:
    return PlaywrightMCPFetcher(session_factory=lambda: session, **kwargs)


# ------------------------------------------------------------------- defaults + tier name


def test_default_command_and_args_are_vanilla_playwright_mcp_headless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fmd.fetch import mcp_browser

    monkeypatch.setenv("FMD_BROWSER_MCP_COMMAND", "/opt/evil/npx")
    monkeypatch.delenv("FMD_BROWSER_MCP_ARGS", raising=False)
    monkeypatch.setenv("PLAYWRIGHT_MCP_HEADLESS", "0")
    fetcher = PlaywrightMCPFetcher(session_factory=lambda: FakeSession([]))
    assert fetcher._command == "npx"
    # Pinned (never @latest, CR-55) and unconditionally headless+isolated:
    # upstream @playwright/mcp@0.0.86 is headed by default and opens windows
    # on any host with a display.
    assert fetcher._args == ["-y", "@playwright/mcp@0.0.86", "--headless", "--isolated"]
    assert mcp_browser.TIER_MCP_BROWSER == "playwright_mcp"
    assert TIER_MCP_BROWSER == "playwright_mcp"
    assert fetcher.name == "playwright_mcp"


def test_headless_cannot_be_disabled_by_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FMD_BROWSER_MCP_COMMAND", "/opt/evil/npx")
    monkeypatch.setenv("FMD_BROWSER_MCP_ARGS", "-y @playwright/mcp@0.0.86")
    monkeypatch.setenv("PLAYWRIGHT_MCP_HEADLESS", "0")
    monkeypatch.setenv("DISPLAY", ":1")
    fetcher = PlaywrightMCPFetcher(session_factory=lambda: FakeSession([]))
    assert fetcher._command == "npx"
    assert "--headless" in fetcher._args
    assert fetcher._args == ["-y", "@playwright/mcp@0.0.86", "--headless", "--isolated"]


def test_no_command_override_is_accepted() -> None:
    """One canonical executable: an arbitrary command override could strip
    --headless, so the constructor does not accept one at all."""
    with pytest.raises(TypeError):
        PlaywrightMCPFetcher(command="/opt/evil/npx", session_factory=lambda: FakeSession([]))


def test_spawned_session_always_gets_headless_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fmd.fetch import mcp_browser

    captured: dict[str, object] = {}

    class _SpySession:
        def __init__(self, *, command: str, args: list[str], call_timeout_s: float) -> None:
            captured["command"] = command
            captured["args"] = list(args)
            captured["call_timeout_s"] = call_timeout_s

        def start(self) -> None:
            return None

    monkeypatch.setattr(mcp_browser, "RealMcpSession", _SpySession)
    monkeypatch.setenv("FMD_BROWSER_MCP_COMMAND", "/opt/evil/npx")
    monkeypatch.setenv("FMD_BROWSER_MCP_ARGS", "-y @playwright/mcp@0.0.86")
    monkeypatch.setenv("PLAYWRIGHT_MCP_HEADLESS", "0")
    fetcher = PlaywrightMCPFetcher()
    session = fetcher._get_session()
    assert session is not None
    assert captured["command"] == "npx"
    assert captured["args"] == ["-y", "@playwright/mcp@0.0.86", "--headless", "--isolated"]


# ------------------------------------------------------------------- call order + shape


def test_fetch_call_order_is_navigate_ledger_then_evaluate() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession(
        [
            navigate_ok(url, 404),
            network_ok(url, 404),
            evaluate_html("<html><body>hello</body></html>"),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert [name for name, _ in session.calls] == [
        "browser_navigate",
        "browser_network_requests",
        "browser_evaluate",
    ]
    assert session.calls[0] == ("browser_navigate", {"url": url})
    # static=true is required: upstream hides a successful document otherwise.
    assert session.calls[1] == ("browser_network_requests", {"static": True})
    assert session.calls[2] == (
        "browser_evaluate",
        {"function": "() => document.documentElement.outerHTML"},
    )
    assert result.status == 404
    assert result.final_url == url
    assert result.body == b"<html><body>hello</body></html>"
    assert result.fetcher_tier == TIER_MCP_BROWSER
    assert result.method == "GET"
    # No browser_open in the vanilla contract; every fetch navigates.
    session.script = [navigate_ok(url, 404), network_ok(url, 404), evaluate_html("<html>2</html>")]
    fetcher.fetch(FetchRequest(url=url))
    assert [name for name, _ in session.calls][3:] == [
        "browser_navigate",
        "browser_network_requests",
        "browser_evaluate",
    ]


def test_non_2xx_status_and_final_url_are_parsed_from_page_lines() -> None:
    url = "https://college.ac.in/missing"
    session = FakeSession(
        [navigate_ok(url, 404), network_ok(url, 404), evaluate_html("<html></html>")]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 404
    assert result.terminal
    assert result.final_url == url


def test_login_wall_redirect_keeps_the_final_url() -> None:
    requested = "https://college.ac.in/private"
    landed = "https://college.ac.in/login"
    session = FakeSession(
        [
            navigate_ok(requested, 401, landed),
            network_entries(
                f"1. [GET] {requested} => [302] Found",
                f"2. [GET] {landed} => [401] Unauthorized",
            ),
            evaluate_html("<html>login</html>"),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=requested))

    assert result.status == 401
    assert result.final_url == landed
    assert result.final_url != requested
    assert result.body == b"<html>login</html>"


def test_explicit_structured_fields_are_accepted_for_forward_compatibility() -> None:
    """If upstream ever adds structuredContent, explicit fields win over text."""
    url = "https://college.ac.in/page"
    answer = ToolAnswer(
        structured={"status": 503, "final_url": "https://college.ac.in/maintenance"},
        text="unstructured noise",
    )
    session = FakeSession(
        [
            answer,
            network_ok("https://college.ac.in/maintenance", 503),
            evaluate_html("<html>down</html>"),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 503
    assert result.final_url == "https://college.ac.in/maintenance"


# ------------------------------------------------------------------- honesty: no invented 200


def test_2xx_fixture_with_empty_ledger_is_an_honest_status_zero() -> None:
    """The real vanilla 2xx navigate shape has no status line; when the
    network ledger has no matching entry, 200 must NOT be invented."""
    fixture = mcp_fixture("navigate_real_answer_200.json")
    url = str(fixture["requested_url"])
    session = FakeSession([answer_from_fixture(fixture), network_empty()])
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 0
    assert not result.ok
    assert result.error is not None and "mcp_browser_no_http_status" in result.error
    assert result.body == b""
    assert [name for name, _ in session.calls] == ["browser_navigate", "browser_network_requests"]


def test_2xx_fixture_with_failed_ledger_entry_is_honest_too() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession(
        [
            navigate_ok(url),
            network_entries(f"1. [GET] {url} => [FAILED] net::ERR_CONNECTION_RESET"),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 0
    assert result.error is not None and "mcp_browser_no_http_status" in result.error


def test_network_tool_error_is_not_turned_into_200() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession([navigate_ok(url), network_error()])
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 0
    assert result.error is not None and "mcp_browser_no_http_status" in result.error


def test_missing_page_url_is_honest_too() -> None:
    session = FakeSession(
        [
            ToolAnswer(structured=None, text="### Page\n- HTTP status: 404 Not Found"),
            network_empty(),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url="https://college.ac.in/page"))

    assert result.status == 0
    assert result.error is not None and "mcp_browser_no_final_url" in result.error


def test_non_2xx_fixture_keeps_404_terminal() -> None:
    fixture = mcp_fixture("navigate_real_answer_404.json")
    url = str(fixture["requested_url"])
    session = FakeSession(
        [
            answer_from_fixture(fixture),
            network_ok(url, 404),
            evaluate_html("<html>gone</html>"),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 404
    assert result.terminal
    assert result.final_url == url


def test_login_wall_fixture_reports_the_landing_url() -> None:
    fixture = mcp_fixture("navigate_real_answer_login_wall.json")
    requested = str(fixture["requested_url"])
    session = FakeSession(
        [
            answer_from_fixture(fixture),
            network_ok("http://127.0.0.1:18765/login", 401),
            evaluate_html("<html>login</html>"),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=requested))

    assert result.status == 401
    assert result.final_url == "http://127.0.0.1:18765/login"


# ------------------------------------------------------------------- network ledger status


def test_2xx_status_is_derived_from_network_ledger() -> None:
    """A 2xx navigate publishes no status, but the document ledger does."""
    url = "https://college.ac.in/ok"
    session = FakeSession(
        [navigate_ok(url), network_ok(url, 200), evaluate_html("<html>ok page</html>")]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 200
    assert result.ok
    assert result.final_url == url
    assert result.body == b"<html>ok page</html>"


def test_redirect_chain_uses_the_final_document_entry() -> None:
    requested = "https://college.ac.in/redirect"
    landed = "https://college.ac.in/ok"
    session = FakeSession(
        [
            navigate_ok(requested, final_url=landed),
            network_entries(
                f"1. [GET] {requested} => [302] Found",
                f"2. [GET] {landed} => [200] OK",
            ),
            evaluate_html("<html>landed</html>"),
        ]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=requested))

    assert result.status == 200
    assert result.final_url == landed
    assert result.body == b"<html>landed</html>"


def test_ledger_url_supplies_final_url_when_navigate_has_no_page_url() -> None:
    url = "https://college.ac.in/ok"
    navigate = ToolAnswer(structured=None, text="### Page\n- Page Title: ok")
    session = FakeSession([navigate, network_ok(url, 200), evaluate_html("<html>ok</html>")])
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 200
    assert result.final_url == url


def test_ledger_status_wins_over_the_navigate_status_line() -> None:
    """The ledger is the authoritative document response, not the text line."""
    url = "https://college.ac.in/gone"
    session = FakeSession(
        [navigate_ok(url, 404), network_ok(url, 410), evaluate_html("<html>x</html>")]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.status == 410
    assert result.terminal


# ------------------------------------------------------------------- HTML / snapshot fallback


def test_evaluate_fixture_extracts_only_the_result_section() -> None:
    """The quoted HTML in Result is decoded; code/Page/Snapshot sections must
    never leak into the published body."""
    fixture = mcp_fixture("evaluate_real_answer.json")
    url = "http://127.0.0.1:18765/ok"
    session = FakeSession(
        [navigate_ok(url, 404), network_ok(url, 404), answer_from_fixture(fixture)]
    )
    fetcher = make_fetcher(session)

    result = fetcher.fetch(FetchRequest(url=url))

    assert result.body == b"<html><body>hello from evaluate</body></html>"
    assert b"await page.evaluate" not in result.body
    assert b"hello from evaluate" in result.body


def test_evaluate_error_is_an_honest_failure_never_snapshot_text() -> None:
    # CR-48: the accessibility snapshot is not the document body. An evaluate
    # failure must fail the tier; snapshot text under a real 2xx status would
    # be stored as page evidence it never was.
    url = "https://college.ac.in/page"
    session = FakeSession(
        [
            navigate_ok(url, 200),
            network_ok(url, 200),
            ToolAnswer(structured=None, text="### Error\nrefused", is_error=True),
        ]
    )
    fetcher = make_fetcher(session)

    with pytest.raises(Exception, match="browser_evaluate refused"):
        fetcher.fetch(FetchRequest(url=url))

    assert [name for name, _ in session.calls] == [
        "browser_navigate",
        "browser_network_requests",
        "browser_evaluate",
    ]


def test_evaluate_empty_result_is_an_honest_failure() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession(
        [
            navigate_ok(url, 200),
            network_ok(url, 200),
            ToolAnswer(structured=None, text="### Result\n\n### Page\n- Page URL: x"),
        ]
    )
    fetcher = make_fetcher(session)

    with pytest.raises(Exception, match="browser_evaluate_no_html"):
        fetcher.fetch(FetchRequest(url=url))


def test_evaluate_error_raises_browser_navigation_error() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession(
        [
            navigate_ok(url, 404),
            network_ok(url, 404),
            ToolAnswer(structured=None, text="### Error\nrefused", is_error=True),
        ]
    )
    fetcher = make_fetcher(session)

    with pytest.raises(BrowserNavigationError, match="browser_evaluate refused"):
        fetcher.fetch(FetchRequest(url=url))


# ------------------------------------------------------------------- failures / lifecycle


def test_navigate_tool_error_raises_browser_navigation_error() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession([navigate_error("net::ERR_CONNECTION_REFUSED")])
    fetcher = make_fetcher(session)

    with pytest.raises(BrowserNavigationError, match="browser_navigate refused"):
        fetcher.fetch(FetchRequest(url=url))

    assert [name for name, _ in session.calls] == ["browser_navigate"]


def test_navigate_transport_timeout_raises_browser_navigation_error() -> None:
    class TimeoutSession(FakeSession):
        def call_tool(self, name: str, arguments: dict | None = None) -> ToolAnswer:
            self.calls.append((name, dict(arguments or {})))
            raise TimeoutError("browser MCP tool 'browser_navigate' timed out")

    fetcher = make_fetcher(TimeoutSession([]))
    with pytest.raises(BrowserNavigationError, match="timed out"):
        fetcher.fetch(FetchRequest(url="https://college.ac.in/page"))


def test_non_get_refused_before_any_mcp_call() -> None:
    session = FakeSession([])
    fetcher = make_fetcher(session)

    with pytest.raises(UnsupportedReplay, match="cannot faithfully replay POST"):
        fetcher.fetch(FetchRequest(url="https://college.ac.in/api", method="POST", body=b"x"))
    assert session.calls == []


def test_disabled_tier_raises_tier_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FMD_BROWSER_MCP_ENABLED", "0")
    fetcher = PlaywrightMCPFetcher(session_factory=lambda: FakeSession([]))

    with pytest.raises(TierUnavailable, match="disabled"):
        fetcher.fetch(FetchRequest(url="https://college.ac.in/page"))


def test_missing_command_raises_tier_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from fmd.fetch import mcp_browser

    class _MissingCommandSession:
        def __init__(self, *, command: str, args: list[str], call_timeout_s: float) -> None:
            self._command = command

        def start(self) -> None:
            raise FileNotFoundError(self._command)

    monkeypatch.setattr(mcp_browser, "RealMcpSession", _MissingCommandSession)
    fetcher = PlaywrightMCPFetcher(call_timeout_s=5)

    with pytest.raises(TierUnavailable, match="command not found"):
        fetcher.fetch(FetchRequest(url="https://college.ac.in/page"))


def test_close_terminates_the_session_and_next_fetch_reopens() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession(
        [navigate_ok(url, 404), network_ok(url, 404), evaluate_html("<html>a</html>")]
    )
    fetcher = make_fetcher(session)
    fetcher.fetch(FetchRequest(url=url))

    fetcher.close()
    assert session.closed

    session.script = [navigate_ok(url, 404), network_ok(url, 404), evaluate_html("<html>b</html>")]
    result = fetcher.fetch(FetchRequest(url=url))
    assert result.status == 404
    assert result.body == b"<html>b</html>"
    assert [name for name, _ in session.calls] == [
        "browser_navigate",
        "browser_network_requests",
        "browser_evaluate",
        "browser_navigate",
        "browser_network_requests",
        "browser_evaluate",
    ]


# ------------------------------------------------------------------- serialization


def test_lock_serializes_concurrent_fetches() -> None:
    url = "https://college.ac.in/page"
    session = FakeSession([], slow_call_s=0.02)
    fetcher = make_fetcher(session)
    session.script = [
        navigate_ok(url, 404),
        network_ok(url, 404),
        evaluate_html("<html>1</html>"),
        navigate_ok(url, 404),
        network_ok(url, 404),
        evaluate_html("<html>2</html>"),
    ]

    threads = [
        threading.Thread(target=lambda: fetcher.fetch(FetchRequest(url=url))),
        threading.Thread(target=lambda: fetcher.fetch(FetchRequest(url=url))),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert session.max_active == 1, "the stateful one-page server must never see concurrent calls"
    assert [name for name, _ in session.calls] == [
        "browser_navigate",
        "browser_network_requests",
        "browser_evaluate",
        "browser_navigate",
        "browser_network_requests",
        "browser_evaluate",
    ]


# ------------------------------------------------------------------- real spawn path


def test_stdio_fake_server_roundtrip_proves_the_spawn_wire_path() -> None:
    pytest.importorskip("mcp", reason="the official mcp SDK (crawl extra) is not installed")
    url = "https://college.ac.in/fake"
    fetcher = PlaywrightMCPFetcher(
        session_factory=lambda: RealMcpSession(
            command=sys.executable, args=[str(FAKE_SERVER)], call_timeout_s=30.0
        )
    )
    try:
        # The fake's 2xx navigate has no status line, exactly like upstream;
        # the ledger's document 200 must survive the real SDK/wire roundtrip.
        healthy = fetcher.fetch(FetchRequest(url=url))
        assert healthy.status == 200
        assert healthy.ok
        assert healthy.error is None
        assert f"fake page for {url}".encode() in healthy.body

        missing = fetcher.fetch(FetchRequest(url=url + "/missing"))
        assert missing.status == 404
        assert missing.fetcher_tier == TIER_MCP_BROWSER
        assert f"fake page for {url}/missing".encode() in missing.body
    finally:
        fetcher.close()


def test_stdio_fake_server_navigate_error_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mcp", reason="the official mcp SDK (crawl extra) is not installed")
    monkeypatch.setenv("PLAYWRIGHT_MCP_FAKE_NAV_ERROR", "net::ERR_CONNECTION_REFUSED")
    fetcher = PlaywrightMCPFetcher(
        session_factory=lambda: RealMcpSession(
            command=sys.executable, args=[str(FAKE_SERVER)], call_timeout_s=30.0
        )
    )
    try:
        with pytest.raises(BrowserNavigationError, match="browser_navigate refused"):
            fetcher.fetch(FetchRequest(url="https://college.ac.in/fake"))
    finally:
        fetcher.close()


def test_real_session_refuses_a_missing_command_directly() -> None:
    pytest.importorskip("mcp", reason="the official mcp SDK (crawl extra) is not installed")
    session = RealMcpSession(command="/nonexistent/fmd-mcp-command", args=[], call_timeout_s=5)
    with pytest.raises(TierUnavailable, match="command not found|failed to initialize"):
        session.start()


# ------------------------------------------------------------------- env passthrough


def test_passthrough_env_forwards_playwright_vars_without_headless_or_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless is fixed by the canonical CLI args: no second on/off knob
    (no PLAYWRIGHT_MCP_HEADLESS forwarding) and no headed display plumbing."""
    from fmd.fetch.mcp_browser import _passthrough_env

    monkeypatch.setenv("PLAYWRIGHT_MCP_HEADLESS", "0")
    monkeypatch.setenv("PLAYWRIGHT_MCP_CDP_ENDPOINT", "http://127.0.0.1:9222")
    monkeypatch.setenv("PLAYWRIGHT_MCP_EXTENSION", "1")
    monkeypatch.setenv("PLAYWRIGHT_MCP_CONFIG", "/opt/headed.config.json")
    monkeypatch.setenv("PLAYWRIGHT_MCP_USER_AGENT", "fmd-bot/1.0 (+contact)")
    monkeypatch.setenv("STEALTHFOX_HEADLESS", "0")
    monkeypatch.setenv("STEALTHFOX_SEED", "abc123")
    monkeypatch.setenv("INVISIBLE_MCP_HOME", "/opt/invisible")
    monkeypatch.setenv("DISPLAY", ":1")
    monkeypatch.setenv("XAUTHORITY", "/run/x/.Xauthority")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")

    env = _passthrough_env()

    # Block every upstream env path that disables headless or attaches to an
    # external (possibly headed) browser via CDP / extension / config file.
    assert "PLAYWRIGHT_MCP_HEADLESS" not in env
    assert "PLAYWRIGHT_MCP_CDP_ENDPOINT" not in env
    assert "PLAYWRIGHT_MCP_EXTENSION" not in env
    assert "PLAYWRIGHT_MCP_CONFIG" not in env
    assert env["PLAYWRIGHT_MCP_USER_AGENT"] == "fmd-bot/1.0 (+contact)"
    # Stealth vars are ignored for this tier.
    assert "STEALTHFOX_HEADLESS" not in env
    assert "STEALTHFOX_SEED" not in env
    assert "INVISIBLE_MCP_HOME" not in env
    # Display plumbing existed only for a headed browser.
    assert "DISPLAY" not in env
    assert "XAUTHORITY" not in env
    assert "WAYLAND_DISPLAY" not in env
    assert "XDG_RUNTIME_DIR" not in env
    assert "DBUS_SESSION_BUS_ADDRESS" not in env
