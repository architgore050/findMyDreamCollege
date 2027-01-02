"""MCP browser tier: vanilla ``@playwright/mcp`` over stdio (v1/free-web-stack).

The third rung of the fetch ladder. Replaces the withdrawn
invisible-playwright-mcp (stealth Firefox) tier: this process drives Microsoft's
own `Playwright MCP <https://github.com/microsoft/playwright-mcp>`_ server over
stdio with the official ``mcp`` SDK. The server owns the browser; we only
navigate and read.

Tool contract (verified against the upstream README and the published
``@playwright/mcp@0.0.86`` bundle, which delegates to playwright-core
1.66.0-alpha-2026-11-18 -- see docs 19 for the source links):

* There is **no** ``browser_open``. The first ``browser_navigate(url)`` starts
  the browser; ``browser_navigate`` takes only ``url`` (no ``wait_until``).
* ``browser_evaluate(function="() => document.documentElement.outerHTML")``
  returns the page HTML in a ``### Result`` section. The result is JSON-encoded
  when the function returns a string, so the quoted form is decoded here. A
  failed/empty evaluation is an honest tier failure (CR-48): the accessibility
  snapshot is never substituted for the HTML body, because snapshot text
  stored under a 2xx status would masquerade as page evidence it is not.
* ``browser_navigate`` reports the landed page as ``### Page`` lines:
  ``- Page URL: <final-url>`` and, **only for non-2xx responses**,
  ``- HTTP status: <code> <reason>``. A successful 2xx navigation carries no
  status line there. The REAL status is therefore read from the upstream
  network ledger: ``browser_network_requests({"static": true})`` (``static``
  defaults to false, which hides a successful document request) answers a
  ``### Result`` list of ``N. [GET] <url> => [<status>] <reason>`` lines. The
  document entry matching the requested or final URL supplies the status and
  final URL, including a 2xx status — never an invented 200. If no matching
  entry exists (empty/failed ledger), 2xx is NOT assumed: the tier returns an
  honest status-0 result with reason ``mcp_browser_no_http_status``.
* Tool results carry text blocks only (no ``structuredContent``); explicit
  ``status``/``url`` fields are still accepted for forward compatibility.

This is NOT a stealth tier. Robots.txt is enforced by the ladder BEFORE this
tier is called, no auth/CAPTCHA/WAF bypass is attempted, and without stealth
403/WAF blocks are *more* likely, not fewer. All MCP calls are serialized with
one lock: the server is stateful, so concurrent calls would race navigation.

Config (env, no secrets): only ``FMD_BROWSER_MCP_ENABLED`` (default ``1``).
The single canonical stdio launch is ``npx -y @playwright/mcp@0.0.86
--headless --isolated`` (fixed in :data:`_COMMAND` and :data:`_DEFAULT_ARGS`;
version bumps are deliberate code changes, CR-55). Upstream 0.0.86 is **headed
by default** and opens a visible browser window on any host with a display,
so ``--headless`` is unconditional; there is no command or args env override,
and no headless/external-browser env knob. ``PLAYWRIGHT_MCP_HEADLESS``,
``PLAYWRIGHT_MCP_CDP_ENDPOINT``, ``PLAYWRIGHT_MCP_EXTENSION`` and
``PLAYWRIGHT_MCP_CONFIG`` are never forwarded (upstream CLI flags win over
env/config, and CDP/extension/config can attach to an external headed browser).
``STEALTHFOX_*`` / ``INVISIBLE_MCP_*`` are ignored. Node.js 20+ is required.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any

from fmd.fetch.ladder import BrowserNavigationError
from fmd.fetch.types import (
    FetchRequest,
    FetchResult,
    TierUnavailable,
    UnsupportedReplay,
)
from fmd.net.policy import BrowserPolicy, NetworkGuard, classify_browser_error

logger = logging.getLogger(__name__)

#: Ladder tier name (recorded on every snapshot and failure entry).
TIER_MCP_BROWSER = "playwright_mcp"

#: Canonical stdio launch: pinned version, hardcoded executable, always
#: headless and isolated. Verified against @playwright/mcp@0.0.86's cli.js and
#: README: ``--headless`` is a boolean CLI flag (headed by default) whose
#: config precedence beats ``PLAYWRIGHT_MCP_HEADLESS`` and upstream config
#: files. No command or args override exists: any alternative executable could
#: silently drop ``--headless``.
_COMMAND = "npx"
_DEFAULT_ARGS = ("-y", "@playwright/mcp@0.0.86", "--headless", "--isolated")

#: Env var names passed through to the spawned server, unchanged. The stealth
#: prefixes are deliberately gone: this tier has no stealth behaviour.
_PASSTHROUGH_ENV_PREFIXES = ("PLAYWRIGHT_MCP_",)

#: Upstream env vars that would disable headless or attach to an external
#: (possibly headed) browser are never forwarded; headless is fixed by
#: :data:`_DEFAULT_ARGS`, so there is no second on/off switch for it.
_BLOCKED_PASSTHROUGH_ENV = frozenset(
    {
        "PLAYWRIGHT_MCP_HEADLESS",
        "PLAYWRIGHT_MCP_CDP_ENDPOINT",
        "PLAYWRIGHT_MCP_EXTENSION",
        "PLAYWRIGHT_MCP_CONFIG",
    }
)

#: ``browser_navigate`` response lines (upstream response.ts renderTabMarkdown).
_STATUS_LINE = re.compile(r"^-\s+HTTP status:\s*(\d{3})(?:\s+.*)?$", re.MULTILINE)
_PAGE_URL_LINE = re.compile(r"^-\s+Page URL:\s*(\S+)\s*$", re.MULTILINE)

#: ``browser_evaluate`` puts its answer in a ``### Result`` section; later
#: sections (Playwright code, Page, Snapshot) are not page content.
_RESULT_SECTION = re.compile(r"^###\s+Result\s*\n(.*?)(?=^###\s|\Z)", re.MULTILINE | re.DOTALL)

#: ``browser_network_requests`` (upstream network.ts renderRequestLine) prints
#: ``N. [METHOD] <url> => [<status>] <reason>`` in a ``### Result`` section.
#: ``[FAILED]`` entries carry no usable status and are ignored.
_NETWORK_LINE = re.compile(
    r"^\d+\.\s+\[(?P<method>[A-Z]+)\]\s+(?P<url>\S+)\s+=>\s+"
    r"\[(?P<status>\d{3}|FAILED)\](?:\s+.*)?$",
    re.MULTILINE,
)

#: Upstream hides successful non-fetch resources (the document!) unless
#: ``static`` is true, so the ledger call must opt in explicitly.
_NETWORK_REQUESTS_ARGS = {"static": True}

#: The whole-document HTML expression handed to ``browser_evaluate``.
_HTML_EXPRESSION = "() => document.documentElement.outerHTML"


@dataclass(frozen=True)
class ToolAnswer:
    """The one shape of a tool call this module reasons about.

    ``structured`` is the server's ``structuredContent`` (``None`` for the
    vanilla server); ``text`` is the concatenated text blocks. Both the real
    SDK session and the test fakes produce this, so parsing is exercised
    identically offline.
    """

    structured: dict[str, Any] | None
    text: str
    is_error: bool = False


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "off", ""}


def _passthrough_env() -> dict[str, str]:
    """Default-safe environment plus the server's own env vars, unchanged."""
    env: dict[str, str] = {}
    try:
        from mcp.client.stdio import get_default_environment

        env.update(get_default_environment())
    except Exception as exc:  # env best-effort; never breaks the fetch
        logger.debug("MCP default environment unavailable: %s", exc)
        env.update({"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", "")})
    for key, value in os.environ.items():
        if (
            key.startswith(_PASSTHROUGH_ENV_PREFIXES)
            and key not in _BLOCKED_PASSTHROUGH_ENV
            and value != ""
        ):
            env[key] = value
    return env


def _structured_field(structured: dict[str, Any] | None, names: tuple[str, ...]) -> Any:
    if not structured:
        return None
    lowered = {str(key).lower(): value for key, value in structured.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value is not None:
            return value
    return None


def _answer_field(answer: ToolAnswer, names: tuple[str, ...]) -> Any:
    value = _structured_field(answer.structured, names)
    if value is not None:
        return value
    lowered = answer.text.lower()
    for name in names:
        marker = name.lower() + ":"
        if marker in lowered:
            return answer.text.split(marker, 1)[1].split("\n", 1)[0].strip()
    return None


def _section(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def _decode_result(raw: str) -> str:
    """A string return from ``browser_evaluate`` is JSON-quoted upstream."""
    stripped = raw.strip()
    if stripped.startswith('"'):
        try:
            decoded = json.loads(stripped)
        except (ValueError, TypeError):
            return raw
        if isinstance(decoded, str):
            return decoded
    return raw


def _url_key(url: str) -> str:
    """Comparison key: ignore fragment/query punctuation and trailing slash."""
    return url.split("#", 1)[0].split("?", 1)[0].rstrip("/")


def _parse_network_ledger(answer: ToolAnswer) -> list[tuple[str, int]]:
    """``(url, real status)`` pairs from a ``browser_network_requests`` answer."""
    if answer.is_error:
        return []
    entries: list[tuple[str, int]] = []
    for match in _NETWORK_LINE.finditer(_section(_RESULT_SECTION, answer.text)):
        raw_status = match.group("status")
        if not raw_status.isdigit():
            continue  # [FAILED] carries no status; never invent one
        entries.append((match.group("url"), int(raw_status)))
    return entries


def _document_in_ledger(
    entries: list[tuple[str, int]], requested_url: str, final_url: str | None
) -> tuple[str, int] | None:
    """Find the document/main-frame request, preferring the landed page.

    Redirect chains list a 3xx for the requested URL and a final entry for the
    landing URL; preferring the latter keeps final_url honest. The last match
    wins because repeated navigations can list the same URL more than once.
    """
    for target in (final_url, requested_url):
        if not target:
            continue
        key = _url_key(target)
        matches = [entry for entry in entries if _url_key(entry[0]) == key]
        if matches:
            return matches[-1]
    return None


class RealMcpSession:
    """One spawned MCP server over stdio, driven from a background loop.

    The ``mcp`` SDK is async; the fetch ladder is synchronous. The session
    starts one daemon thread with its own event loop, enters the stdio +
    session contexts there, and forwards ``call_tool`` calls via
    ``run_coroutine_threadsafe``. ``close()`` unwinds the contexts cleanly.
    """

    def __init__(self, *, command: str, args: list[str], call_timeout_s: float = 60.0) -> None:
        import asyncio

        self._asyncio = asyncio
        self._command = command
        self._args = list(args)
        self._call_timeout_s = call_timeout_s
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._stop: asyncio.Event | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        asyncio = self._asyncio
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ModuleNotFoundError as exc:
            raise TierUnavailable(
                "browser MCP tier is unavailable: the official `mcp` SDK is not "
                "installed. Install the crawl extra: `uv sync --extra crawl`."
            ) from exc
        params = StdioServerParameters(
            command=self._command, args=self._args, env=_passthrough_env()
        )
        self._stop = asyncio.Event()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run,
            args=(stdio_client, ClientSession, params),
            daemon=True,
            name="fmd-mcp-browser",
        )
        self._thread.start()
        connect_timeout = max(5.0, self._call_timeout_s)
        if not self._ready.wait(connect_timeout):
            raise TierUnavailable(
                f"browser MCP server ({self._command} {' '.join(self._args)}) did not "
                f"initialize within {connect_timeout:.0f}s"
            )
        if self._error is not None:
            self.close()
            if isinstance(self._error, TierUnavailable):
                raise self._error
            raise TierUnavailable(
                f"browser MCP server failed to initialize: {self._error}"
            ) from self._error

    def _run(self, stdio_client, client_session, params) -> None:  # noqa: ANN001 - SDK types
        asyncio = self._asyncio
        asyncio.set_event_loop(self._loop)

        async def lifespan() -> None:
            async with (
                stdio_client(params) as (read, write),
                client_session(read, write) as session,
            ):
                await session.initialize()
                self._session = session
                self._ready.set()
                assert self._stop is not None
                await self._stop.wait()

        try:
            self._loop.run_until_complete(lifespan())
        except BaseException as exc:  # transport died or never came up
            self._error = exc
            self._ready.set()
        finally:
            self._session = None
            self._loop.close()

    def close(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            self._loop = None
            return
        if self._stop is not None:
            loop.call_soon_threadsafe(self._stop.set)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=10.0)
            if thread.is_alive() and not loop.is_closed():  # pragma: no cover - hung shutdown
                loop.call_soon_threadsafe(loop.stop)
        self._loop = None
        self._thread = None
        self._session = None

    # ------------------------------------------------------------------ calls
    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolAnswer:
        session = self._session
        if session is None:
            raise RuntimeError("browser MCP session is not open")
        future = self._asyncio.run_coroutine_threadsafe(
            session.call_tool(name, arguments or {}), self._loop
        )
        try:
            result = future.result(self._call_timeout_s)
        except TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"browser MCP tool {name!r} timed out") from exc
        structured = getattr(result, "structuredContent", None)
        blocks: list[str] = []
        for block in result.content or []:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                blocks.append(text)
        return ToolAnswer(
            structured=dict(structured) if isinstance(structured, dict) else None,
            text="\n".join(blocks),
            is_error=bool(getattr(result, "isError", False)),
        )


class PlaywrightMCPFetcher:
    """Third tier: Microsoft's vanilla Playwright MCP server (stdio).

    One server process per fetcher, one page, one navigation at a time (the
    lock). ``fetch`` walks the contract: ``browser_navigate`` starts the
    browser lazily, then ``browser_evaluate`` reads the HTML; a failed or
    empty evaluation fails the tier honestly (never a snapshot stand-in).
    There is no ``browser_open``.
    """

    name = TIER_MCP_BROWSER

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        session_factory: Any | None = None,
        call_timeout_s: float = 60.0,
        policy: BrowserPolicy | None = None,
        guard: NetworkGuard | None = None,
    ) -> None:
        self._enabled_override = enabled
        self._command = _COMMAND
        self._args = list(_DEFAULT_ARGS)
        self._session_factory = session_factory
        self._call_timeout_s = call_timeout_s
        self.policy = policy or BrowserPolicy.from_env()
        self.guard = guard
        self._lock = threading.Lock()
        self._session: Any | None = None

    # ------------------------------------------------------------------ internals
    def _is_enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return _env_flag("FMD_BROWSER_MCP_ENABLED", "1")

    def _get_session(self) -> Any:
        if self._session is not None:
            return self._session
        if self._session_factory is not None:
            session = self._session_factory()
        else:
            session = RealMcpSession(
                command=self._command, args=self._args, call_timeout_s=self._call_timeout_s
            )
        try:
            session.start()
        except (FileNotFoundError, PermissionError) as exc:
            raise TierUnavailable(
                f"browser MCP command not found: {self._command!r} "
                f"({' '.join(self._args)}). Install Node.js 20+."
            ) from exc
        self._session = session
        return session

    def _call(self, name: str, arguments: dict[str, Any]) -> ToolAnswer:
        """One MCP tool call.

        Transport failures raise (nothing usable came back). A tool-level
        error (``isError=true``) is returned so the caller can decide how to
        report it, instead of losing upstream's reason text.
        """
        try:
            answer = self._session.call_tool(name, arguments)
        except TimeoutError as exc:
            raise BrowserNavigationError(
                classify_browser_error(str(exc)), f"{name} timed out"
            ) from exc
        except Exception as exc:  # transport died or the server crashed mid-call
            raise BrowserNavigationError(
                classify_browser_error(str(exc)), f"{name} failed: {exc}"
            ) from exc
        return answer

    @staticmethod
    def _raise_tool_error(answer: ToolAnswer, name: str) -> None:
        if not answer.is_error:
            return
        raise BrowserNavigationError(
            classify_browser_error(answer.text), f"{name} refused: {answer.text[:200]}"
        )

    def _honest(self, url: str, status: int, error: str, method: str = "GET") -> FetchResult:
        return FetchResult(
            url=url,
            final_url=url,
            status=status,
            fetcher_tier=self.name,
            error=error,
            method=method,
        )

    @staticmethod
    def _parse_navigation(answer: ToolAnswer, url: str) -> tuple[int | None, str | None]:
        """Return ``(status, final_url)`` from a vanilla navigate answer.

        Upstream publishes ``- Page URL:`` always and ``- HTTP status:`` only
        for non-2xx responses. Neither is invented: a missing value comes back
        as ``None`` and ``fetch`` reports an honest status-0 error. Explicit
        fields (if a future server adds structuredContent) are accepted too.
        """
        status_raw = _structured_field(answer.structured, ("status", "http_status", "status_code"))
        if status_raw is None:
            match = _STATUS_LINE.search(answer.text)
            if match:
                status_raw = match.group(1)
        status: int | None = None
        if status_raw is not None:
            try:
                status = int(str(status_raw).strip())
            except (TypeError, ValueError):
                status = None

        final_raw = _structured_field(answer.structured, ("url", "final_url", "landed_url"))
        if final_raw is None:
            match = _PAGE_URL_LINE.search(answer.text)
            if match:
                final_raw = match.group(1)
        final_url = (
            final_raw
            if isinstance(final_raw, str) and final_raw.startswith(("http://", "https://"))
            else None
        )
        return status, final_url

    def _read_body(self) -> bytes:
        """The page HTML via ``browser_evaluate``, or an honest failure.

        No snapshot substitution (CR-48): accessibility-tree text is not the
        document body, and returning it under the page's real 2xx status
        would store non-evidence as evidence. A failed or empty evaluation
        raises :class:`BrowserNavigationError` so the ladder records a
        status-0 failure for this tier instead.
        """
        page = self._call("browser_evaluate", {"function": _HTML_EXPRESSION})
        if page.is_error:
            raise BrowserNavigationError(
                classify_browser_error(page.text),
                f"browser_evaluate refused: {page.text[:200]}",
            )
        html = _decode_result(_section(_RESULT_SECTION, page.text))
        if not html:
            raise BrowserNavigationError(
                classify_browser_error("browser_evaluate returned no HTML"),
                "browser_evaluate_no_html: no outerHTML result for the navigated page",
            )
        return html.encode("utf-8")

    # ------------------------------------------------------------------ TierFetcher
    def fetch(self, request: FetchRequest) -> FetchResult:
        method = str(request.method or "GET").upper()
        if method != "GET":
            # browser_navigate only issues GET. Faking a POST would execute the
            # page's own JavaScript and render whatever it decides, not replay
            # the persisted request/body — refuse explicitly instead.
            raise UnsupportedReplay(
                f"{self.name} cannot faithfully replay {method} requests; a browser "
                "navigation only issues GET. Refusing rather than downgrading."
            )
        if not self._is_enabled():
            raise TierUnavailable("browser MCP tier is disabled (FMD_BROWSER_MCP_ENABLED=0).")
        if self.guard is not None:
            self.guard.check()
        # The server is stateful: serialize every call. The session starts on
        # first use (no browser_open exists in the vanilla contract).
        with self._lock:
            self._get_session()
            navigate = self._call("browser_navigate", {"url": request.url})
            self._raise_tool_error(navigate, "browser_navigate")
            status, final_url = self._parse_navigation(navigate, request.url)
            # Vanilla omits the HTTP status for 2xx in the navigate text. The
            # upstream network ledger is the authoritative source for the
            # document response; static=true is required to see it.
            ledger = self._call("browser_network_requests", dict(_NETWORK_REQUESTS_ARGS))
            if ledger.is_error:
                logger.warning(
                    "browser_network_requests failed for %s: %s", request.url, ledger.text[:200]
                )
            document = _document_in_ledger(_parse_network_ledger(ledger), request.url, final_url)
            if document is not None:
                ledger_url, ledger_status = document
                status = ledger_status
                final_url = final_url or ledger_url
            if status is None:
                return self._honest(
                    request.url,
                    0,
                    "mcp_browser_no_http_status: neither browser_navigate nor "
                    "browser_network_requests published a status for the document",
                    method,
                )
            if final_url is None:
                return self._honest(
                    request.url,
                    0,
                    "mcp_browser_no_final_url: neither navigate nor the network "
                    "ledger published the document URL",
                    method,
                )
            body = self._read_body()
        if self.policy.max_page_bytes and len(body) > self.policy.max_page_bytes:
            raise BrowserNavigationError(
                classify_browser_error("page too large"),
                f"page is {len(body)} bytes (cap {self.policy.max_page_bytes})",
            )
        if self.guard is not None:
            self.guard.record_success()
        return FetchResult(
            url=request.url,
            final_url=final_url,
            status=status,
            headers={},
            body=body,
            fetcher_tier=self.name,
            method=method,
        )

    def close(self) -> None:
        """Terminate the spawned server (or the injected session)."""
        with self._lock:
            session = self._session
            self._session = None
        if session is None:
            return
        closer = getattr(session, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception as exc:  # noqa: BLE001 - close must never raise
                logger.info("browser MCP close failed: %s", exc)
