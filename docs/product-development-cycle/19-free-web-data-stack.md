# 19 — Free web data stack (vanilla Playwright MCP browser + Firecrawl Local + SearXNG)

Status: implemented 2026-11-27 (FMD-CLOUD-027, branch `v1/free-web-stack`).
Scope: the fetch ladder's browser/stealth tiers, the verdict-live discovery actions,
and the lifecycle tooling around them.

The diagnosis in `reports/eval-verdict-live-20261126T150000Z.json` was clear:
the live verdict agent guessed course URLs (404s), tried Google (robots), and
ran out of turns — every verdict came back `unknown`. The fix is a **free,
self-hosted web stack**: a browser MCP tier (vanilla Playwright MCP since
FMD-CLOUD-031), a local
Firecrawl scrape/map tier, and SearXNG search for discovery. No paid API, no
cloud hand-off, ever (invariant 10).

## 1. What runs where

```
fetch ladder (fmd/fetch/ladder.py)
  1. HttpxFetcher            pooled httpx, HTTP/2, conditional GETs
  2. CurlCffiFetcher         browser TLS fingerprint impersonation
  3. PlaywrightMCPFetcher           fmd/fetch/mcp_browser.py (stdio MCP, vanilla)
  4. FirecrawlLocalFetcher   fmd/fetch/firecrawl_local.py (v2 API, local only)
  -> quarantine              every tier blocked; politeness wins (invariant 9)
```

Escalation is unchanged: only a block signal (403/429/503, `cf-mitigated`)
moves down the ladder; 404/410 stays terminal on the first tier; robots.txt is
honoured before any tier runs; failures land in the append-only scrape-failure
log (`docs/product-development-cycle/18-scrape-failures.md`).

**Local compute is part of the free stack, and it now manages itself**
(FMD-CLOUD-030, 2026-11-28): the 26B text model and Docling share the one GPU
through automatic resource phases (`fmd/orchestrate/gpu_phases.py`) — `fmd
acquire` stops the server, converts on CUDA, restarts it ready; `fmd extract
--batched` and the worker's extract tick do the same per cycle. No manual
`serve_local.sh stop/start` around conversions, and no paid inference:
`fmd metrics summary` (append-only JSONL under `data/compute-metrics/`) and
the `run_logged.sh` GPU heartbeat are the observability that keeps the free
stack auditable — see the inference runbook §6.2.

## 2. Vanilla Playwright MCP browser tier (FMD-CLOUD-031)

The stealth server is withdrawn. The third tier now drives Microsoft's own
`@playwright/mcp` over stdio with the official `mcp` SDK — this process never
launches a browser itself. **This tier has no stealth behaviour.** It does not
fix an IP block; without stealth, 403/WAF blocks are *more* likely, not fewer.
Robots.txt and the per-domain rate limit are still enforced by our ladder
before the tier is called, and no auth/CAPTCHA/WAF bypass is attempted.

- Server: <https://github.com/microsoft/playwright-mcp> (npm
  `@playwright/mcp`; latest published at research time **0.0.86**, backed by
  `playwright-core@1.66.0-alpha-2026-11-18`). Canonical stdio launch, exact:
  `npx -y @playwright/mcp@0.0.86 --headless --isolated` (Node.js 20+
  required). Upstream 0.0.86 is **headed by default** and opens a visible
  browser window on any host with a display; the command is hardcoded to `npx`
  and `--headless` is unconditional in `fmd/fetch/mcp_browser.py` (`_COMMAND`,
  `_DEFAULT_ARGS`). There is no command or args env override, no allowlisted
  executable alternative, and `PLAYWRIGHT_MCP_HEADLESS`,
  `PLAYWRIGHT_MCP_CDP_ENDPOINT`, `PLAYWRIGHT_MCP_EXTENSION`,
  `PLAYWRIGHT_MCP_CONFIG` and display vars are never forwarded, so headless
  cannot be turned off by an env or config knob.
- Tool contract, old → new:
  `browser_open` → **none** (the first `browser_navigate` starts the browser);
  `browser_navigate(url, wait_until)` → `browser_navigate(url)` (no
  `wait_until` in vanilla); `browser_read_html(mode="full")` →
  `browser_evaluate(function="() => document.documentElement.outerHTML")`,
  with `browser_snapshot` as the text fallback; `browser_close` is owned by
  the session shutdown. `browser_network_requests({"static": true})` supplies
  the REAL document HTTP status (vanilla navigate text omits it for 2xx;
  `static` defaults to false and hides a successful document). The tier name
  is `playwright_mcp`.
- Navigate response (verified in upstream `response.ts`): a `### Page` section
  with `- Page URL: <final-url>` and **`- HTTP status: <code> ...` only for
  non-2xx responses**. For every navigation the tier reads the upstream
  network ledger (`network.ts` `renderRequestLine`): `### Result` lines shaped
  `N. [GET] <url> => [<status>] <reason>`. The document entry matching the
  requested or final URL supplies the REAL status (including 200) and final
  URL, preferring the landed entry in a redirect chain. Only when no matching
  entry exists (empty, `[FAILED]`, or tool error) does the tier return an
  **honest status-0 result** (`mcp_browser_no_http_status`) instead of
  inventing 200. Non-2xx statuses and final URLs (redirects, login walls)
  are parsed and kept. Tool results carry text blocks only (no
  `structuredContent`); explicit `status`/`url` fields are accepted if a
  future server adds them.
- The evaluate result is JSON-quoted HTML in a `### Result` section; only that
  section is decoded into the body (Playwright code / Page / Snapshot sections
  never leak into page bytes). A failed or empty evaluate falls back once to
  the snapshot accessibility text.
- The server is stateful: one lock serializes every call; the session is lazy
  and `FetchLadder.close()` terminates it. A missing command/SDK is a
  `TierUnavailable` and the ladder escalates past the tier.
- Config: only `FMD_BROWSER_MCP_ENABLED` (default 1). The hardcoded `npx`
  command and pinned, always-headless args live only in
  `fmd/fetch/mcp_browser.py`; there is no command or args override and no
  headless/CDP/extension/config forwarding. Other `PLAYWRIGHT_MCP_*` vars
  (e.g. `USER_AGENT`) are passed through, display vars are not, and there is no
  Xvfb preflight. `STEALTHFOX_*` / `INVISIBLE_MCP_*` are ignored and removed
  from `.env.example`. Install: `uv sync --extra crawl` (brings the `mcp` SDK)
  plus Node.js 20+; `npx` downloads the server on first use.
- Politeness response to a block is registry-driven (`config/acquire.yaml`
  `web_politeness`): keep `FMD_DEFAULT_RPS` low or drop the domain — never
  evade.
- Contract sources: upstream README
  <https://raw.githubusercontent.com/microsoft/playwright-mcp/main/README.md>
  (tools/options), the published npm tarball
  <https://registry.npmjs.org/@playwright/mcp/-/mcp-0.0.86.tgz> and its
  `playwright-core` bundle (`response.ts` / `navigate.ts` / `evaluate.ts`
  sections; `network.ts` for the ledger line shape) for the response shapes.
  Opt-in real-server contract tests
  (`FMD_MCP_INTEGRATION=1`, `FMD_FIRECRAWL_INTEGRATION=1`; skipped offline)
  replay a localhost-only origin so upgrades fail loudly on wire drift.
  Committed wire fixtures live in `packages/pipeline/tests/fixtures/mcp/`.

## 3. Firecrawl Local (free, local-only)

`firecrawl-local` is a single Rust binary that serves the Firecrawl v2 API on
`127.0.0.1:3002` — no database, no queue, no container. Scrape, crawl, map and
PDF/Office parsing run locally.

- Install (never automatic; needs Rust/cargo): `cargo install --locked
  --version 0.1.1 firecrawl-local` — 0.1.1 is the tested version
  (`FIRECRAWL_LOCAL_VERSION` in `scripts/firecrawl_local.sh`;
  env-overridable so upgrades are deliberate).
- Lifecycle: `scripts/firecrawl_local.sh start|stop|probe`. `start` always
  runs `FIRECRAWL_CLOUD=off firecrawl-local serve`, waits for the pinned
  health route (`GET /health`), writes the PID/log under
  `/tmp/opencode/firecrawl-local`, and **prints the no-cloud guarantee**.
  `stop` kills only the PID it started.
- `FIRECRAWL_CLOUD=off` means "nothing goes to Firecrawl Cloud" upstream
  (unrecognized values are also treated as off). The Python client adds a
  second, independent guard: a deep provenance scan (top level, `data`,
  `metadata`, nested containers) **fails closed** on any
  `source: firecrawl-cloud` — for scrape AND map — with
  `cloud_handoff_forbidden`; a cloud result is never silently accepted, and
  Alexandria (cloud-only) is never called. A **local** block (`blocked:
  true` with a local source) is honest instead: scrape reports the real
  status with `target_blocked` and an empty body (the ladder escalates or
  quarantines), and map refuses the leads (`FirecrawlTargetBlocked`) —
  never content, never mistaken for cloud taint.
- Local PDF/DOCX parsing runs through **`/v2/scrape`** (validated 0.1.1):
  the parsed text arrives as `data.markdown` while `metadata.contentType`
  still says `application/pdf`. The client labels every body by what it
  actually is (`text/html` for HTML, `text/markdown` for parsed documents
  and the markdown fallback), so downstream consumers never get a
  content-type that lies about the bytes. **`/v2/parse` is not usable
  locally** — it answers 501 `CLOUD_ONLY` with the cloud off; do not call it.
- Client config: `FIRECRAWL_LOCAL_ENABLED` (default 0 until the operator
  starts the server), `FIRECRAWL_LOCAL_URL`, `FIRECRAWL_LOCAL_TIMEOUT_S`,
  `FIRECRAWL_LOCAL_MAX_AGE` (default 0 = always fresh). httpx only — the
  `firecrawl` SDK is deliberately not used.
- Local supports `markdown`/`html`/`rawHtml`/`links`; JSON/summary formats are
  skipped and browser actions are ignored.

## 4. SearXNG (already wired)

Compose runs SearXNG on `${SEARXNG_PORT:-8888}:8080` with the JSON format
enabled (`infra/searxng/settings.yml`). The pipeline reuses the existing
client — `fmd/discover/searxng.py` (`SearxngClient.search(query) ->
list[DocumentRef]` with title/engine/score metadata). Do not write a second
SearXNG client. Host env: `SEARXNG_URL=http://127.0.0.1:8888` (or set
`SEARXNG_PORT`; the default matches compose).

Upstream engines can rate-limit a self-hosted instance; the limiter is off in
the committed settings for local use. If SearXNG is unreachable or returns
non-JSON, `SearxngClient` raises its typed unavailable error and verdict-live
journals it as a provider error — it never falls back to a paid search.

## 5. verdict-live discovery actions

The verdict-live research loop (doc 07 is the operator runbook) has two extra
actions, both **discovery only — leads never enter the evidence ledger**:
evidence still requires `fetch_url` + `cite_source`, and the sha256/verbatim
audit is unchanged.

- `{"action": "search_web", "query": "..."}` — free SearXNG search
  (`max_searches`, default 2). Results are title + url + engine leads.
- `{"action": "map_site", "url": "...", "query": "optional focus"}` — free
  Firecrawl Local site map (`max_maps`, default 2). Prefer it on an
  institution's own domain instead of guessing course URLs.

Hard caps are enforced in code (`--max-searches` / `--max-maps`; default
`--max-turns` is now 12). The system prompt forbids constructing Google (or
any search-engine) URLs and states that paid/cloud services are unavailable.
A missing or failing provider is an honest journal note plus a
`provider_errors` counter — there is no paid fallback to try.

## 6. Commands (operator host)

```
uv sync --all-extras                       # mcp SDK + everything else
scripts/firecrawl_local.sh start           # FIRECRAWL_CLOUD=off, waits for /health
scripts/firecrawl_local.sh probe
scripts/firecrawl_local.sh stop            # kills only its own PID

# verdict-live with discovery (model server first, per docs/v1/LOCAL-QUEUE.md):
set -a && . .env && set +a
uv run python -m fmd.cli eval --eval-kind verdict --stream verdict-live \
  --report-out reports/eval-verdict-live-<ts>.json
```

## 7. The no-paid-API policy (invariant 10)

Nothing in this stack talks to a paid endpoint: the browser tier is a local
MCP server, Firecrawl Local runs on localhost with `FIRECRAWL_CLOUD=off`,
SearXNG is a compose service, and the model router stays provider-agnostic
with local defaults. The paid/managed opportunities that exist upstream are
**documented, not implemented** — see
`docs/product-development-cycle/20-future-paid-web-services.md` before
considering any of them. Invariant 10 stands until an explicit product
decision says otherwise.

Politeness note (invariant 9): before public crawling, the operator adds this
exact line to `.env`, replacing `...` with a real, monitored address:

```dotenv
FMD_CONTACT_EMAIL=...
```

That value builds the default `findMyDreamCollege/<version> (+contact: <email>)`.
With no contact, the UA remains product/version-only and preflight warns; a
non-empty `FMD_USER_AGENT` is a full override, takes precedence over
`FMD_CONTACT_EMAIL`, and must include its own real contact. Missing or placeholder
contacts produce a warning rather than an error so dry-runs, tests and local
fixtures remain usable. Nothing in the codebase invents an address.
