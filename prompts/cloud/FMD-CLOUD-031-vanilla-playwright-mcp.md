# FMD-CLOUD-031-vanilla-playwright-mcp · switch browser tier to @playwright/mcp · wave w17

~~~~
You are the one-shot cloud coding agent switching the browser tier from invisible-playwright-mcp to vanilla Microsoft Playwright MCP. All English-only. Paid APIs stay out of scope.

REPO: https://github.com/architgore050/findMyDreamCollege.git
BASE SHA: d7f3e3a8f825b3d917d500eca1f8dab022462768
1. `git switch -c v1/vanilla-playwright-mcp` from main; verify HEAD (sync base if it moved).
2. `git push origin v1/vanilla-playwright-mcp` immediately; commit + push per step.
3. End: PR → main.

WHY
Operator reported an IP block by GoDaddy and wants the stealth browser replaced with vanilla Playwright MCP. IMPORTANT HONESTY: robots.txt is enforced by OUR ladder (`fmd/fetch/robots.py`) before any browser tool call; the last E2E run had 0 robots refusals. A vanilla MCP server will not change that enforcement, and without stealth it may see MORE 403/WAF blocks, not fewer. Do not claim this switch fixes the IP block; it removes the stealth/headed-browser behavior the operator objected to. Never bypass auth/CAPTCHA or WAF blocks.

READ FIRST
- packages/pipeline/fmd/fetch/mcp_browser.py (current invisible contract: browser_open / browser_navigate / browser_read_html)
- packages/pipeline/fmd/fetch/ladder.py + robots.py (politeness; do NOT weaken)
- packages/pipeline/fmd/fetch/failure_log.py (tier names)
- config/acquire.yaml + .env.example (STEALTHFOX_* / FMD_BROWSER_MCP_* variables)
- docs/product-development-cycle/19-free-web-data-stack.md and 11-inference-runbook.md
- tests/test_fetch_mcp_browser.py and test_fetch_ladder.py

TASK
1. Default browser MCP becomes vanilla `@playwright/mcp` over stdio. Set defaults:
   `FMD_BROWSER_MCP_COMMAND=npx`, `FMD_BROWSER_MCP_ARGS=-y @playwright/mcp@latest` (pin a tested version if a stable tag exists). Keep env overrides. Remove/ignore STEALTHFOX_* passthrough for this tier and drop those vars from .env.example (keep harmless comments only if needed).
2. Adapt `fmd/fetch/mcp_browser.py` to the VANILLA tool contract (research the installed/current @playwright/mcp tool names before coding):
   - no `browser_open`; the first `browser_navigate` starts the browser.
   - get HTML via `browser_evaluate` (`document.documentElement.outerHTML`) or the closest equivalent; text fallback via `browser_snapshot`.
   - parse status/final URL from the navigate result; if unavailable, return an honest status-0 error result with a precise reason instead of claiming 200.
   - keep one lock, lazy session, close(), TierUnavailable on missing command, and one-action-per-turn behavior.
   - rename tier to `playwright_mcp` in failure logs/config/docs; keep the `TierFetcher` protocol unchanged.
3. Keep robots enforcement in `fmd/fetch/ladder.py` untouched. Add a test that a robots-disallowed URL is refused before the MCP tier is called.
4. Add a registry-driven politeness note/knobs (do not hardcode): document that without stealth, 403/WAF blocks are more likely; keep `FMD_DEFAULT_RPS` / `FMD_MAX_PAGES_PER_DOMAIN_PER_DAY` as the response. No block evasion.
5. Update tests for the vanilla shapes with a fake session (no real browser/network in CI); regenerate any committed mock reports if tier names changed.
6. Gates: ruff, offline pytest, DB pytest, golden provenance 1.0, verdict-live replay/dry-runs. Use pipefail; report exact counts.

SCOPE: fmd/fetch/mcp_browser.py, ladder/robots (read-only), failure_log tier names, config/acquire.yaml, .env.example, docs 19/11, related tests/reports. Forbidden: paid SDKs/APIs, real .env, apps/infra/db migrations, config/sources.yaml.

REPORT (≤400 words): tool mapping (old→new), exact default command, tests/gates counts, PR URL, and the honest caveat that this does not fix IP blocks or change robots enforcement.
~~~~
