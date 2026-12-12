# 18 — Scrape-failure log (what we lose to blocked/failed fetches)

Status: implemented 2026-11-23 (FMD-CLOUD-025, PR A). Scope: the fetch ladder's
single logging exit, the append-only JSONL log, and the `fmd failures` report.

The crawl measures what we *got*. Nothing measured what we *lost* — the good
university whose site robots-blocks us, the affiliation page that 404s, the
council portal that DNS-fails on hostel wifi. This log answers exactly one
question: **which institutions did the scraper lose out on, and why?** The
unit of loss is the institution, never a percentage: a site that blocks us
blocks everything we wanted from it.

## 1. What it is

Every failed fetch is appended as one JSON line to an append-only log.
`FetchLadder.fetch()` is the single logging exit (`_fetch_impl` stays
untouched below it), so every failure outcome is captured exactly once:

- transport exceptions mapped to the shared taxonomy (`13-network-robustness.md`),
- `robots_disallowed` refusals (invariant 9 — we honour robots),
- `domain_quarantined` politeness quarantine,
- `unsupported_replay` refusals,
- 404/410/4xx/5xx answers,
- `all_tiers_blocked` (every tier got a block signal),
- stage-level aborts (`NetworkUnavailable`, `TierUnavailable`) are logged, then
  re-raised unchanged.

Successes (200/304) are never logged. Logging is best-effort: `record_failure`
swallows every error, so the fetch path cannot break on logging (invariant 8:
append-only evidence — records are never mutated or deleted).

## 2. Storage

| knob | default |
|---|---|
| directory | `<repo>/data/scrape-failures` (override: `FMD_SCRAPE_FAILURES_DIR`) |
| files | `failures-YYYYMM.jsonl`, one per month, appended |
| committed | yes (`.gitignore` `!data/scrape-failures/**`) — the log is evidence |

One record (`fmd/fetch/failure_log.py:FetchFailure`): `ts` (ISO8601 UTC),
`url`, `final_url`, `status` (0 = no HTTP answer), `error`, `kind`, `tier`,
`robots_reason`, `method`, `elapsed_ms`, `institution`, `stage`. The
`Orchestrator` passes `stage="crawl"`; other callers may tag their own stage.

`institution` comes from `institution_hint(url)`: the **longest prefix match**
of the URL against every `base_url` in `config/sources.yaml` → that source's
`name`. A URL no source claims is `unresolved` — the log keeps the URL so the
gap stays visible instead of inventing an attribution.

## 3. Failure taxonomy (`kind`)

| kind | meaning | how to read it |
|---|---|---|
| `robots_disallowed` | robots refusal; read `robots_reason` | `disallowed_by_robots` is a real policy block (off-limits until a human agreement); `unreachable_disallow` means robots.txt itself was unreachable (DNS/TLS/timeout) and deserves a retry, not a permanent block |
| `http_404` / `http_410` | page gone | the link rotted; rediscover the page or drop the source entry |
| `http_error` | any other >= 400 | one bad endpoint or a moved path |
| `dns_failure`, `connect_timeout`, `connection_error`, `tls_error`, … | transport faults (full table: `13-network-robustness.md`) | flaky link or dead host; retry on a better connection |
| `all_tiers_blocked` | 403/429/503 from every tier | the site is fighting us; do not hammer it |
| `domain_quarantined` | politeness quarantine after timeouts | we caused the outage window; wait |
| `status_0`, `NetworkUnavailable`, `TierUnavailable` | no HTTP answer / stage abort | run-level problems, not site-level ones. `NetworkUnavailable` now fires only when transport failures span ≥2 distinct registrable domains (single-host timeouts are per-host backoff, see `13-network-robustness.md` §1) |

## 4. Reading the log

```
fmd failures                     # table, top 10 institutions
fmd failures --top 25            # more institutions
fmd failures --since 2026-11-01  # ISO8601 UTC cutoff (plain string compare on ts)
fmd failures --json              # machine-readable aggregate (same shape as below)
```

Table rows are sorted by failure count, then name; `unresolved` rows carry no
sample URLs because attribution failed, not because the fetch succeeded.

```json
{
  "total": 4,
  "by_institution": {
    "NIRF rankings (institution-level proxy only)": {
      "n": 2,
      "kinds": {"http_404": 1, "robots_disallowed": 1},
      "first_ts": "...", "last_ts": "...",
      "sample_urls": ["https://www.nirfindia.org/..."]
    }
  },
  "unresolved": {"n": 1, "kinds": {"dns_failure": 1}},
  "top_institutions": ["NIRF rankings (institution-level proxy only)"]
}
```

## 5. The "lost good universities" analysis

Read the report top-down:

1. **Top institutions by failure count** — each row is a university/source we
   repeatedly failed to fetch. High counts on one institution are a campaign,
   not noise: assign a human to unblock it (fix the URL, ask for permission,
   or find a mirror source in the registry).
2. **Kinds per institution** say what kind of unblocking:
   - `robots_disallowed` = a real block → only a human/policy fix helps;
   - `http_404`/`http_410` = the page is gone → rediscover or re-seed;
   - transport kinds = flaky network or dead host → retry later, check the host;
   - `all_tiers_blocked` = the site is fighting us → respect it (invariant 9)
     and look for an alternative source.
3. **`unresolved`** URLs are crawl-frontier discoveries outside the registry;
   promote the good ones into `config/sources.yaml` so future losses are
   attributed.

## 6. Join with the database

The log says we lost fetches; the DB says whether we lost *data we needed*.
Check coverage for a failing institution before spending effort on it:

```sql
-- Have we ever snapshotted anything from the failing host, and how stale is it?
SELECT d.domain, count(*) AS documents, max(s.fetched_at) AS last_snapshot
FROM documents d LEFT JOIN snapshots s ON s.document_id = d.id
WHERE d.domain = 'www.nirfindia.org'        -- host from a sample_url
GROUP BY d.domain;

-- Do we already hold programme rows for the failing institution?
SELECT e.canonical_name AS institution, count(p.id) AS programme_rows
FROM entities e LEFT JOIN programmes p ON p.institution_id = e.id
WHERE e.kind = 'institution'
  AND e.canonical_name ILIKE '%national assessment%'  -- paste `fmd failures` name
GROUP BY e.canonical_name;
```

An institution with zero programme rows **and** a wall of failures is the
highest-value next target: it is exactly the university our shortlist is
missing. An institution with rich rows and one stale 404 can wait.

## 7. Yield fixes (2026-11-30, `v1/scrape-yield-fixes`)

The 2026-11 log (96 records / 59 URLs) traced the losses to three causes. The
fixes change *planning and waiting*, never the failure taxonomy above.

| cause | fix | registry key |
|---|---|---|
| 38 `http_404` records (placeholders such as `naac-stations/xxxxxxxxx`, stale AIIMS `/en/*` paths) | `config/sources.yaml:url_reject_patterns` filters every adapter ref in `Crawler.plan()` (`stale_skipped` count) and every institution-site link before a hop is spent. A 404/410 row is `expire()`d: state `done`, future `next_allowed_at`, **no yield credit**; an idempotent re-discovery keeps the later stamp (`GREATEST`) instead of pulling it into the past. | `url_reject_patterns`, `not_found_recheck_days: 90` |
| 34 `unreachable_disallow` records (TLS×5, timeout×3, DNS×2 while fetching robots.txt) | robots origin is canonicalised (lowercase host, no userinfo/trailing dot, http→https per registry); robots uses a short 8 s read timeout instead of the 20 s page budget; a TLS/timeout fault may retry once on the next **HTTP-like** tier (same robots file, truthful UA). If all tiers still fail, the conservative `unreachable_disallow` is unchanged. | `web_politeness.fetch.robots`, `canonicalise_https`, `robots_escalate_transport`, `ca_bundle` |
| ~15 % of run-02 wall time on read timeouts | per-tier and per-host timeouts, bounded retries and a registry-sized cooldown for timed-out refs (`timeout_deferred` count) so a long run cannot re-queue the same ref every 60 s. Frontier exponential backoff is capped. | `web_politeness.fetch.tiers/hosts/retry`, `timeout_requeue_s: 1800`, `max_frontier_backoff_s: 1800` |

`ca_bundle` is **additive** to the system trust roots via an SSLContext; a bad
path degrades to system roots. TLS verification is never disabled, robots is
never bypassed, no auth/CAPTCHA workaround or paid fallback exists, and no
concurrency/rps knob was raised (invariant 9).

**Limitations, honestly:** placeholder/stale patterns are dated registry data
and must be maintained as sites republish paths; a `done` row (including an
expired 404) is not revalidated automatically in this patch — clearing it is a
manual frontier action; a timed-out ref becomes eligible again on a *later*
run, not never; the extra CA bundle must be supplied by the operator and no
bundle is shipped in the repo.
