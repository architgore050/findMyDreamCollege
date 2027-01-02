# Contract — stage 01 `crawl`

**Status:** contract v1 (proposed; `contract_version` is not yet in code/config — see §4).
**Base:** `6979e821154e77931a0be67919e401e78097ae40`. **Chain position:** first stage of
`e2e: [crawl, ingest, plan, acquire, extract, gapfill, verify, programmes, score]`
(`config/pipeline.yaml:303`). Prelude neighbour: `ingest` (stage 02 in registry order,
runs after crawl in the chain) maintains the `institution_domains` queue crawl consumes.
**Stage argv:** `fmd crawl --limit {limit}`, `count_key: planned`, `categories: [network, frontier]`
(`config/pipeline.yaml:176-182`). Companion: fact schema in `packages/pipeline/CONTRACT.md`.

Recording surfaces used by §§3–4 (all stages): stage `RunSummary.counts` → sorted JSON in
`summary.json` and `pipeline_runs.counts_json` (`fmd/orchestrate/ledger.py:278-292`,
migration `0003:71-82`); chain run dir `events.ndjson`/`manifest.json`/`raw/`
(`docs/.../21-pipeline-orchestration-logging.md` §4); logs-manager report
`<run_dir>/logs/quality-stats.json` + `logs/<run_id>/quality-stats.json` + mirrored
`pipeline_run_quality{stats_json,insights_json,incidents_json}` (migration `0014:19-29`).

## 1. INPUT promise (what crawl may assume)

| Guarantee | Enforced by |
|---|---|
| Seed registry: `config/sources.yaml:sources[]` rows carry `id,name,base_url,kind,format,cadence_days>0,trust,adapter,enabled,seeds[],params,abstain`; blank `id/name/kind/format/adapter` rejected at load | `fmd/config/models.py:157-184`; DB projection `sources` (`0001:35-50`, `trust ∈ high\|medium\|low`) |
| Only `enabled` sources run; unknown/disabled selected id is an error, never silently skipped | `fmd/orchestrate/orchestrator.py:458-480`; adapter built `:317-323` |
| Registry extras present: `url_reject_patterns`, `url_priority{high_weight:20,low_weight:-20}`, `crawl.claim_min_share=1` (`<1` is an error — superseded as the fair-claim rule by domain exhaustion in §2), `web_politeness.crawl.domain_exhaustion`, `web_politeness.crawl.max_domains_per_run` (`FMD_CRAWL_MAX_DOMAINS`) | `config/sources.yaml:13-21,35-82,90-91`; `config/acquire.yaml:web_politeness.crawl`; `fmd/orchestrate/orchestrator.py:1029-1051` |
| Durable queue `crawl_frontier`: PK `url`, `domain`, `priority`, `next_allowed_at`, `attempts≥0`, `state ∈ queued\|in_progress\|done\|failed\|quarantined`; extensions `source_id,extraction_family,entity_id` (no FK, by design), `http_method/body/headers`, `document_role`, `expired_at` (404/410 marker) | `0001:240-255`, `0003:60-63`, `0002:100-109`, `0017:15-16`, `0018:12-17`; shapes `fmd/db/repositories.py:883-958` |
| Enqueue is idempotent by URL: terminal rows keep `state` + `GREATEST(next_allowed_at)`, live rows `LEAST(...)`; enqueue stamps `queued`, `priority = ref.priority + url_priority(url)`, `domain = registrable_domain(url)` | `fmd/frontier/queue.py:128-151`; `fmd/orchestrate/crawl.py:145-161` |
| Institution demand queue `institution_domains{domain PK,seed_url,entity_id FK,state ∈ pending\|queued\|planned\|skipped,priority,attempts,retry_after,resume_pending,caps_version}`; targets = `[*seeds, *discovered]`, admitted one domain at a time; entity hints from **all** rows, cap 5000 | `0004:64-76`, `0016:17-24`, `0028:25-39`; `fmd/orchestrate/crawl.py:231-267,444-481`; `orchestrator.py:67-69,696-714` |
| Enumeration cursor `crawl_enumeration{source_id,seed_url,state ∈ pending\|in_progress\|done,pages_read,cursor jsonb}` resumes non-`done`, restarts `done` fresh | `0023:22-36`; `fmd/orchestrate/crawl.py:693-719` |
| **Volume profile:** discovery is *unbounded by `--limit`* (`--limit` bounds drain attempts only) but **admission-bounded by queued depth**: past `web_politeness.crawl.admission_max_queued` (default 1000; decision record in `config/acquire.yaml`) neutral/low refs are deferred in their enumeration cursors and counted `deferred_by_cap`, high-priority refs still admitted. Institution caps: `max_depth:2, max_pages_per_domain:50, pages_per_cycle:200, max_page_attempts:3, max_domain_attempts:3` | `fmd/orchestrate/crawl.py` (`_admission_verdict`); `config/sources.yaml:1022-1065`; `config/acquire.yaml:web_politeness.crawl` |
| Revival of `failed`/404-expired rows after recheck stamps, capped `revive_max_per_run: 25`; leftover `in_progress` requeued at drain start | `config/acquire.yaml:607`; `fmd/orchestrate/crawl.py:888-957` |
| **UNKNOWN/error semantics:** missing counter = UNKNOWN (`null`), never 0; defined effective counters are emitted as explicit 0. Per-source abstention (`SourceUnavailable` → `plan.abstained.<reason>`) is a recorded outcome, not a stage failure; a zero-effective crawl exits 0 with `zero_work` warning | `fmd/orchestrate/ledger.py:155-211`; `fmd/orchestrate/crawl.py:546-569`; `orchestrator.py:598-635` |

Crawl does **not** read `retry_state` (migration `0015`): its retry ledger is
`crawl_frontier{attempts,next_allowed_at,state}` — attempts<5 → `queued`+backoff
`min(max, 60·2^(attempts-1))`, ≥5 → `failed`+7d recheck, blocked → `quarantined`
(`fmd/frontier/queue.py:513-549`).

## 2. OUTPUT promise (what acquire/ingest may assume)

- **Snapshots (evidence bytes).** Created only on non-duplicate 2xx:
  `snapshots{id,document_id FK,sha256 ~ ^[0-9a-f]{64}$,bytes_path,fetched_at,fetcher_tier,content_type,headers_json,UNIQUE(document_id,sha256)}`
  + `text_sha256,dedupe_basis ∈ raw_bytes\|extracted_text\|identity`
  (`0001:110-120`, `0007:70-82`). Bytes content-addressed `objects/<sha[:2]>/<sha>`,
  atomic fsync write, corrupt-existing refuses overwrite
  (`fmd/store/snapshot_store.py:84-136`). A 2xx whose bytes contradict the URL
  (`.pdf`→HTML) is **never** snapshotted → `CONTENT_MISMATCH` + frontier retry
  (`fmd/orchestrate/crawl.py:1548-1567`).
- **Documents.** `documents{url UNIQUE,domain,kind,etag,last_modified,robots_decision,robots_checked_at,http_status,source_id,extraction_family,entity_id,role,plan_state,plan_confidence,plan_reason}`
  with `role ∈ inventory\|navigation\|evidence` and
  `plan_state ∈ planned\|linked\|needs_review\|abstained\|not_applicable`
  (`0001:93-108`, `0003:27-47`, `0004:28-48`). NULL `entity_id` + `needs_review` =
  abstain, never guessed. Terminal 404/410 also upserts the document row.
- **Frontier bookkeeping per outcome** (`fmd/orchestrate/crawl.py:1337-1431`,
  `fmd/frontier/queue.py:469-549`): 2xx stored/deduped → `done`+yield credit;
  304 → `not_modified`, `pages=0`; 404/410 → `expire()`: `done + expired_at =
  now+not_found_recheck_s(90d)`, no yield credit; robots-refused → `abstained` +
  document row persisted like terminal-404 (`robots_decision` + decision-time
  `robots_checked_at` from `RobotsDecision.checked_at`, never apply-time), policy
  blocks parked until `checked_at+ROBOTS_TTL(24h)`, transient unreachable keeps
  the frontier short backoff;
  other failures → `failed`/`fetch_failed.<kind>` (retryable keeps stage green);
  timeout → `timeout_requeue_s=1800` → `timeout_deferred`, or `parked_timeout` at
  `max_attempts`. Claim-before-fetch: `in_progress` is committed pre-fetch (`:1071-1074,1308-1314`).
- **Dedupe.** Order: unchanged-content → cross-URL `duplicate_sha256` → duplicate text
  hash → simhash (non-PDF only) → identity (`fmd/orchestrate/crawl.py:1784-1874`;
  modes/bases `fmd/fetch/dedupe.py:52-56`). PDF dropped only on identical full extracted
  text. Duplicate ⇒ **no snapshot**, but the decision persists on `documents`
  (`text_sha256,dedupe_mode,dedupe_basis,dedupe_similarity,dedupe_reason,dedupe_compared_document_id,dedupe_simhash`);
  exact-byte dup → alias `plan_state=not_applicable` (`crawl.py:1675-1703,1876-1893`).
- **Robots/politeness (invariant 9).** Robots checked **before any fetch tier**:
  disallowed → zero fetches (`fmd/fetch/ladder.py:552-561`). Robots cases:
  `policy` (honour), 4xx≠401/403 → allow+conservative delay, 401/403/5xx/transport →
  transient abstain, never persisted as policy; TTL 24h / transient 10min
  (`fmd/fetch/robots.py:71-83,377-428`). Per-registrable-domain (eTLD+1) token bucket
  1 rps + jitter + `Crawl-delay`; 5×5xx → quarantine 6h; `Retry-After` honoured;
  truthful UA (`fmd/fetch/politeness.py:32-38,116-138,195-298`; `ladder.py:221,574-576`).
- **Fair claim (ratified 2027-01-02):** depth-first domain exhaustion with a
  total domain cap, replacing per-source round-robin (`claim_min_share`
  rows/turn). Admit up to `web_politeness.crawl.max_domains_per_run` (env
  `FMD_CRAWL_MAX_DOMAINS`; scale ladder small ≤3 / medium ≤10 / large ≤30
  exhausted domains) and exhaust 100% of each admitted domain's due relevant
  URLs — attempted, stored, or accounted with an explicit coded reason
  (failure, robots refusal, cooldown/deferral) — before moving to the next
  domain (`web_politeness.crawl.domain_exhaustion`). Politeness (robots,
  `Crawl-delay`, 1 rps/registrable domain) constrains pacing; it is not a
  throughput bar. Drain budget in pipeline mode = whole due backlog,
  `--stage-limit crawl=N` overrides (`fmd/orchestrate/pipeline.py:646-666`).

## 3. Measurable quality gates (4 signals, crawl-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | No silent wrong evidence: bytes match URL kind, robots decision persisted, dedupe basis auditable | `documents.robots_decision/robots_checked_at`, `snapshots.fetcher_tier/text_sha256/dedupe_basis`, content-mismatch outcome (above); **no `provenance_coverage` exists at this stage** (claim-level concept, §extract) | `documents`, `snapshots`, scrape-failure log (below) |
| **Coverage** | Planned/enqueued/attempted/done reconciliation; abstentions have reasons | counts `planned,enqueued,already_done,already_failed,stale_skipped,revived,recovered_in_progress,attempted,deferred_by_cap,admission_over_cap,plan.abstained.<reason>,url_priority.{discovered.,}{high,neutral,low}`; `metadata.admission{bound,queued_at_start,deferred_by_cap,deferred_streams}`; `metadata.frontier{queued,in_progress,done,failed,quarantined}`, `metadata.drain{budget,queued_at_start,due_at_start,attempted,done_at_start,done_after,attempted_by_source,deferred_by_source}`, `metadata.institution_queue{planned,partial,skipped,cooled,deferred,zero_ref,failure_reasons}`, `metadata.saturated/saturation` (threshold 0.9) | `summary.json` counts+metadata; `pipeline_runs.counts_json`; quality-stats `crawl_insights[]` (`logs_manager.py:1289-1329`) |
| **Scalability** | Exhaustive capture of admitted domains within the total domain cap; throughput figures are diagnostics, not gates | Ratified 2027-01-02 (requirements.md §crawl; scale ladder in `.opencode/skills/phase-improvement-loop.md`): for every admitted domain up to `web_politeness.crawl.max_domains_per_run` (`FMD_CRAWL_MAX_DOMAINS`), 100% of due relevant URLs attempted/stored/accounted before moving on (explicit coded reasons for failures, robots, cooldown/deferral); `metadata.domain_exhaustion.domains_exhausted` ≤3 (small) / ≤10 (medium) / ≤30 (large), bounded by `metadata.domain_exhaustion.domain_cap` (`metadata.domain_exhaustion_config{enabled,max_domains_per_run}`); 0 robots/politeness violations; dedupe basis auditable on 100% of stored docs; `effective = stored + not_modified`; frontier non-growing within the admitted domain set. Diagnostics (never pass/fail gates): `URL/s`, `E[T]`, fetched MB/s, `max_d ΣT_d`, `metadata.domain_exhaustion{enabled,active_domain,domains_exhausted,domains_remaining,domain_cap,active_domain_deferred_by_cap,exhausted_domains,domains_remaining_by_domain,per_domain}` (`per_domain[domain] = {due,attempted,stored,failed,cooldown,deferred_by_cap,status}`), `metadata.admission{bound,queued_at_start,deferred_by_cap,deferred_streams}` + `metadata.admission_per_domain_cap`, `metadata.drain.concurrency{max_in_flight,distinct_domains,peak_submitted,peak_running,submit_window,submit_window_multiple}`; `stage.end.throughput_per_s` is **attempted-based** for crawl (`attempted/duration`, plus explicit `attempted_throughput_per_s`; planned-based figure retired — `items_out` still reports the count_key); httpx transfers carry a registry total-transfer deadline (`base + content_length/min_rate`, clamped; a transfer-phase rate projection past the deadline aborts early; expiry → `transfer_timeout` → existing timeout path, surfaced in quality-stats `crawl_insights` fetch-completions + transfer-timeout parks); insights `throughput_per_s`, `duration_ms`; quality-stats `rss_peak_mib_by_stage` (GPU n/a: `categories:[network,frontier]`) | summary metadata; `events.ndjson` (`stage.end.throughput_per_s`); quality-stats; `data/scrape-failures/completions-YYYYMM.jsonl` (every fetch: `{ts,url,domain,tier,elapsed_ms,bytes,status,kind}`) |
| **Logging** | Real per-ref progress, failures attributable | cumulative `{counts,event:planned\|drained,source:crawl_ref}` lines (`crawl.py:381-399`); counts `fetched,stored,deduped,not_modified,rejected,failed,fetch_failed.<kind>,abstained,blocked_by_robots,unreachable_disallow,parked_timeout,timeout_deferred,network_unavailable`; detail bounded `MAX_RETAINED_OUTCOMES=1000` with `metadata.detail_bounded{kept,dropped,total,by_kind}` — counters stay exact (`ledger.py:59-64,218-236`) | `events.ndjson`, `logs/quality-stats.json`, `incidents/*.json`, `data/scrape-failures/failures-YYYYMM.jsonl` (`FetchFailure{ts,url,final_url,status,error,kind,tier,robots_reason,method,elapsed_ms,institution,stage}`, `fmd/fetch/failure_log.py:54-95`) |

Effective-work definition: `effective = stored + not_modified`
(`fmd/orchestrate/ledger.py:38`, `CRAWL_EFFECTIVE_COUNT_KEYS`, imported by every
consumer). A unit of effective work is a distinct page that preserves usable
evidence: `stored` writes a new snapshot, `not_modified` is a conditional
revalidation keeping an existing snapshot valid. `fetched` is the same page as
`stored`/`deduped` and must not double-count it; `deduped` adds no new evidence;
`rejected` (404/410), failures, abstentions, deferrals and queue bookkeeping are
not work, so a 404-only or dedupe-only crawl reports `effective=0` and the
zero-work warning. Real-work gate: `attempted ≥ 0` (`min_count: 0` — a drained
frontier is legal), judged on `ok` flag (`config/pipeline.yaml:316-328`). Note the
known split: pipeline `count_key: planned` vs insights fallback sum above
(`pipeline_insights.py:22`).

## 4. Producer stamp

**Required on every crawl output** (proposed v1): `stage:"crawl"`, `contract_version:1`,
`code_sha` (+`git_dirty`), `produced_at`, `run_id`, per-file config hashes
(`sources.yaml`, `acquire.yaml:web_politeness`, `pipeline.yaml`), `caps_version`,
`planner_version` where `_plan()` writes plan columns.

**Proposed home:** a `contracts:` block in `config/pipeline.yaml` next to `version: "1"`
(`contracts: {crawl: 1, acquire: 1, extract: 1, verify: 1, score: 1}`), validated by the
existing loader (`fmd/orchestrate/pipeline_config.py:218-220`), read into
`RunSummary.metadata["producer_stamp"]` (immediate carrier, no migration), then mirrored
from `manifest.json:plan` (`pipeline.py:759-793`, holds `git_sha,git_dirty,config_sha256`).

**Present today:** pipeline-runner path only (`manifest.json`, `run.start` event);
`institution_domains.caps_version`; quality-stats `schema_version:4` (logs-manager, not crawl).
**Gaps (verified by absence):** standalone `fmd crawl` summary has **no** `git_sha`/
`config_sha256` (`ledger.py:199-211`); DB rows (`documents/snapshots/crawl_frontier/
crawl_enumeration/pipeline_runs`) carry none of `code_sha/config_*/contract_version/
planner_version`; `SqlLedger` persists only `{counts,errors,status}` — `drain/frontier/
robots` metadata is **lost in DB**; `config_sha256` hashes `pipeline.yaml` only, not
`sources.yaml`/`acquire.yaml`; crawl's internal `_plan()` does not stamp `planner_version`
(PlanStage does, `orchestrate/plan.py:1749`).

## 5. Known deviations

- ⚠️ **“25k queued vs ~5k done” — UNVERIFIED** (no such numbers in code/config; doc-only
  mention at `05-gaps-…md:1095`). Mechanism verified: unbounded discovery vs finite
  `--limit` grows `queued` by construction; historical analogue drained13ad:
  2354–2605 enqueued/cycle vs 50 attempted, +4016 rows/2.5h. Mitigations:
  `drain_crawl_budget = whole due backlog` (drain side) and the admission bound
  (`admission_max_queued`, discovery side; see §1 volume profile) — counts today
  need a run artifact, not code.
- ⚠️ **“~0.05 URL/s in the 10h run” — UNVERIFIED.** Nearest recorded figure in code:
  drained13ad `7835s, 249 fetched ≈ 0.032/s` *before* cross-domain concurrency
  (`config/acquire.yaml:541-544`). Both the fixed 0.25 URL/s bar derived from
  that corpus and the subsequent 2026-12-29 `W/E[T]`-efficiency / makespan bar
  were retired by the owner ruling of 2027-01-02 (§2–3, `requirements.md` §crawl):
  URL/s, `E[T]`, fetched MB/s and `max_d ΣT_d` are diagnostics only, and scale
  is measured in exhausted domains. Mechanisms that still produce 20–30s+/URL: serial
  institution BFS (`adapters/institution_site.py:1018-1030`), one-fetch-per-domain with
  `max_in_flight=8` default (`acquire.yaml:557`), ordered head-of-line application
  (`crawl.py:1101-1118`), politeness sleeps (`politeness.py:195-260`), ladder stacking
  httpx 20s → curl 25s → browser ≥3×60s calls under a global lock → Firecrawl 60s
  (`ladder.py:624-635`, `mcp_browser.py:339,391,490-549`), robots pre-fetch, backoff parking.
- Producer stamp absent on evidence rows (§4) — downstream cannot prove reuse-safety today.
- `config_sha256` covers `pipeline.yaml` only; crawl behaviour also depends on
  `sources.yaml` + `acquire.yaml:web_politeness`, hashed nowhere.

## 6. Frozen-corpus boundary (crawl shadow harness)

Not offline-replayable from DB alone (live fetch, `fetched_at=now()`, robots TTL).
Freeze **inputs**: `config/{pipeline,sources,acquire}.yaml` + per-file sha256 + env-by-name;
tables `sources, crawl_frontier` (incl. `http_body,request_headers,expired_at,document_role`),
`institution_domains` (incl. `caps_version,retry_after,resume_pending`), `crawl_enumeration`
(cursor JSON is adapter-owned opaque), `domain_politeness`, `documents` (etag/last_modified/
request shape for conditional replay), `entities`, `schema_migrations`; snapshot objects
`objects/<aa>/<sha256>` for all referenced `snapshots.sha256` (cross-run dedupe owner lookup).
Freeze **seam**: inject recorded `FetchResult{…}` fixtures via
`Orchestrator(fetcher=…,adapter_factory=…)` (`orchestrator.py:220-323`), or accept
live-network variance explicitly. Freeze **expected outputs**: `documents/snapshots/
crawl_frontier/institution_domains/crawl_enumeration/domain_politeness` deltas,
`pipeline_runs/pipeline_run_quality` rows, run-dir `summary.json/events.ndjson/manifest.json/
logs/quality-stats.json`, appended scrape-failure lines. Stamp the corpus with §4 fields
(captured externally today — the code does not emit them).
