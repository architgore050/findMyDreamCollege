# Contract — stage 06 `gapfill`

**Status:** contract v1 (proposed; `contract_version` is not yet in code/config — see §4).
**Base:** `ad75721cbaa26f3e6d14f7a9d9a1149f8858bda3` (citations verified on `77b3dde`; only `parse_cache.py` lines moved since). **Chain position:**
`extract → gapfill → verify` (`config/pipeline.yaml:303`); extract keeps the model server
alive for gapfill, which owns it from there (`config/pipeline.yaml:158-167,225-231`).
**Stage argv:** `fmd gapfill --limit {limit} --run-dir {run_dir}`, `count_key: gaps_processed`,
`categories: [llm, network, frontier, db]` (`config/pipeline.yaml:232-245`). Stage numbers
in the `contracts/` set are e2e chain positions; the first five contracts retain their
original sequential titles.

Recording surfaces: §3 of `crawl.md` applies for the flat counts (RunSummary → `summary.json`
+ `pipeline_runs.counts_json`; `events.ndjson` stage-end counts). ⚠️ Gapfill has **no**
logs-manager quality-stats section at all (§3) — its richest surface is the cumulative
run-dir `gapfill/summary.json`.

## 1. INPUT promise (what extract guarantees gapfill)

| Guarantee | Enforced by |
|---|---|
| Latest extraction per snapshot only: `DISTINCT ON (snapshot_id) … ORDER BY id DESC LIMIT 2000`, joined to documents/entities; scan bound `max_extractions_scanned: 2000` | `fmd/db/repositories.py:5496-5529`; `config/gapfill.yaml:57`; `fmd/gapfill/build.py:141` |
| Per-field outcomes read from `extractions.structure_json.outcomes[]` (`field/predicate/outcome/detail/char_*/window/abstain{reason_code,reason_text}`) — **not** the `outcome_counts`/`flags` aggregates in the same blob. A field `resolved` in **any** window is dropped; first non-resolved window wins; `outcome ∈ [abstained, unresolved, ambiguous]`; `abstain.reason_code ∈ {not_requested, not_in_source}` drops the field entirely | `fmd/gapfill/collect.py:42-93`; `config/gapfill.yaml:76,83`; shape `fmd/extract/validate.py:249-284` |
| Per-gap context re-read by immutable `extraction_id` (text + sections → hint); held URLs = all document URLs for the entity + gap URL. A superseding extraction mid-run cannot change a collected gap's context | `repositories.py:5531-5554`; `fmd/gapfill/build.py:162-199` |
| Exclusion state is durable DB state, not run memory: `gapfill_requests` + `gapfill_gap_cooldowns` (below) | `db/migrations/0020_gapfill_requests.sql:13-33`, `0027_gapfill_gap_cooldowns.sql` |
| Effective limit: `min(--limit, max_gaps_per_run: 25)`; `--limit=None → 25`; one invocation ≤25 gaps/cycle (the pipeline gate's `limit: 140` binds across drain cycles, never within one run) | `fmd/gapfill/stage.py:183-185`; `config/gapfill.yaml:15`; `config/pipeline.yaml:394` |

## 2. OUTPUT promise (what crawl/extract may assume)

Gapfill has exactly **two durable side effects and never writes a claim value** — no
`value` field exists in `GapResult`/`ReextractionRequest` (`fmd/gapfill/types.py:326-414`).
Focused claims later go through the normal extract→validate→claim path with spans
(`fmd/orchestrate/extract.py:414-415`).

- **Re-extraction requests.** `gapfill_requests{gap_id,snapshot_id,extraction_id,
  document_id,entity_id,family,field,predicate,question,hint,attempts,status,
  failure_reason}` (`0020:13-33` + attempts migration `0022`; insert
  `repositories.py:5611-5621`), consumed by the extract focused drain merged per
  snapshot with `reuse_extraction=True` (`extract.py:454-500`).
- **Frontier appends.** `FrontierSink.enqueue(url, priority=10)` → `crawl_frontier`
  upsert `ON CONFLICT (url)` (`stage.py:338-344`; `config/gapfill.yaml:92`;
  `fmd/frontier/queue.py:376-401`; `repositories.py:5932-5949`). ⚠️ Counter
  `frontier_appended` counts append **attempts** (`len(frontier_refs) or
  len(frontier_urls)`; `stage.py:269-270`) — a URL already queued dedupes in the repo
  but still counts here; there is no newly-inserted counter.
- **Pending `(snapshot,field)` pairs are excluded from re-collection (verified).**
  Dedup key is `UNIQUE(snapshot_id, field)` (`0020:32`; `gap_id` is
  `sha256(snapshot:extraction:field:window)[:16]`, `types.py:60-63` — **not** the key).
  Collection unions `pending_pairs()` + `failed_pairs(max_attempts_per_field)` +
  `cooled_pairs()` into the exclusion set before collecting (`fmd/gapfill/build.py:146-153`;
  `repositories.py:5732-5768`); excluded pairs do not consume the limit
  (`fmd/gapfill/collect.py:123-127`). Second line at write time: `create()` re-queues
  only `status ∈ consumed|failed ∧ attempts < max`, else `ON CONFLICT DO NOTHING`
  returning the existing row `queued_now=False` (`repositories.py:5594-5627`).
- **Held-document answer path (0 queries by design) vs search path (verified, narrowed).**
  Deterministic pre-check runs **before** the planner loop and returns immediately —
  zero planner/search/fetch calls: conditions are `max_reextract_requests_per_gap > 0`,
  no terminal abstain reason, non-empty held text, family schema can carry the field,
  and distinctive (stopword-filtered) field keywords appear in the held text; emits one
  synthetic `reextract` step `decision.source="held_document_precheck"`,
  `reason="answer_in_held_document"` (`fmd/gapfill/agent.py:110-112,385-425`;
  `fmd/gapfill/targeting.py:71-90`). Planner variant: a candidate naming the **origin**
  URL → `reextract_requested/answer_in_held_document` (`agent.py:315-332`).
  ⚠️ Narrowing vs doc 22's "a candidate URL we already hold writes a request": a held
  URL that is **not** the origin is queued on the frontier
  (`held_document_not_origin`, `agent.py:335-342`), and a `reextract` after fetching a
  new page is retargeted to frontier-append of that page (`agent.py:355-367`).
  Search path: planner actions `search` (SearXNG, `max_queries_per_gap: 4`), `fetch`
  via ladder (`max_fetches_per_gap: 5`), `candidate`, `reextract`, `stop`
  (`fmd/gapfill/planner.py:19-27`; `config/gapfill.yaml:25-26`); same-registrable-domain
  only, off-domain becomes a hard-negative observation, not a stop
  (`agent.py:513-567`; `gapfill.yaml:85`).
- **Stall cooldowns bounded (verified).** `stalled_max_attempts: 3, stalled_backoff_s:
  3600, stalled_max_backoff_s: 86400` (`config/gapfill.yaml:52-54`; mirrored
  `fmd/gapfill/config.py:53-56`). Only a stall with **no durable output** is parked
  (`stopped/planner_stalled`; `stage.py:278-290`) — counter `stalled_cooled`. Ledger:
  first stall `next_retry_at = now()+3600s`; then `+LEAST(3600·2^attempts, 86400)`,
  `max_attempts` overwritten from current config (`repositories.py:5889-5904`); exclusion
  predicate `next_retry_at > now() ∨ attempts >= max_attempts` (`:5908-5917`). The same
  ledger parks a no-output focused re-extraction (`reextract_no_output`, counter
  `gapfill_retry_cooled` in the **extract** summary; `extract.py:626-658`) — attempts
  from both sources share one counter per pair.
- **Exhausted = terminal with reason (verified).** Status vocabulary
  `pending|consumed|failed|superseded` (`0020:25-26`; `repositories.py:5452`) — ⚠️
  `superseded` has **no writer** for this table (dead vocabulary). Terminal routes all
  write `failure_reason`: at-bound re-queue ⇒ `failed/field_exhausted`
  (`repositories.py:5628-5645`); consume with no value at `attempts >=
  max_attempts_per_field: 2` ⇒ `failed/field_exhausted`, else `consumed`
  (`:5797-5823`; bound `config/gapfill.yaml:42-46`); extract-drain settlement carries
  park/exception/`acquisition_failed:missing_parse_cache`/`no_extraction`/
  `missing_snapshot` reasons (`extract.py:444-550`). Terminal pairs are excluded from
  collection forever (`failed_pairs`, `repositories.py:5747-5768`; sole exception =
  repair migration `0031`). Cooldown exhaustion (`attempts >= 3`) is separately
  terminal and the row is never deleted (`repositories.py:5914`).
- **Missing-parse routed to acquire, not gapfilled via a model (verified in the drain;
  the gapfill stage itself is parse-agnostic).** The focused drain is cache-only
  (`allow_convert=False` regardless of run setting; `extract.py:400-422`). On
  `missing_parse_cache` the request **stays pending**, a deferral is recorded on the
  document's acquire retry row with `due_at` (`extract.py:518-546,591-624`); at the
  acquire bound the document parks and requests settle
  `failed/acquisition_failed:missing_parse_cache` (`extract.py:525-537`). Gapfill's own
  fetched-PDF reading uses only the T0 `pdftext` layer — no OCR/Docling
  (`fmd/gapfill/text.py:84-142`).
- **Cumulative per-run summary (verified, run-dir scoped).** `<run_dir>/gapfill/
  summary.json` merges back the existing file: counters/stops/failures-by-reason summed,
  outcomes/failures appended, `failed` OR-ed, `cycles/cycle_counts` tracked; `policy`,
  `budgets`, `search_endpoint`, `request_queue` census are latest-cycle state
  (`stage.py:292-400`; atomic tmp+replace `fmd/gapfill/artifacts.py:24-64`). A dry run
  never overwrites a non-dry summary; a corrupt existing summary raises
  `GapArtifactError`, never silently replaced (`stage.py:313-319`;
  `artifacts.py:36-51`). Merge scope is one pipeline invocation — separate
  `fmd gapfill` runs with different run-dirs do not merge (`stage.py:300-301`).

## 3. Measurable quality gates (4 signals, gapfill-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | Durable work is real; every terminal carries a reason; no claim value is invented | `GapfillSummary` counts (`stage.py:124-149`): `gaps_seen,gaps_processed,reextract_requests,reextract_not_queued,reextract_failed,reextract_failures_by_reason{<reason>},empty_searches,frontier_appended,stalled_cooled,stopped,skipped_unavailable,steps,queries,fetches,observations`; `gaps_processed` increments **only** on durable work (frontier refs/urls or queued reextract; `types.py:387-397`); `request_queue` census `<status>[:<failure_reason>]` over the **whole table** (`repositories.py:5707-5730`); extract-side settlement counters under the **extract** stage: `gapfill_requests_pending/merged/consumed,gapfill_request_failed,gapfill_request_field_exhausted,gapfill_request_reused,gapfill_requests_deferred,gapfill_retry_cooled` (`extract.py:426-704`) | `fmd/gapfill/summary.json` (richest); flat counts → `summary.json`/`pipeline_runs.counts_json`/`events.ndjson` (nested maps do **not** survive — `SqlLedger` drops `metadata["gapfill"]`; `ledger.py:344-359`) |
| **Coverage** | Offered UNKNOWN fields accounted; stops carry reasons | ⚠️ `gaps_seen` = gaps **after** exclusions and limit, not total UNKNOWN fields in DB (`stage.py:185-186`); excluded pending/failed/cooled volumes are **nowhere counted** on main (no counter; no cooldown census) — derivable only from the global `request_queue` census. Stop vocabulary `stops{planner_stalled, step_budget_exhausted, observation_budget_exhausted, time_budget_exhausted, query_budget_exhausted, fetch_budget_exhausted, empty_query, invalid_url, candidate_without_url, frontier_budget_exhausted, reextract_budget_exhausted, terminal_reason_no_reextract, planner_stopped\|<reason>, unavailable:<exc>}` (`agent.py:124-371`); dry-run outcomes `{gap_id,field,status:"planned"}` with zeroed work counts (`stage.py:187-193`) | `gapfill/summary.json` + incidents `<run_dir>/gapfill/incidents/<gap_id>.json`; gate `config/pipeline.yaml:386-394` (`min_count: 0` — no UNKNOWNs is a normal empty run) |
| **Scalability** | Bounded per-gap budgets; sequential by construction; server only when gaps exist | Bounds (`config/gapfill.yaml:15-41`): `max_steps_per_gap:40, max_seconds_per_gap:300, max_queries_per_gap:4, max_fetches_per_gap:5, max_observations_per_gap:8, max_consecutive_duplicates_per_gap:3, max_text_chars:12000, max_frontier_appends_per_gap:3, max_reextract_requests_per_gap:1`; per-gap `seconds/seconds_used` in outcomes (`stage.py:347-362`); sequential loop concurrency=1 (`stage.py:208-275`); model server started only when ≥1 gap (`stage.py:194-206`) — **no VRAM counter in any gapfill artifact** (generic `resource.sample` events only) | `gapfill/summary.json`; `events.ndjson` `stage.end{duration_s,counts,items_out=gaps_processed,throughput_per_s}` (`pipeline.py:922-944`) |
| **Logging** | Per-gap incidents + cumulative summary queryable offline | Incidents `GapResult.as_dict{gap,steps[],frontier_urls/refs,reextract,request_id/status/attempts/failure_reason,seconds_used}` (`types.py:399-414`); summary keys `runner:"gapfill",search_endpoint,policy,budgets,request_queue,cycles,cycle_counts` (`stage.py:303-312`); ⚠️ **logs-manager has no gapfill section** and its standalone category/count-key maps omit `gapfill`, so a standalone-captured run synthesises empty categories + `items_out=None` (UNKNOWN) (`logs_manager.py:437-496,1660-1735`); effective-work `gapfill → (gaps_processed,)` (`ledger.py:102-112`) | `<run_dir>/gapfill/{summary.json,incidents/<gap_id>.json}`; `raw/` logs; **not** quality-stats |

## 4. Producer stamp

**Required (proposed v1):** `stage:"gapfill"`, `contract_version:1`, `code_sha`,
`produced_at`, `run_id`, planner `model` + `prompt_version`/`prompt_sha256`,
`config/gapfill.yaml` hash + `policy_digest`, `search_endpoint{base_url,source}`,
per-request `gateway` budget snapshot.

**Home:** extend the `config/pipeline.yaml:contracts` block proposed in `crawl.md` §4
with `gapfill: 1`; carrier `summary.metadata["producer_stamp"]` + stamp columns on
`gapfill_requests` (next migration).

**Present today:** `summary.json` only — full `policy` + `budgets` value dumps and
`search_endpoint{base_url,source}` (`stage.py:306-309`; `fmd/gapfill/search.py:28-36`),
with **no hash, no config `version:"1"`, no model id, no prompt sha**. The model
profile exists in the registry (`config/models.yaml:218-236`, purpose `gapfill`) but is
never recorded per run.
**Gaps (verified by absence):** `gapfill_requests` rows carry **no** model, prompt
version/sha, config hash/version, search endpoint, or run_id (`0020:13-33`); incidents
carry none either, although `GapfillPrompt{ref,sha256}` exists (`prompts.py:25-31`) and
is never written anywhere; the planner call's `input_ref="gapfill:<gap_id>:…"`
(`planner.py:120-128`) is not persisted by gapfill. The only indirect link is
`extraction_id` → the **origin** extraction's stamp, which does not stamp the planner
decision that wrote `question`/`hint`.

## 5. Known deviations

All live counts below are **UNVERIFIED** (no DB queried for this doc); mechanisms
verified in code on this base.

- **Cooldown-expiry requeue — REFUTED as a deterministic/visible mechanism on main.**
  A pair whose `next_retry_at` has passed and `attempts < max` simply stops being
  excluded (`repositories.py:5908-5917`) — implicit eligibility only. Collection is
  strictly newest-extraction-first bounded by `limit` with **no due priority**
  (`collect.py:97-128`), and `Gap` has no `cooldown_due` field (`types.py:37-57`); a due
  pair deep in the scan or beyond the 2000-extraction window may never be re-collected.
  **In flight:** track `v1/gapfill-cooldown-requeue` (worktree on parent `70caf39`,
  uncommitted at dispatch, 9 files `+332/-3`) adds `due_pairs()`/`census()`,
  `Gap.cooldown_due`, due-first exactly-once collection, counter
  `cooldown_due_requeued`, and a `cooldown_queue` summary census. This contract does
  **not** promise any of it until it lands.
- **`frontier_appended` ≠ newly queued (§2)** and **`gaps_seen` ≠ UNKNOWN fields
  offered (§3)** — both counters overstate/understate by construction.
- **No producer stamp (§4), no logs-manager section (§3), dead `superseded` status
  (§2)** — a promise the code cannot currently keep for any of the three.
- Held-document narrowing (§2): doc 22's "candidate URL we already hold" sentence is
  stricter in code (origin-only re-extract; everything else → frontier).

## 6. Frozen-corpus boundary (gapfill shadow harness)

**No freeze mechanism exists.** Inputs are live DB tables read at run time (latest-
extraction scan, per-gap `extraction_context` re-read, live held-URL and exclusion
sets); nothing snapshots the corpus into the run-dir, and a rerun against a changed DB
is a different run. Freeze **inputs** as a DB copy: `extractions` (latest-per-snapshot
rows incl. `structure_json.outcomes[]`), `documents`, `entities`, `gapfill_requests`,
`gapfill_gap_cooldowns`, `crawl_frontier` (dedupe target), `schema_migrations`
(minimum `0020+0022+0027`). Freeze **seams**: planner/searcher/fetcher are
constructor-injected protocols (`agent.py:38-73`), wired in production to
`LLMPlanner(router, purpose="gapfill")`, `SearxngSearcher(SearxngClient(endpoint))`,
`LadderFetcher(FetchLadder(stage="gapfill"))` (`build.py:240-254`) — inject recorded
fixtures at exactly those seams (as `tests/test_gapfill_stage.py:149-167` does with
fakes). ⚠️ SearXNG endpoint resolution does **live DNS at build time**
(`search.py:39-69`); unresolved + `on_unavailable=fail` refuses to build the stage
(`build.py:227-240`) — a shadow harness must stub the endpoint too. Freeze **versions**:
`config/gapfill.yaml` whole file, `config/models.yaml:218-236` gapfill profile,
`fmd/gapfill/prompts.py` + prompt files. Freeze **expected outputs**:
`gapfill_requests`/`crawl_frontier` deltas, run-dir `summary.json` + incidents.
Incidents record bounded slices (`max_text_chars: 12000`; `types.py:417-445`) — full
fetched bodies/search responses are not persisted, so incidents support review, **not**
faithful offline replay.
