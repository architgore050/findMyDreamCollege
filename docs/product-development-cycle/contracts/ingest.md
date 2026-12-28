# Contract — stage 02 `ingest`

**Status:** contract v1 (proposed; `contract_version` is not yet in code/config — see §4).
**Base:** `ad75721cbaa26f3e6d14f7a9d9a1149f8858bda3` (citations verified on `77b3dde`; only `parse_cache.py` lines moved since — see `plan.md` §1). **Chain position:**
`crawl → ingest → plan` (`config/pipeline.yaml:303`); ingest maintains the entity universe
the planner links against and the `institution_domains` queue the next crawl consumes
(`config/pipeline.yaml:184-187`).
**Stage argv:** `fmd ingest --limit {limit}`, `count_key: inventory_documents`,
`categories: [db]` (`config/pipeline.yaml:183-193`). **Reads stored snapshots only: no
network, no model.** Stage numbers in the `contracts/` set are e2e chain positions; the
first five contracts retain their original sequential titles.

Recording surfaces: §3 of `crawl.md` applies with two ingest caveats — the SQL ledger
persists only `{counts, errors}` (metadata/outcomes dropped in DB), and there is **no**
standalone `summary.json`/`capture_standalone_run` for ingest (its CLI has no
`--summary-json`/`--run-dir`; `summary.json` + `logs/quality-stats.json` are produced
only by the pipeline logs-manager from recorded runs). ⚠️ The logs-manager standalone
maps mislabel ingest (§5).

## 1. INPUT promise (what crawl + the registry guarantee ingest)

| Guarantee | Enforced by |
|---|---|
| Source registry rows carry `id,name,base_url?,kind,format,cadence_days,trust,adapter?,enabled,seeds,params`; ingest consumes per-source `params` blocks: `inventory{list_key,country,fields{...}}`, `college_list{country,type_patterns,per_domain{host:{state}}}`, `naac_directory{...}`, `inventory.not_applicable` | `fmd/config/models.py:157-170`; `config/sources.yaml` blocks: UGC `:98-136`, state-health `:329-417`, NAAC `:420-471`, NABH `:526-573`, NCAHP `:233-263` |
| Selection (primary + rescue union, scan-capped): `documents.role='inventory'` oldest-first, **plus** stale-roled documents on the registrable domain of each `kind: inventory` source with a valid field map and NAAC-matching documents, regardless of stored role; window `INVENTORY_SCAN_LIMIT = 5000`, offset always 0 | `fmd/orchestrate/ingest.py:234-286,313-315`; `fmd/db/repositories.py:2265-2272` |
| ⚠️ **Clinical sources are excluded from the stale-role union** — only `kind == "inventory"` or NAAC (`ingest.py:250-260`). NABH depends entirely on crawl having stamped `role='inventory'` (default structured→inventory; `fmd/plan/roles.py:55-59,303-306`) | `ingest.py:250-260` |
| Latest snapshot only (`ORDER BY fetched_at DESC, id DESC LIMIT 1`), bytes via the content-addressed store; unreadable object ⇒ warning + `skipped_no_snapshot` (retryable), never a guessed empty doc. No snapshot + dedupe-compared canonical with snapshot ⇒ dedupe-alias settlement | `repositories.py:3316-3323`; `ingest.py:203-220,420-423,518-579` |
| Routing is by source params + URL patterns only — `documents.kind` is **never read**: NAAC (URL match) → field map → college list → declared `inventory_not_applicable` → `skipped` with the payload-error text as reason | `ingest.py:343-502` |

**Volume profile:** `--limit` (standalone default 50) bounds documents *ingested* per run;
skipped/already-ingested/dedupe/not-applicable documents do not consume budget
(`ingest.py:81,298-328`). Domain selection is separately capped
(`max_domains_per_run: 200`, `config/sources.yaml:1279`).

## 2. OUTPUT promise (what plan/crawl may assume)

Ingest writes **entities, aliases, domain-queue rows, ingest markers, and (on two paths
only) span-resolvable claims**. It does **not** write `programmes` rows — those belong
to stage 08 `programmes` (`pipeline.yaml:253-260`); ingest only *reads* in-scope
programme ids for targeting bonuses (`ingest.py:1525-1547`). Nor frontier rows,
`er_audit`, parses or sections.

- **Idempotent ingest markers (verified; `already_done` is NOT an ingest counter).**
  `document_ingests(document_id, extractor, extractor_version, snapshot_sha256,
  ingested_at)` PK `(document_id, extractor)` (`db/migrations/0024_document_ingests.sql:
  26-33`; repo `repositories.py:2700-2735`). Skip check — same snapshot sha + same
  extractor version, payload never re-read (`ingest.py:364-370,413-419,594-623`); marker
  written only after a complete ingest (`:625-645`), rejected/unreadable payloads leave
  none (`:437-516`). Three extractor identities: `fmd.ingest.inventory v1.2.0`,
  `fmd.ingest.dedupe_alias v1.0.0`, `fmd.ingest.naac_directory v1.0.0`
  (`ingest.py:93-116`). Dedupe-alias settlement is marker-terminal with no budget spent
  (`:536-579`). ⚠️ `already_done` exists only as a crawl-frontier counter
  (`fmd/orchestrate/crawl.py:664,804-823`) — any ingest contract naming it is wrong;
  ingest's equivalent is `skipped_already_ingested`. Caveat: entity idempotency is
  application-level read-then-write (no DB unique on `(kind, normalised_name)`;
  `0001:60-74` non-unique indexes) — uniqueness is enforced only for aliases, the
  domain PK, and markers.
- **Entity kind derived from source declaration, not hardcoded (verified, new rows).**
  Single mapping `ENTITY_KIND_BY_SOURCE_KIND = {"clinical": "hospital"}`,
  `DEFAULT_ENTITY_KIND = "institution"`; `entity_kind_for_source()` reads only
  `source.kind`, explicitly never the row name (`fmd/ingest/inventory.py:231-251`).
  Sole call site scopes the finder by kind (`ingest.py:978-992,1009-1022`); NABH is
  `kind: clinical` (`config/sources.yaml:530`). This landed in `40dfed1` after the
  hardcoding put hospitals in the institution namespace (commit message: 5,729 rows —
  commit-message evidence, not a code counter). ⚠️ **Existing polluted rows are not
  repaired on this base** — nothing reclassifies (`grep reclassify` = none in `fmd/`);
  they remain in the planner's `kind="institution"` universe, and fresh NABH ingests
  create *separate* `hospital` rows, leaving cross-kind duplicates.
- **Hospital/clinical entities excluded from institution alias resolution — PARTIAL
  (read-side + config, not write-side).** Verified: upsert matching is kind-scoped so a
  hospital can never match/update an institution row (`ingest.py:982-992`;
  `repositories.py:1206-1225`); the planner candidate universe is `kind="institution"`
  only and its alias index skips non-institution ids ("an alias of a hospital … is
  never a name an institution mention may resolve through"; `fmd/plan/planner.py:954-1000`;
  test `test_plan_db.py:520-557`). **Not** excluded: hospital acronym aliases are still
  *written* to `entity_aliases` (no kind guard in `_put_aliases`, `ingest.py:1365-1382`),
  and `_put_domain` has no kind guard (`:1384-1412`) — a clinical entity with a printed
  website would get an `institution_domains` row; NABH is safe only because its field
  map declares no website (`config/sources.yaml:569-573`). `_select_targets`,
  `entity_for_host` and `find_by_aishe_code` likewise have no kind filter
  (`ingest.py:1444-1510`; `repositories.py:1227-1252,3007-3029`).
- **Type/state only from explicit text or source metadata — PARTIAL (config-true,
  code-partial).** Structured path: fields come only from declared payload columns,
  else `None` (`inventory.py:366-380`). College-list type: only an explicit type word
  in the printed name matched against ordered registry `type_patterns`
  (`fmd/ingest/colleges.py:116-126,229`; `config/sources.yaml:367-374`); no match ⇒
  `None`, never a default. State: only `params.per_domain.<host>.state` metadata,
  "never read out of a college name" (`colleges.py:129-152`; `ingest.py:683`;
  `sources.yaml:391-417`). Refresh preserves absent-not-unknown:
  `update_details` uses `COALESCE(%s, col)` so a supplied `None` never clears stored
  state/type/website (`repositories.py:1254-1296`). ⚠️ Deviation the code permits:
  a blanket `config["institution_type"]` fallback exists (`ingest.py:697-701`) — inert
  today because the registry block declares none (`config/sources.yaml:356-374`), but
  declaring one reintroduces a guessed type. Asymmetry: `aishe_code` is first-value-wins
  (`COALESCE(col, %s)`) while state/type/website supplied values win.
- **Website only when printed (verified, one storage nuance).** Structured: only from
  the declared payload column; domain extraction keeps only http(s) hosts containing a
  dot (`inventory.py:375,387-415`). College lists: only from an off-host anchor whose
  label matches the college pattern; "no domain is ever invented from a name"
  (`colleges.py:17-18,185-232`). A queue row is written only when domain + seed URL
  both succeed (`ingest.py:1392-1395`). ⚠️ `entities.website_url` stores the **raw
  printed string unvalidated** (`ingest.py:1001,1018`) — a `mailto:` is stored on the
  entity (no queue row). "Only when printed" holds; "valid http website" does not, for
  the entity column.
- **UNKNOWN for genuinely absent fields = NULL/absent, never a value or a claim
  (verified as absence; refuted as a literal).** Entity columns are nullable and
  default `None` ("Both stay NULL when the source is silent — never guessed";
  `repositories.py:93-109,102-104`). NABH's field map declares only `name`
  (`config/sources.yaml:564-573`), so website/state/type stay `None` and **no
  accreditation claim is created at all** — `_put_recognition_claim` returns `False`
  on empty status and entities have no accreditation column (`ingest.py:1070-1072`).
  A contract must say "absent (NULL / no claim)", never "UNKNOWN claim".
- **Shell entities for payloads that genuinely lack fields (verified).** An entity is
  created from `record.name` alone; every other field may be `None`
  (`ingest.py:1008-1023`); only nameless rows are dropped (`missing_name`,
  `inventory.py:357-361`) and status-filtered rows dropped by `keep_statuses`
  (`:362-365`). E.g. NABH (name+country only), link-less college `<option>` names,
  UGC rows missing columns. Exception: a source with no field map and no
  college/NAAC/not-applicable declaration is `skipped`, not shelled (`ingest.py:393-406`).
- **Claims (two paths only, span-resolvable):** structured inventory writes one
  `extractions` row + a recognition claim (`accreditation.institution_recognition_status`,
  `method="extracted"`, confidence 1.0, `verification_status='supported'`,
  `verified_by='ugc_inventory_json'`) only when status is non-empty and the span
  resolves, then reconciles **all** claims of that predicate (supersede/dedupe/needs_review)
  (`ingest.py:1070-1248`); NAAC writes one extraction + claims joined by AISHE code then
  exact normalised **institution** name, unaligned rows recorded in structure with no
  claim (`ingest.py:799-976`). Entity facts (state/type/website/aishe) have **no**
  span/provenance columns — bare columns only.
- **Domain queue output (the crawl receipt).** One `institution_domains` row per printed
  website host (upsert: priority `GREATEST`, state **not** reset; `ingest.py:1384-1412`;
  `repositories.py:2815-2846`), then every run ranks candidates and marks selected rows
  `queued/selected_for_crawl` capped at 200 (`ingest.py:331-341,1444-1510`). The seed-URL
  return value is discarded by the orchestrator (`fmd/orchestrate/orchestrator.py:1112`) —
  receipt by `institution_site` crawl is via the DB queue, not the return value
  (`fmd/adapters/institution_site.py:1144-1236`).

## 3. Measurable quality gates (4 signals, ingest-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | No invented field; created-vs-matched honest; recognition spans resolve | `records, records_dropped{missing_name,status_filtered,entity_none}, entities_created, entities_matched` (match = `(kind, normalised_name)`, state-blind — same normalised name in two states collapses to lowest-id row; `repositories.py:1221-1224`), `aliases`, `recognition_claims{,_existing,_skipped,_reconciled,_superseded,_needs_review,_deduped}`, `recognition_unaligned`, NAAC `naac_rows{,_dropped,_aligned,_unaligned},naac_claims{,_existing,_duplicate,_skipped,_superseded},naac_extraction_existing` (`ingest.py:437-976,1070-1248`); per-source `fields{institution_type,state,website}` exists **only for college-list outcomes** (`ingest.py:692,746,1713-1714`) | summary counts; per-document outcome dicts (`ingest.py:481-499,732-752`); **not** in DB metadata (SQL ledger drops it) |
| **Coverage** | Scanned → considered → one outcome each; registry gate partition | Counters: `inventory_documents_scanned` (≤5000 window), `inventory_considered` (visited, bumped even at 0), then partition `inventory_documents, skipped_already_ingested, skipped_dedupe_alias, inventory_not_applicable, skipped, skipped_no_snapshot, rejected`; outputs `records, entities_created/matched, domains_discovered, domains_deduped, domains_queued{,.band.{programme,name,typed,generic}}` (`ingest.py:309-341,505-623,1509`); ⚠️ early-return guard paths emit **no** `inventory_considered`/`inventory_documents` (`:308-311`; `orchestrator.py:1095-1098`) ⇒ offered = UNKNOWN | `summary.json` (pipeline path); `pipeline_runs.counts_json`; gate `config/pipeline.yaml:341-346` (`offered_key: inventory_considered`, `done_keys` = the partition above) |
| **Scalability** | Bounded scan/budget/domains; starvation visible | No GPU/model/network; scan 5000 oldest-first with offset always 0 — documents past the window starve (`ingest.py:105,314`; `repositories.py:2265-2272`); budget `--limit` default 50 standalone (`ingest.py:81`; `cli.py:106`); domain cap 200; timeout 1800s / 10s-per-item (`pipeline.yaml:190-191`); wall = `duration_ms` only — **no VRAM/timing counters of its own**; `effective = records` only (`ledger.py:111,227-240`) | summary `duration_ms`; `events.ndjson stage.end{duration_s,throughput_per_s}` (`pipeline.py:921-939`) |
| **Logging** | Per-document outcomes + reasons queryable; metadata honest about drops | Stdout single-line `summary.as_json()` (`cli.py:1225`; `ledger.py:258-306`, outcomes bounded ≤1000 with `metadata.detail_bounded` when truncated); per-source `metadata.ingest.sources{documents,parsed,unaligned,skipped,skip_reasons{},entities_created,entities_matched,domains,claims,fields{}}` (`ingest.py:340,1674-1723`) — ⚠️ NAAC success appends **no outcome**, so NAAC per-source metrics are absent except `rejected` (which omits `source_id`); `metadata.domains` seed URLs, `metadata.institution_domains` counts-by-state (`:338-339`); ⚠️ `summary.failed` is never set by the stage — an all-rejected run reports `ok:true`, only gate counts catch it (`ingest.py` has no `summary.fail`; `orchestrator.py:1113`) | child stdout / `raw/` logs; `events.ndjson`; JsonFileLedger `runs/<run_id>.json` when no DB (`ledger.py:395-400`); **no ingest keys in quality-stats** |

## 4. Producer stamp

**Required (proposed v1):** `stage:"ingest"`, `contract_version:1`, `code_sha`
(+`git_dirty`), `produced_at`, `run_id`, `extractor_version` per identity,
`config/sources.yaml` hash (the `params` blocks are behaviour).

**Home:** extend the `config/pipeline.yaml:contracts` block proposed in `crawl.md` §4
with `ingest: 1`; carrier `RunSummary.metadata["producer_stamp"]` + a `run_id`/
`producer` column on `document_ingests` (next migration).

**Present today:** `document_ingests{extractor,extractor_version,snapshot_sha256,
ingested_at}` (0024); `entity_aliases.source_id` and `institution_domains.discovered_by`
= registry source id (`ingest.py:1376,1407`); extraction `tool/tool_version` +
structure `source_id` (recognition `:1110`, NAAC `:914-915`).
**Gaps (verified by absence):** **no output row carries the producing `run_id`** —
`entities`, `entity_aliases`, `institution_domains`, `document_ingests` have no
source/run column beyond the registry id, so a marker joins its `pipeline_runs` row
only by `ingested_at` proximity. No `code_sha`/`contract_version` anywhere in ingest.

## 5. Known deviations

All live counts below are **UNVERIFIED** (no DB queried for this doc); mechanisms
verified in code on this base. Figures quoted from commit messages are marked as such.

- **Legacy polluted `kind='institution'` hospital rows — NOT repaired on main (§2).**
  Mechanism verified: prior hardcoding (fixed for *new* rows in `40dfed1`, whose message
  cites 5,729 hospitals — commit-message evidence only) left rows that remain in the
  planner's institution universe with their aliases, and fresh NABH ingests now create
  duplicate `hospital` rows beside them. **In flight:** track
  `v1/ingest-kind-backfill` (worktree on parent `70caf39`, uncommitted at dispatch,
  6 files `+389/−2`) adds `_backfill_entity_kinds()` provenance re-derivation with
  counters `entities_reclassified_hospital, entities_kind_skipped_conflicted,
  entities_kind_skipped_duplicate`. This contract does **not** promise backfill or
  those counters until it lands (and its base is one commit behind this base).
- **Hospital exclusion is read-side/config-dependent (§2)** — aliases and domain rows
  for clinical entities are written whenever config declares the fields.
- **Blanket college-type fallback exists in code (§2)** — inert under current registry
  data; declaring `institution_type` in `config/sources.yaml` would silently enable it.
- **Logs-manager mislabels ingest:** standalone category `("network",)` (should be `db`
  per `pipeline.yaml:192`) and count key `"inserted"` (never bumped by ingest) ⇒
  standalone `events_from_summary` yields `items_out=None` (UNKNOWN)
  (`logs_manager.py:1721,1734,1741-1754`). Also `naac_bonus` targeting is dead in
  production (never passed by the sole constructor; `orchestrator.py:1099-1111` vs
  `ingest.py:145,1459`) — registry `naac_bonus: 25` (`sources.yaml:1282`) never fires.
- **"Missing counter = UNKNOWN" does not fully hold in chain runs:** the pipeline runner
  injects `inventory_documents=0` when a successful child omitted it (`pipeline.py:923-928`),
  contradicting the `pipeline.yaml:173-174` comment; and the gate's `limit: 10000` exceeds
  both the 5000 scan cap and the standalone default budget of 50.
- Empty college parses still settle a marker (§2/§3 counters show `no_college_rows`
  outcomes with `done=True`; `ingest.py:433-435,748-752`), and the marker is also written
  when `recognition_claims_skipped` — inconsistent with the NAAC path's `done=False`
  (`ingest.py:500-502,839-841,1073-1075`).

## 6. Frozen-corpus boundary (ingest shadow harness)

Freeze **inputs**: tables `documents` (role/source_id/url/domain/
`dedupe_compared_document_id` in the scan window), `snapshots` (latest per document),
`entities`, `entity_aliases`, `institution_domains`, `document_ingests`, `extractions`
(NAAC prior-parse + recognition identity), `claims` for predicate
`accreditation.institution_recognition_status` (reconciliation reads **all sources'**
claims; `ingest.py:1173-1185`) plus `seats.*` predicates for targeting (`:1541-1547`),
`programmes` (in-scope institution ids only; `:1525-1532`), `sources` (FK target for
alias `source_id`); snapshot object-store files by `snapshots.sha256` (`ingest.py:210`);
`config/sources.yaml` (params blocks §1) + `config/pipeline.yaml` (chain/gates only).
Freeze **versions**: extractor identities `fmd.ingest.{inventory v1.2.0,
dedupe_alias v1.0.0, naac_directory v1.0.0}` (`ingest.py:94-116`) — changing them
invalidates markers and is the invalidation boundary to assert.
Explicitly **not read**: network/fetch adapters (incl. `institution_site.fetch` — the
downstream consumer), model/GPU/LLM anything, `crawl_frontier`, `document_parses`/
`document_sections`, `er_audit` (ingest writes none; matching is exact normalised-name
only), embeddings. No DB ⇒ in-memory fakes mirroring repo semantics are the offline
corpus (`tests/test_orchestrate_support.py:222-304`; fixtures
`tests/fixtures/ingest/{ugc_university_details.json, nabh_hospitals.json, …}`).
Freeze **expected outputs**: `entities/entity_aliases/institution_domains/
document_ingests` deltas, recognition/NAAC `extractions`+`claims`, summary counts (§3).
Gate tests: `config/pipeline.yaml:331-334`.
