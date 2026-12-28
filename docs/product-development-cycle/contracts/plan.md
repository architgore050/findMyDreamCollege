# Contract — stage 03 `plan`

**Status:** contract v1 (proposed; `contract_version` is not yet in code/config — see §4).
**Base:** `ad75721cbaa26f3e6d14f7a9d9a1149f8858bda3` (citations verified on `77b3dde`; only `parse_cache.py` lines moved since). **Chain position:**
`ingest → plan → acquire` (`config/pipeline.yaml:303`); plan also re-runs inside extract
as `PlanStage` Phase B (see §2). This contract extracts the former `plan` sub-step from
`extract.md` §1 — `extract.md` now carries a cross-reference here and keeps only its
extract-specific promises.
**Stage argv:** `fmd plan --retry-abstained 200 --limit {limit}`, `count_key: planned`,
`categories: [db]` (`config/pipeline.yaml:194-202`). **T0 text only: no OCR, no model** in
the standalone pass. Stage numbers in the `contracts/` set are e2e chain positions; the
first five contracts retain their original sequential titles.

Recording surfaces: §3 of `crawl.md` applies with plan-specific quirks verified in §3 —
standalone plan has **no** `summary.json`/quality-stats capture, and its `pipeline_runs`
row is recorded under `stage='crawl'` with `metadata.stage_detail='planning_pass'`
(there is no `plan` value in the stage CHECK set; `0013:23-27`).

## 1. INPUT promise (what ingest/crawl guarantee plan)

| Guarantee | Enforced by |
|---|---|
| Plan columns on `documents`: `source_id,extraction_family,entity_id FK,plan_state,plan_confidence,plan_reason`; persisted `plan_state ∈ NULL\|planned\|linked\|needs_review\|abstained\|not_applicable`; `role ∈ inventory\|navigation\|evidence NOT NULL DEFAULT 'evidence'` | `db/migrations/0003:27-47`, `0004:27-48` |
| **Two vocabularies — do not conflate.** Planner literal: `planned\|linked\|needs_review\|abstained\|not_applicable\|defer_for_text`. Persisted DB set excludes `defer_for_text`, which persists as `planned` + `plan_reason='defer_for_text'`, never linked from URL alone in the standalone pass; `planned` is never emitted by `planner.plan()` itself | `fmd/plan/planner.py:63-75,236-249`; `fmd/orchestrate/plan.py:34-37,1059-1066,1382-1399` |
| Candidate universe from ingest: all `kind='institution'` entities + alias index (rebuilt per document), explicit stored `entity_id_hint` wins, unique host→entity via `institution_domains` (tie ⇒ `None`), programme-evidence provider from programmes+claims | `fmd/plan/planner.py:513-530,941-1017`; `fmd/orchestrate/plan.py:247-294`; `fmd/domains.py:77-99` |
| Snapshot bytes via the content-addressed store; standalone pass reads the **latest snapshot only**, no fallback to earlier snapshots on read failure (`acquisition_failed`); extract-time `PlanStage` scans documents without extraction (all snapshots, deduped by document, `defer_for_text` evidence only) | `fmd/db/repositories.py:3316-3323,3364-3403`; `fmd/orchestrate/plan.py:427-457,1321-1335` |
| Standalone plan is **T0-only by construction** (born-digital layer; PDF→`t0_extract`) and **never reads `document_parses`**; evidence without text → `awaiting_text` (`planned/defer_for_text`), never terminal-abstained, never linked (standalone path restricted to documents with both stored hints) | `fmd/orchestrate/plan.py:297-315,1139-1143,1339-1358` |
| Extract-time `PlanStage` buys text via the real acquire dispatcher + parse caches, gated twice **before** conversion (plausible-family probe ∧ resolvable-entity precheck); conversion tiers T0/T1/T2(/T2b wiring) — T3 appears as the acquired document's review flag, not a conversion tier | `fmd/orchestrate/plan.py:326-334,395-424,561-567,721-832`; `fmd/acquire/parse_cache.py:90`; `fmd/orchestrate/orchestrator.py:1124-1153` |
| Phase A (URL/anchor) / Phase B (text sample: family sample 4000 chars, min_score 0.50, margin 0.10, ≥2 independent signals; ⚠️ with relevance enabled the relevance + entity-mention windows read the **whole supplied text**, "8 headings" bounds mentions, not a hard window). Precedence fixed in code: registry-declared > Phase B text > Phase A URL > single filename hint; Phase B never downgrades a declared family | `config/plan.yaml:15-64,87-89`; `fmd/plan/planner.py:138-147,405-416,812-939`; `fmd/orchestrate/plan.py:19-22,320-334` |
| `role`: only `evidence` is planned for extraction (legacy `NULL` counts as evidence at code level only — the column is `NOT NULL DEFAULT 'evidence'` since `0004`, and the SQL extract queue requires literal `role='evidence'`); non-evidence → `not_applicable`, never `family_undetected` | `0004:34`; `fmd/plan/roles.py:12-14,45-51,347-349`; `fmd/plan/planner.py:389-398` |
| Retry ledger + human-review exclusion are inputs: `retry_state` (attempts/backoff/terminal/last_reason), `review_audit` human decisions are never touched by `--retry-abstained` | `0015:40-51`, `0025:23-24`; `fmd/db/repositories.py:2313-2326,2395-2409,2737-2749` |

**Volume profile:** both queues are oldest-first and bounded — default queue
`plan_state IS NULL|'planned'` capped by `--limit`/`SCAN_LIMIT=5000`, retry queue capped
at the argv `200` (`fmd/orchestrate/plan.py:1099,1457`; `repositories.py:2327-2336`).
Unselected corpus gets nothing this run — see §5.

## 2. OUTPUT promise (what acquire/extract may assume)

- **Plan columns written:** `documents{extraction_family,entity_id,plan_state,
  plan_confidence,plan_reason,role}` via `set_plan` (`repositories.py:2086-2135`).
  Planner-extractable ⇔ `family ∧ entity ∧ state='linked'` (`planner.py:236-238`);
  the SQL extract queue is wider (`role='evidence' ∧ family∧entity ∧
  plan_state<>'needs_review'` ∧ ¬duplicate ∧ ¬admission-refused ∧ retry gates clear;
  `repositories.py:3430-3491`). Confidence semantics: linked `min(family_conf,
  entity_score)`, abstained-entity `family_conf·0.5`, defer `best_score`
  (`planner.py:595-638`). ⚠️ Planner `signals` (channels, scores, mentions, shape kind)
  are **in-memory only** — `set_plan` has no signals column, so per-decision provenance
  cannot be audited from stored rows below the stamped reason.
- **Every *selected* candidate lands in exactly one counted bucket — PARTIAL as
  "terminal".** In `PlanningPass.run` every selected candidate ends in one of
  `rejected_http | skipped_current | skipped_terminal | parked_exhausted |
  skipped_backoff | acquisition_failed | awaiting_text | planned+linked | needs_review |
  skipped_not_applicable | still_abstained`, cross-cut by `review_cleared/review_parked`
  and `plan.reason.*` (`fmd/orchestrate/plan.py:1531-1746`). But `awaiting_text` and
  `skipped_backoff` are explicitly **non-terminal deferrals**; selection is bounded
  (§1); the `PlanStage` cache-miss path (`no_parse_cache`) continues with no retry record
  and no persisted decision (`plan.py:571-575`); and the gate enforces no accounting
  (`planned, min_count: 0`, no `offered_key`/`done_keys`; `pipeline.yaml:347-359`).
  A promise of "terminal outcome for every candidate in one run" is one the code
  **cannot currently keep**.
- **Bounded fingerprint retries — VERIFIED for `PlanningPass`, REFUTED for a
  PlanStage-only loop.** Generic bound `max_attempts: 5`, backoff 6h doubling to 7d,
  `family_undetected_max_attempts: 2` (`config/pipeline.yaml:25-32`;
  `fmd/orchestrate/retry.py:60-108`). Fingerprint
  `family_undetected_text|fp:<text_sha256[:12]>:plan_v<ver>`: after 2 spent attempts at
  the same digest+version ⇒ terminal `family_undetected_exhausted`; changed
  digest/version clears and restarts (`retry.py:248-283`; `plan.py:150-191`). Only
  `PlanningPass` records the fingerprint and sets `signals["text_sha256"]`
  (`plan.py:1371,1786-1798`). ⚠️ **Defect:** `PlanStage` never sets `text_sha256` and
  records the bare reason (`plan.py:612-618,926-932`), so its fingerprint is always
  `no-text:plan_v…` against a `None` stored fingerprint ⇒ the bound clears the row
  every run. The 2-attempt bound fires only on the `PlanningPass` path. Queue side
  honours the ledger everywhere (backoff/exhausted/terminal excluded in SQL and in-pass;
  `repositories.py:2318-2322,3456-3474`; `retry.py:175-196`). `skipped_backoff` applies
  **even under `--force`**, and `--force` on an exhausted row parks rather than
  re-decides — only terminal rows are force-bypassed (`plan.py:1564-1610`).
- **Ambiguity never terminal-refused at `plan_state` level — VERIFIED, with a ledger
  caveat.** `ambiguous_family`, `mlt_relevance_ambiguous`, `entity_ambiguous` all persist
  `needs_review`, never `abstained` (`planner.py:484-503,597,620,629-633`;
  `fmd/plan/gates.py:339-341,425-433`). Plain refusals are distinct:
  `not_mlt_relevant` → `abstained`. ⚠️ Ledger level: `is_terminal_plan_reason` is true
  for **any** `needs_review` state and `ambiguous_family` is in `TERMINAL_PLAN_REASONS`,
  so ambiguous verdicts are **settled terminal in `retry_state`** (human-owned in
  `plan_state`, not retried) — reopening needs stale settlement inputs or `--force`
  (§2 reopen below). `entity_ambiguous`/`entity_unresolved` are carved out as bounded
  attempts (max 5) with `needs_review` visible throughout (`plan.py:109-120,650-652`).
- **Entity-hint backfill + bounded terminal reopen — VERIFIED (entity/version inputs
  only).** Backfill runs first every pass: fills only `entity_id IS NULL` evidence rows
  from the unique host mapping, keyset-paged (scan 20000, page 500), counter
  `plan.entity_backfilled` (`plan.py:1101-1107,1164-1214`; `repositories.py:2146-2178`).
  Reopen runs only `retry ∧ ¬force` (the chain argv satisfies this): scans terminal plan
  rows (evidence, no human audit, not 404/410), clears the retry row iff
  `settlement_is_stale` against fingerprint `plan_v<ver>:ent_<id>` — admission refusals
  (`not_mlt_relevant|no_mlt_programme`) ignore the entity hint, version-only
  (`plan.py:1109-1112,1216-1277,1489-1518`; `retry.py:286-356`). Counters
  `plan.terminal_reopened[.refusal]`, `plan.terminal_settled.refusal`.
  ⚠️ **REFUTED on main:** a *text* change (re-acquired snapshot) does **not** reopen —
  the text digest is deliberately absent from the settlement fingerprint (`retry.py:292-298`).
  That is precisely the in-flight consumer track (§5).
- **Non-programme shapes terminal — VERIFIED terminal, PARTIAL attribution.**
  Phase-B no-family + cover (first 1200 chars) naming a shape in
  `DEFAULT_NON_PROGRAMME_SHAPES` (hostel_rules, code_of_conduct, anti_ragging,
  gazette_notification, pay_matrix, financial_statement, …) ⇒
  `not_programme_evidence`, state `abstained`, settled terminal
  (`fmd/plan/rules.py:194-259,350,744-765`; `planner.py:444-460,619-623`;
  `retry.py:222-224`). ⚠️ The specific shape (`signals["non_programme_shape"]`) is
  never persisted and no counter distinguishes shapes — only generic
  `plan.reason.not_programme_evidence`.
- **Retry-ledger settlement semantics.** `linked`/`not_applicable` ⇒ row deleted;
  terminal content verdict ⇒ row kept `terminal=true` with settlement fingerprint
  (attempts untouched); anything else ⇒ attempt recorded with backoff
  `LEAST(backoff·2^attempts, cap)`; at bound ⇒ terminal settle + park `needs_review`
  (`plan.py:1701-1743`; `repositories.py:2641-2663,6719-6773`; `retry.py:463-506`;
  mirrored in `PlanStage`, `plan.py:645-663`). 404/410 pre-pass sets
  `not_applicable/http_<status>` and **deletes** retry rows before candidates
  (`plan.py:1494-1504`; `repositories.py:2411-2454`) — ⚠️ the per-doc
  `_reject_terminal_http` keeps them settled instead and is unreachable from current
  queues; the two mechanisms disagree.
- **Document-level `needs_review` ≠ abstained ≠ unplanned:** `needs_review` = human
  queue, never extracted; `abstained` = planner terminal answer with reason;
  `unplanned` = whole-corpus tally (`corpus_unplanned` partition, §3/§5).

## 3. Measurable quality gates (4 signals, plan-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | Persisted family/entity/state are the decision; settlement auditable in the ledger | `documents{plan_state,plan_confidence,plan_reason}` + `retry_state.last_reason` fingerprint; reason codes `plan.reason.<code>` (`plan.py:1688`); ⚠️ no span/provenance exists (plan emits no claims) and planner `signals` are not persisted (§2) — accuracy cannot be audited deeper from stored rows | `documents`, `retry_state`; stdout summary JSON |
| **Coverage** | Offered = accounted **within the selected set**; whole-corpus backlog visible | Standalone bumps (`plan.py:1458-1482,1520-1835`): `plan.candidates, awaiting_text, planned, linked, needs_review, skipped_not_applicable, still_abstained, acquisition_failed, unchanged, plan.skipped_current, plan.skipped_backoff, plan.skipped_terminal, plan.parked_exhausted{,.<reason>}, plan.settled_terminal{,.<code>}, plan.reason.<code>, plan.review_cleared, plan.review_parked, plan.rejected_http{,.retries_cleared,.http_404,.http_410}, plan.entity_backfilled, plan.terminal_reopened{,.refusal}, plan.terminal_settled.refusal, plan.exhausted_settled, plan.entity_hint.<src>{,.accepted}, plan.programme_gate.<outcome>, plan.programme_gate.reason.<r>`; extract-time `PlanStage` (into extract summary): `plan.deferred, plan.<state>, plan.family.<f>, plan.reason.<r>, plan.phase_b.{resolved_family,resolved_entity,still_abstained,pages_acquired,pages_extractable,pages_partial,pages_wasted,no_text,text_unmatched,no_parse_cache,plausible,family_without_entity,blocked.<r>,skipped_not_plausible{,.<r>},skipped_unresolved_entity{,.<r>},parked{,.<r>},wasted.<r>,partial.<r>,acquire_failed}` + `metadata.phase_b` (capped 50); corpus tallies are **extract-run** counters, not plan's: `corpus_unplanned{reason:n}, corpus_not_applicable, corpus_parked, corpus_settled` (§5 partition). ⚠️ Gate enforces nothing: `count_key: planned, min_count: 0`, no `offered_key`/`done_keys` (`pipeline.yaml:347-359`) | summary counts; `pipeline_runs.counts_json` (**counts only** — metadata dropped, and a link-nothing run's SQL row may lack `planned` entirely; `ledger.py:348-356`); raw child stdout (chain) |
| **Scalability** | Bounded scans; per-document cost visible | No pages/VRAM counters in the standalone pass (`categories: [db]`; T0 text only); wall via `duration_ms` / chain `duration_s`+throughput (`pipeline.py:937-941`); hard bounds `SCAN_LIMIT=5000`, backfill/reopen scans 20000 (page 500), retry fetch 200, timeout 1800s+10s/item. ⚠️ Code-observed cost with **no counter**: ER candidate universe + alias index rebuilt **per document** — O(docs×universe) (`planner.py:954,958,1076`) | summary; `events.ndjson`; chain resource samples |
| **Logging** | Decisions queryable offline; failures carry reasons | Standalone plan appends **no** per-doc outcomes and **no** `failures[]` (only a warning per unreadable snapshot; `plan.py:1330-1334`); durable per-doc trace = `documents` plan columns + `retry_state.last_reason`; `summary.failed` is **never set** by either class ⇒ `fmd plan` exit code is 0 even for all-failed runs. Metadata: `stage_detail=planning_pass, planner_version, force, retry_abstained, reasons{}, plan_outcomes{newly_linked,newly_settled,review_cleared,review_parked}` (`plan.py:1748-1775`, SQL-dropped) | stdout JSON; `raw/03-plan.stdout.log` (in-chain); `events.ndjson` stage.start/end under id `plan`; child `pipeline_runs` row under **`stage='crawl'`** (run_id `plan-<uuid>`; `plan.py:1947-1966`); **no quality-stats keys** and no standalone `summary.json` (never calls `capture_standalone_run`) |

Recording-surface quirks (verified): the planning pass records under `stage='crawl'`
with `metadata.stage_detail='planning_pass'` — there is **no `plan` value** in the
`pipeline_runs.stage` CHECK set (`0013:23-27`; `repositories.py:837-852`);
`RunSummary._effective_keys` special-cases crawl+planning_pass → `("planned",)`
(`ledger.py:114-116,221-225`). Ledger write failure is swallowed (warning only;
`plan.py:1982-1985`). Logs-manager has no plan-specific quality-stats keys; its
standalone-synthesis maps key plan as `("cpu",)` vs pipeline `[db]` (inconsistency),
and a standalone summary fallback keys by payload stage `"crawl"`
(`logs_manager.py:210-217,1660-1686,1720-1735`).

## 4. Producer stamp

**Required (proposed v1):** `stage:"plan"`, `contract_version:1`, `code_sha`
(+`git_dirty`), `produced_at`, `run_id`, `planner_version`, `config/plan.yaml` hash,
settlement-fingerprint version.

**Home:** extend the `config/pipeline.yaml:contracts` block proposed in `crawl.md` §4
with `plan: 1`; carrier `summary.metadata["producer_stamp"]` + stamp the fingerprint
already carried in `retry_state.last_reason`.

**Present today:** `planner_version` = `config/plan.yaml:33` `"6"`; `PlanningPass`
stamps **only its own** decisions as a `plan_reason` suffix (`<code>|plan_v6`, bare
`plan_v6` for linked/not_applicable), `defer_for_text` rows deliberately unstamped
(`fmd/plan/versioning.py:3-20,83-91`; `plan.py:1398-1399` — `stamp_reason` has exactly
one production caller); fingerprint strings in `retry_state.last_reason` also carry
`plan_v<ver>` (`retry.py:255-298`); run-level `metadata.planner_version` (`plan.py:1749`).
**Gaps (verified):** crawl Phase-A/B and extract-time `PlanStage` decisions are written
**unstamped** via `persist_plan` (`fmd/orchestrate/crawl.py:2038`; `plan.py:619`) — the
suffix understates coverage; **no `git_sha`/config hash on any plan row or child
summary** (chain manifest/`run.start` only; standalone `fmd plan` has no git stamp
anywhere); no planner-version column on `documents` (by design —
`versioning.py:3-6` — staleness is parsed from `plan_reason`); the `pipeline_runs` row
carries neither metadata nor `git_sha` (§3).

## 5. Known deviations

All live counts below are **UNVERIFIED** (no DB queried for this doc); mechanisms
verified in code on this base.

- **`needs_review` accumulation — mechanism VERIFIED, current size UNVERIFIED.**
  Producers: planner ambiguity (`mlt_relevance_ambiguous`, `ambiguous_family`,
  `entity_ambiguous`; `planner.py:484-633`), retry-bound parking
  (`retry.py:420-571`; budgets `config/pipeline.yaml:25-32`), T3 escalation
  (`fmd/extract/pipeline.py:476-488`), planning-pass exhaust (`plan.py:1574-1606`),
  `PlanStage` `no_plausible_family` park (`plan.py:524-541,878-908`). Consumers on
  main: human review actions, `--force` (stale-version rows only — **not** exhausted
  rows), `--retry-abstained` (non-terminal rows), stale-settlement reopen
  (entity/version only, retry runs only). A settled `needs_review` with unchanged
  inputs has **no automatic consumer** on main. **In flight:** track
  `v1/plan-review-consumer` (worktree on parent `70caf39`, uncommitted at dispatch,
  actively changing) adds the text digest to settlement identity
  (`settlement_fingerprint` gains `:txt_<sha256[:12]>`) so a parked verdict whose
  latest snapshot changed is re-armed for exactly one re-decision, with counters
  `plan.review_reopened[.<code>]`/`plan.review_settled[.<code>]`. This contract does
  **not** promise text-change reopening until it lands.
- **`corpus_unplanned` partition semantics — VERIFIED, with one invisibility defect.**
  `count_unplanned` (`repositories.py:2180-2246`): non-evidence→`not_applicable`;
  evidence `duplicate_of:*`→`duplicate`; `family∧entity∧¬needs_review`→**excluded
  entirely**; `needs_review`→`parked` if settled else `needs_review`; other
  settled→`settled`; else `missing_family`/`unresolved_entity`. Extract pops
  `not_applicable/parked/settled` into separate `corpus_*` bumps; `corpus_unplanned` =
  `missing_family+needs_review+unresolved_entity+duplicate`
  (`fmd/orchestrate/extract.py:1286-1321`). Historical "1,041 unplanned, 1,095 settled
  (drained13ad)" is recorded in-code (`repositories.py:2195-2197`) — historical only,
  **current count UNVERIFIED**. ⚠️ Defect: admission-refused documents retaining
  family+entity (e.g. `no_mlt_programme`) hit the exclusion `continue`
  (`repositories.py:2227-2230`) and appear in **no** corpus bucket, despite the extract
  queue excluding them (`:3445-3450`) — `corpus_*` completeness cannot be promised.
- **Bounded fingerprint retries do not bind on the PlanStage-only path (§2 defect)** —
  a promise the code cannot currently keep there.
- **SQL vs Python replannable mismatch:** `_PLANNER_SHAPED_REASON_SQL`
  (`repositories.py:477-486`) omits `family_undetected_exhausted,
  institution_scope_document, multi_programme_document, no_mlt_programme` that
  `versioning.PLANNER_REASON_CODES` includes — unstamped legacy rows with those reasons
  enter **neither** force nor retry SQL queues (stamped rows match via `LIKE '%|plan_v%'`).

## 6. Frozen-corpus boundary (plan shadow harness)

Freeze **inputs**: `documents` (all columns incl. plan block, role, kind, http_status,
entity hints, dedupe block), `snapshots` rows + store bytes (`objects/<aa>/<sha256>`),
`entities` + `entity_aliases`, `institution_domains`, `sources` registry rows,
`review_audit`, `retry_state` (plan rows at minimum), `schema_migrations` (minimum
`0003+0004+0015+0025`); for the PlanStage half additionally `document_parses` rows +
payloads and the acquire policy/caches. Freeze **versions**: `config/plan.yaml` whole
file (`version:"6"` `:33`), `config/pipeline.yaml` retry block (`:25-32`) + plan argv,
ER config (embeddings forced off unless opted in; `planner.py:360-367`), code
`fmd/plan/{planner,rules,gates,roles,versioning,mentions,duplicates}.py` +
`fmd/orchestrate/{plan,retry}.py` + `fmd/domains.py`. Freeze **expected outputs**:
`documents` plan columns, `retry_state` rows (attempts/`last_reason` modulo DB-clock
`next_retry_at`), stdout summary JSON (run_id is `plan-<uuid>` — random by construction;
`plan.py:1962`), `pipeline_runs` row (`stage='crawl'`, counts only). Invalidation
boundary to assert: settlement fingerprint `(plan_v<ver>, ent_<id>[, txt_<digest>])` —
on this base the text component does **not** exist (§2/§5).
