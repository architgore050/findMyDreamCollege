# Contract — stage 08 `programmes`

**Status:** contract v1 (proposed; `contract_version` is not yet in code/config — see §4).
**Base:** `ad75721cbaa26f3e6d14f7a9d9a1149f8858bda3` (citations verified on `77b3dde`; only `parse_cache.py` lines moved since). **Chain position:**
`verify → programmes → score` (`config/pipeline.yaml:303`); `programmes` materialisation is
score's input producer (whole-table stage, `supports_limit: false`, `count_key: programmes`).
**Stage argv:** `fmd programmes materialise --force`, `categories: [db]`
(`config/pipeline.yaml:253-260`). One CLI invocation runs **three** materialisers
sequentially — programmes → exam windows → cost items (`fmd/cli.py:3019-3030`); only
`ServerControlError` is caught, any other exception propagates and later materialisers
never run (`cli.py:3042-3045`). Stage numbers in the `contracts/` set are e2e chain
positions (registry order in `config/pipeline.yaml:175-273`); the first five contracts
retain their original sequential titles.

Recording surfaces: §3 of `crawl.md` applies (RunSummary counts → `summary.json` +
`pipeline_runs.counts_json` via `SqlLedger`; logs-manager `quality-stats.json` +
`pipeline_run_quality`). ⚠️ Logs-manager UNKNOWN aggregate reads **extract only**, not
this stage (see `score.md` §3).

## 1. INPUT promise (what verify guarantees programmes)

| Guarantee | Enforced by |
|---|---|
| Programme/exam claim pool is verified-only: `verification_status='supported' ∧ superseded_by IS NULL ∧ method<>'modelled' ∧ (role='evidence' ∨ (role='inventory' ∧ predicate ∈ institution_recognition_predicates)) ∧ entity.kind='institution'`; **no predicate filter** — all predicates fetched, the pure layer selects | `fmd/db/repositories.py:4307-4314`; caller passes `mapping.institution_recognition_predicates` (`fmd/ingest/materialise.py:613`); pure re-check identical (`fmd/ingest/programmes.py:672-690`) |
| Exam-window pool is stricter: same eligibility ∧ `role='evidence'` (no inventory exemption) ∧ `predicate ∈ WINDOW_PREDICATES` (`exam.name/cycle_year/registration_opens/_closes/sitting_dates`) | `repositories.py:4900-4904`; `fmd/ingest/exam_windows.py:67-80` |
| Cost pool is deliberately **unfiltered**: every stored fee-vocabulary claim regardless of status is fetched and eligibility is applied by the planner with per-reason buckets (`COST_PREDICATES`: `fee.tuition/hostel/mess/mandatory/other`, context `fee.currency/period/academic_year/period_note`, aggregate `fee.total_first_year`, `exam.fee`) | `repositories.py:5050-5075`; `fmd/ingest/cost_items.py:70-75,130-150` |
| Ordering inside the invocation: cost attribution reads programmes materialised **earlier in the same run** | `cli.py:3019-3030` |

Verify normally runs inline in extract, so by stage 08 claims are already `supported`
(`config/pipeline.yaml:399-403`); materialise re-verifies independently regardless.

## 2. OUTPUT promise (what score may assume)

- **Programme row:** `programmes{id,institution_id FK,name,credential_level,duration_months,internship_months,affiliated_university_id FK,recognition_status,seats,medium,created_at}`
  (`0001:184-201`) + `normalised_name NOT NULL`, `field_sources jsonb`, `needs_review`,
  `review_reasons jsonb`, `source_family` (`0006:22-51`) + `in_scope,scope_reason,
  scope_tier ∈ rule\|semantic\|manual,scope_evidence,scope_model,scope_prompt_version,
  scope_cached,scope_decided_at` (`0010:33-65`) + widened credential vocabulary
  (`0026:23-25`). NULL = absent, never backfilled (`programmes.py:15-16`); semesters are
  never converted to months (`materialise.py:21`).
- **Credential scope: bachelor's-level MLT/MLS only, no Master's — ⚠️ config-enforced,
  not schema-enforced.** `credential_level ∈ degree|diploma|lateral_entry|certificate|
  postgraduate|unknown` is classified from the printed name only, postgraduate matched
  first (`config/sources.yaml:1374-1388`; `programmes.py:97-129,519-531`); a defaulted
  level ⇒ `credential_level_defaulted` + `needs_review` (`programmes.py:942-943,1022-1023`).
  But `postgraduate` alone does **not** block scoring — `is_scoreable` checks only
  `in_scope/needs_review` (`fmd/score/aggregate.py:63-65`). Exclusion of Master's rests
  entirely on the Tier-1 scoper exclude patterns (`\bmaster\b, \bm\s?sc\b, postgraduate,
  \bm\s?phil\b, \ph\s?d\b`; `config/programmes.yaml:111-121`), exclude-beats-include
  (`fmd/programmes/taxonomy.py:174-184`). Without a scoper the draft defaults
  `in_scope=True` (`programmes.py:599-607`; `materialise.py:1052-1054`). Scope
  precedence manual > exclude > include > semantic > uncertain; uncertain ⇒
  `needs_review` + `scope_uncertain`, never ranked (`config/programmes.yaml:13-17`;
  `programmes.py:648-669`). Note "bachelor's only" is imprecise: `dmlt` diplomas are
  in-scope by design (`config/programmes.yaml:83`).
- **`needs_review` is never scored (triple defence, verified).** Score queue filter
  `in_scope=True ∧ needs_review=False` (`fmd/orchestrate/score.py:136-144`;
  `repositories.py:4771-4776`), defensive re-check with counted `out_of_scope`/
  `needs_review` skips (`score.py:155-170`), scorer refusal `OutOfScopeProgramme`
  (`aggregate.py:68-85`). Materialise side: `needs_review` rows are **written and kept**
  for audit, never dropped (`materialise.py:270-271`).
- **Recognition pool order + grade routing.** Pool precedence (`programmes.py:982-988`):
  (1) programme-qualified claims × `recognition_predicates`, (2) entity-level claims ×
  `recognition_predicates`, (3) entity-level claims × `institution_recognition_predicates`
  (`config/sources.yaml:1357-1367`). Shared walk (`fmd/recognition.py:280-327`): status
  (rank 0) beats NAAC grade (rank 1) **across pools**; an unreadable claim never ends
  the walk; all-unreadable ⇒ fallback + `recognition_value_ambiguous`
  (`programmes.py:991-1006`). Grade routing: a bare grade token is re-keyed in
  `field_sources` to `accreditation.naac_grade` (`recognition.py:216-268`).
  ⚠️ The row column still writes `recognition_status='recognised'` on grade-only
  evidence (`programmes.py:720-722`) — "a grade is not a recognition status" is kept
  in `field_sources` routing but **not** in the column.
- **Dedupe/merge audit + stale reconciliation.** Grouping key
  `(institution, normalised_name)` (ER-normalise + alias table; `programmes.py:449-467`).
  Only **declared** synonyms fold (`bachelor_medical_laboratory = [bsc mlt, bsc mls]`;
  `sources.yaml:1428-1432`): survivor = most `field_sources`, tie earliest name claim;
  gaps filled, never overwritten, claim ids carried (`programmes.py:1062-1156`).
  Similar-but-undeclared names are flagged `needs_review`, never merged (`:1159-1182`).
  Stored-row pass folds duplicates then reconciles **stale** rows (key absent from plan)
  into the most-similar current row of the same institution (`materialise.py:770-991`);
  `merge_into` re-points `cost_items`, inherits `field_sources` survivor-wins, **deletes**
  the source row, claims untouched (`repositories.py:4698-4740`). ⚠️ The audit list is
  in-memory → summary metadata capped at 50 (`materialise.py:1114-1124`); there is no
  durable programme-merge audit table (`er_audit` is entity-resolution only).
- **Document-title names refused/retired (both layers).** Whole-token titles
  (`syllabus, curriculum, regulations, prospectus`; `fmd/programmes/normalise.py:58-83`):
  a name claim carrying one is refused **before grouping** with
  `document_title_not_programme_name` (`programmes.py:208,844-865`); a stored row with
  such a name is parked `in_scope=false, scope_tier='rule'` — never deleted, manual-tier
  rows never overridden, second pass no-op (`materialise.py:829-905`). Retired rows are
  written `needs_review=False`, leaving the review queue by design (`:898-899`).
- **Cost items — complete tuple only.** Amount (finite `Decimal ≥ 0`) + printed currency
  (`^[A-Z]{3}$` from claim `unit`, never inferred from country; or a single
  document-level `fee.currency` join) + representable period (`one_time|per_year|
  per_month` only) — else refused with a reason, no row (`cost_items.py:3-6,156-202`).
  A printed **semester period ⇒ `period_not_representable`, never annualised**.
  Attribution (`cost_items.py:269-301`): exactly 1 candidate programme ⇒ programme row;
  >1 ⇒ `ambiguous_programme` refused **even if institution-wide wording is present**;
  0 ⇒ institution-scoped row iff the verbatim claim text matches `INSTITUTION_SCOPE`
  (`:103-108`), never the document title. ⚠️ The candidate list is **all** rows for the institution unfiltered
  (`repositories.py:4380-4386`) — a fee can attach to an out-of-scope/`needs_review` sole
  programme. Aggregate guard: `fee.total_first_year` materialises only when no component
  price covers the same scope+year (`cost_items.py:563-620`).
  - *Amendment (programmes phase-1 fixes, Fix 4):* tuple completeness is evaluated
    **before** attribution — amount, then currency, then period
    (`period_not_representable` included) — so an incomplete tuple reports its own
    defect and is never masked behind `no_programme`/`ambiguous_programme` (the
    outcome, no row, is unchanged). With >1 candidate programmes, an **exact
    normalised-name match** between the fee claim's own quote/row-label programme
    name and exactly one programme row (ER-normalised, plural-folded token
    sequence; a named field equal to the row's name/key, or that sequence verbatim
    in the quote) attaches the cost item to that row, recorded as
    `programme_named=<normalised_name>` in `basis`. Fuzzy or partial-token matches
    do **not** attach (`ambiguous_programme` stays).
- **Exam windows — curated catalogue, balanced skip accounting.** Catalogue is the
  single authority (`config/exams.yaml:27-155`, 10 exams, registration windows all-null
  ⇒ filter UNKNOWN); a printed non-catalogue name ⇒ `exam_not_in_catalogue` by
  construction (`exam_windows.py:18-31`). Matching is exact normalised equality or
  token-prefix over name+aliases; two matches ⇒ `ambiguous_exam_name`, empty ⇒
  `empty_exam_name` (`:117-170`). CLI passes the **registry** catalogue, not DB rows
  (`cli.py:3028`). *Amendment (Fix 4):* when a name is printed the catalogue check
  runs before the window-field check — a named-but-dateless uncatalogued exam
  reports `exam_not_in_catalogue` (or `ambiguous_exam_name`), never
  `no_window_field`; unnamed extractions keep `no_exam_name`/`no_window_field`.
  Merge per `(exam_id, cycle_year)`: later extraction fills, never
  erases; month-precision ⇒ datetime stays NULL (`exam_windows.py:38-45,566-570`).
  ⚠️ Balance `exam_window_accounted == exam_window_claims` covers the **eligible subset
  only** — ineligible exam claims are never fetched (§1), so equality does not prove
  balance over all stored exam claims.
- **Seats — explicit thin (landed, `77b3dde`).** Only `seats.intake|seats.sanctioned`
  per-programme claims set `seats` (`sources.yaml:1348-1350`; `programmes.py:961-966`);
  `seats.total` is refused as an aggregate before grouping (`programmes.py:201,803-817`);
  `seats.admitted` is never consumed. A seatless programme carries
  `seats_reason=thin_no_seats_claim` and a **bounded** gapfill request is queued
  (in-scope only, one per (snapshot, `intake`) pair, pending-dedupe + cooldowns;
  `materialise.py:155,510,580`). ⚠️ `programmes_without_seats` counts **all** seatless
  entries while `seats_gapfill_{queued,skipped}` cover in-scope only — the counters do
  not reconcile to each other (`materialise.py:510,736`).

## 3. Measurable quality gates (4 signals, programmes-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | Every attribute resolves to a claim; refusals are reasons, never silent drops | `field_sources` predicate→claim-id per attribute (`programmes.py:939-1006`); cost/exam `source_claim_id{+confidence,basis}` (`cost_items.py:319-363`; `exam_windows.py:261-276`); in-planner bucket assert `claims == context_claims + len(skipped) + claimed` (`cost_items.py:748-750`); exam equality `exam_window_accounted == exam_window_claims` over eligible subset only (§2) | `programmes.field_sources`, `cost_items.basis`, summary counts |
| **Coverage** | Offered (`claims`) = accounted; thin columns visible | CLI counts (`cli.py:3052-3100`): `claims,programmes` (=len(plan entries), **not** written),`written,created,updated,unchanged,rejected,merged,retired,aggregates_refused,programmes_without_seats,seats_gapfill_queued,seats_gapfill_skipped,exam_window_claims,exam_window_accounted,exam_windows,exam_windows_written,exam_window_skipped{,.<reason>},fee_claims,fee_context_claims,cost_items_claimed,cost_items,cost_items_written,cost_items_created,cost_items_updated,cost_items_unchanged,cost_items_removed,cost_item_skipped{,.<reason>},fee_extraction_skipped{,.<reason>}`; metadata `table{total,needs_review,with_duration,with_internship,with_seats,with_recognition}` (`repositories.py:4326-4331` — **no medium/affiliation counter exists**) + `scope{in_scope,out_of_scope,tier_*}` (`cli.py:3101-3105`) | `summary.json`; `pipeline_runs.counts_json`; gate `config/pipeline.yaml:405-413` (`offered_key: claims`) |
| **Scalability** | Whole-table scan cost is visible; no silent truncation | `supports_limit: false`, `timeout_s: 900`, `categories: [db]` (`pipeline.yaml:253-260`); ⚠️ Tier-2 semantic classifier may call a model when a router is built (non-dry) — unavailable ⇒ uncertain→`needs_review`, never guessed (`cli.py:870-874,3017-3023`); `effective = programmes` (`ledger.py:109`) | summary `duration_ms`; `events.ndjson` |
| **Logging** | Per-entry outcome + reason lines; counters exact past detail caps | per-entry stdout lines (action, changed fields, seats, review reasons; `cli.py:3167-3196`); reconciliation/refusal lines; metadata detail capped at 50 while counters stay exact (`materialise.py:1114-1124`) | `raw/` logs, `summary.json`, `logs/quality-stats.json`; `fmd pipeline insights` |

⚠️ Counter-semantics divergence: the crawl-path `materialise_stage_run` bumps
`programmes = result.written` plus differently-named counters (`programme_claims,
programmes_rejected, programmes_created/updated, programmes_needs_review,
programmes_merged, programmes_retired`; `materialise.py:1099-1113`). The pipeline gate
reads the CLI names (§3), where `programmes` = planned entries — `min_count: 1` is
satisfiable by planned-but-unwritten rows on a `--force` rerun.

## 4. Producer stamp

**Required (proposed v1):** `stage:"programmes"`, `contract_version:1`, `code_sha`
(+`git_dirty`), `produced_at`, `run_id`, materialise/mapping version (hash of the
`sources.yaml` programmes mapping block + `config/programmes.yaml:24` version
`programmes-v1`), `predicates_version`/hash, `claims_hash`/corpus stamp over the
eligible claim set.

**Home:** extend the `config/pipeline.yaml:contracts` block proposed in `crawl.md` §4
with `programmes: 1`; carrier `RunSummary.metadata["producer_stamp"]` + stamp on rows
(next migration).

**Present today:** `field_sources` claim ids per attribute; `source_family`
(`programmes.py:1013`); scope quad `scope_model/scope_prompt_version/scope_cached/
scope_decided_at` **only when a scoper decided** (rule/manual ⇒ model/prompt NULL;
`materialise.py:273-279`) — that prompt version is the *classifier's*, not a
materialisation stamp; classifier cache rows (`model,prompt_version,definition_version,
attempts`; `0010:67-88`); cost `source_claim_id+confidence+basis`, exam
`source_claim_id+observed_at`.
**Gaps (verified by absence):** **no `code_sha`, no `contract_version`, no
materialise/mapping version, no `claims_hash` on any output row** — `fmd/ingest/` has
no producer stamp at all; neither `config/programmes.yaml:24` version nor the sources
mapping is stamped onto rows. A mapping change is invisible in stored rows today.

## 5. Known deviations

All live counts below are **UNVERIFIED** (no DB queried for this doc); mechanisms
verified in code.

- **Master's exclusion is not kept by the schema (§2).** `credential_level=
  'postgraduate'` does not block scoring; exclusion depends on the Tier-1 scoper being
  configured. This is a promise the code cannot currently keep unconditionally.
- **Medium/affiliation coverage 0 — mechanism VERIFIED, figure structural.** On this
  base the consumer side is wired (predicates `curriculum.medium, programme.medium,
  *.affiliated_university` in `sources.yaml:1351-1356`; draft fields, persistence,
  exact-then-ER resolution, unresolved ⇒ `needs_review`) but **no producer exists**: no
  such fields in the extract schemas and no such predicate rows in
  `config/predicates.yaml`; `programme.medium` is phantom vocabulary; and
  `ProgrammesRepo.counts()` has no medium/affiliation counter, so "0" is provable only
  by absence. **In flight:** track `v1/programmes-medium-affiliation` (worktree on
  parent `70caf39`, uncommitted at dispatch) adds the schema fields, predicate rows
  (version `2026-12-17.1 → 2026-12-28.1`), new prompts, and thin counters
  `programmes_without_medium/affiliation` — but no `cli.py` bumps yet, so the pipeline
  path would not surface them even after merge.
- **"Seats 2/85" — UNVERIFIED** (see `score.md` §5); the thin mechanism §2 is landed
  on this base, so the figure is now provable per run via `programmes_without_seats` +
  `table.with_seats`, not from code.
- **"cost_items 0" / "exam_windows 0" — gates VERIFIED, live values UNVERIFIED**
  (mechanisms in `score.md` §5 and §2 above; per-run proof via
  `cost_item_skipped.<reason>` / `exam_window_accounted == exam_window_claims`).
- **Grade→`recognised` column caveat (§2)** and **sole-programme cost attribution to
  an out-of-scope/`needs_review` row (§1–2)** are standing accuracy risks.
- **No producer stamp (§4), no frozen corpus (§6)** — downstream cannot prove
  reuse-safety or replay from rows alone today.

## 6. Frozen-corpus boundary (programmes shadow harness)

**No freeze exists in code today:** materialise fetches the live claims table at
execution, whole-table, with no `as_of`, no snapshot pin and no claims-hash
(`materialise.py:611-616`); the three materialisers are three sequential live reads
with no cross-materialiser snapshot — a claim verified between the programmes fetch
and the cost fetch lands in `cost_items` but not `programmes` (`cli.py:3019-3030`).
Reproducibility rests solely on `field_sources`/`source_claim_id` pointers into the
append-only claims table.
Freeze **inputs** (as a DB copy, the only honest boundary available): `claims`
(verified pool §1 — preserve claim ids), `entities`, existing `programmes` rows
(incl. `field_sources`, scope columns), `cost_items`, `exam_windows`, `exams` seed rows,
`schema_migrations` (minimum `0001+0006+0010+0026+0032`). Freeze **versions**:
`config/sources.yaml` programmes mapping block (`:1348-1432`), `config/programmes.yaml`
(whole file; scoper patterns `:111-121`, version `:24`), `config/predicates.yaml`
(`seats.sanctioned` alias `:840-841`), `config/exams.yaml` (`:27-155`), `config/
gapfill.yaml` (seats-thin queue bounds), `fmd/ingest/{programmes,materialise,
cost_items,exam_windows}.py` + `fmd/programmes/{normalise,taxonomy}.py` +
`fmd/recognition.py`. Freeze **expected outputs**: `programmes/cost_items/exam_windows`
row deltas, summary counts (§3) + metadata (`table`, `scope`, capped `reconciliations[]`).
`--dry-run` exists (`cli.py:862-866`) but the pipeline argv never uses it — a shadow
run must use it explicitly or a restored DB copy.
