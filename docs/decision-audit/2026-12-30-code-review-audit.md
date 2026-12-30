# Code review audit — correctness, tests, web, ops and medium-scale risks

**Date:** 2026-12-30
**Base:** `94aeadd` (2026-12-13) plus the staged working-tree artifacts.
**Scope:** the whole codebase — `packages/pipeline/fmd/**`, `config/**`,
`db/migrations/**`, `apps/web/**`, `scripts/**`, `infra/**`, `Makefile/.github`, and the
test suite.
**Mode:** read-only static review. No tests, DB queries, model calls or GPU work were
run. Eight subsystem reviewers + three adversarial counter-audits checked the highest-
impact claims (35 claims: 0 refuted, 13 corrected/downgraded, 3 upgraded). Where a
finding has a root-cause/design analysis it is cross-referenced to the architecture audit
(`ARCH-nn`); this document is the defect inventory, test audit and fix order.

**Companion:** [`2026-12-30-architecture-decisions-audit.md`](./2026-12-30-architecture-decisions-audit.md).

Severity = user impact: **blocker** (a user following the product's commands gets no,
wrong, misleading or materially incomplete recommendation, or false confidence);
**major** (concrete harm on real data / next scale, or hides blockers); **minor**
(indirect/operator-only/latent).

---

## 1. Fix-first blockers (product-breaking)

These fifteen are the defects that make a "green" run fail the user's goal. They are
listed with the exact code evidence; details of the design fix are in the referenced
ARCH findings.

| ID | Defect (evidence) | Why the user is hurt | Required fix + acceptance |
|---|---|---|---|
| **CR-01** | Standard chain never materialises programmes; `e2e` also omits ingest (`config/pipeline.yaml:267-268`, worker `fmd/orchestrate/orchestrator.py:1087-1105`; score reads `programmes` at `fmd/orchestrate/score.py:79`; `fmd score` exits 0 with 0 programmes) | Empty shortlist on the documented path (`ARCH-01`) | Canonical chain includes ingest → … → programmes → score; fresh-DB one-command test produces `programmes>0` and a non-empty ranking |
| **CR-02** | Scoring, filters and API read all claims; only materialisation filters `supported`+non-modelled (`fmd/orchestrate/score.py:90`, `fmd/api.py:426,776-777`, `fmd/db/repositories.py:3176-3200` vs `3571-3595`); modelled claims mixed into evidence (`api.py:426-439,460-472`) | Rejected/unverified/modelled claims change the shortlist and are shown as evidence (`ARCH-02`) | One publishable-claim accessor used everywhere; API partitions methods; test: rejecting a claim changes at least one filter/score |
| **CR-03** | Scores use institution-wide claims and store/read under different ids (`fmd/orchestrate/score.py:88,130`; `fmd/api.py:431-432,742`; `db/migrations/0001_init.sql:206-209`); scope guard bypassed for dicts (`fmd/score/__init__.py:164-170`); `/api/rankings`, `/api/compare`, `/api/scoring/rerun` crash on out-of-scope rows in the fetched page (`api.py:811-817,1129-1133,2168-2178`); `/api/programmes` lists them (`:550-553,772-773`) | Wrong programme's data can be scored under this programme; ranking can 500; irrelevant rows ranked (`ARCH-03`) | One identity model; `in_scope=true` at repo boundary; per-row errors isolated; tests with two programmes at one college and an out-of-scope row |
| **CR-04** | 43/101 registry predicates have no extraction spec, ~42 have no producer; filters/flags read legacy bare names while extraction emits namespaced predicates (`fmd/filters/impl.py:209-241,425-430,571,810`, `fmd/score/evidence.py:29-52`, `fmd/score/flags.py:50-60,122-123,226-227`; fixtures hand-feed legacy names) | Eligibility, language, exam, travel, intake, budget, recognition, gaming and internship protections cannot fire on real data (`ARCH-04`) | Producer census + contract tests; derive or declare unimplemented; migrate consumers to canonical registry names; e2e fixture from a real placement/fee doc |
| **CR-05** | Recognition cutoff reads programme/legacy field; NAAC/UGC evidence is routed to `accreditation.institution_recognition_status` with no consumer (`fmd/filters/impl.py:209-241`, `fmd/extract/accreditation.py:60-75`, `fmd/extract/validate.py:3345-3393`); `unknown_blocks_ranking: false` (`config/weights.yaml:78`) | Unrecognised institutes are not excluded; user can rely on a degree the system cannot recognise (`ARCH-05`, upgraded) | Recognition-chain resolver with deciding claim; explicit unknown policy; fixtures for recognised/unrecognised/unknown |
| **CR-06** | Cost/DSR/quantile stack unwired: no `cost_items` writer, `quantiles.py` never called, no TCOA/P25/DSR/affordability producer, affordability needs hand-made claims, API hardcodes `method="extracted"`/confidence 1.0 (`fmd/api.py:684,694-695`; `fmd/score/sub_scores.py:651-710`); `food_topup` category cannot be stored (`config/cost_rules.yaml:15,26,39` vs `0001_init.sql:307-310`) | 20%-weighted affordability and budget filter permanently UNKNOWN; TCOA/DSR absent (`ARCH-06`) | Cost/derived-claim materialisation stage with spans/method; forward migration for categories; round-trip tests; real fee+placement acceptance |
| **CR-07** | UI-collected profile fields `regions`, `risk_appetite`, `qualitative` have zero consumers in `fmd`; ranking hardcodes `living="hostel"` (`fmd/api.py:742`; web form `apps/web/components/profile-form.tsx:550-587`); web can only supply income band while API refuses band→point (`fmd/api.py:592-615`; acceptance posts `annual_family_income` not in web schema `scripts/acceptance.sh:513-517`) | Shortlist computed for a different person; affordability always UNKNOWN for web users (`ARCH-07`) | Implement or remove each advertised field; decide income contract; test that varying each field changes output; acceptance uses web-shaped schema |
| **CR-08** | Provenance/eval/acceptance gates are fixture-only and vacuous: `require_snapshot=False`, zero claims → coverage 1.0, `gate_failed` ignores vacuous, golden set 5 entries, `test_eval_run.py` asserts the fixture, eval streams always exit 0/`ok:true`, acceptance passes on empty DB/broken model (`fmd/eval/run.py:241-246,308-324`, `fmd/eval/metrics.py:785-793,437-473`, `cli.py:1827-1845,2447-2449`, `fmd/eval/product.py:585`, `fmd/acceptance.py:78-86,111-138`, `scripts/acceptance.sh:352-359`) | "100% sourced" and acceptance prove nothing; broken spans/empty corpus pass (`ARCH-09`) | Non-vacuous real-corpus provenance with URL+fetched_at+sha256; extra claims count as FP; every stream exits non-zero on failure; expand golden set; CI runs it |
| **CR-09** | Claim value parsed from `row.value_cell` while quote/span stays `match.quote`; `value_quote` never checked (`fmd/extract/validate.py:3213-3227,1137-1150,4095-4097`); documented fuzzy ≥0.95 gate removed (`:3431-3439` vs brief §9 / doc 10); `seats.intake` has no plausibility band; count takes first digit run (`:3073-3091`, `config/bands.yaml:34-38`) | A published number can be absent from its own quote link; implausible intakes pass (`ARCH-10`) | Value must occur in `[char_start,char_end]`; validate `value_quote`; reconcile fuzzy gate with docs; bands from data/measurement; property test over real artifacts |
| **CR-10** | Acquisition substitutes/drops evidence: automatic T1/T2→T0 (`fmd/acquire/tiers.py:1560-1584,1615-1616,1779-1802`, asserted by `test_acquire_tiers.py:759-785`; scans go T3, non-scan T1/layout and Devanagari T2 affected); Docling OCR globally disabled (`tiers.py:845-850`), whole-document routing drops scanned pages (`:435-446,1597-1604`); truncated OCR pages quarantined and doc cached clean (`:1429-1433,1474-1512`, `parse_cache.py:755-768`); cache loses guard/review metadata and key omits Devanagari floor + T1/T0 versions (`parse_cache.py:291-323,161-175`, `types.py:93-108`) | Wrong or missing fee/seat/placement data; documents look complete/clean; cache invalidation wrong (`ARCH-11`) | Remove tier downgrade; page-level OCR/T3/review; cache all audit fields and key by every parse input+versions; fixtures for mixed PDF, forced tier failure, cache round-trip |
| **CR-11** | Cap-truncated chunk extraction never resumes (`fmd/extract/pipeline.py:287-296,1066-1090`, `chunking.py:911-913`; SQL selector advertises resume `repositories.py:2603-2638` but pipeline skips incomplete at `1070-1089`); stale claims survive when a new extraction stops emitting a predicate (`repositories.py:3270-3308`, `pipeline.py:1125-1140`); verify backfill intake 500 vs 10k cap (`cli.py:364-366,1724-1729`, `verify/runner.py:25-27`, `repositories.py:3102`; inline verify exists) | Long reports lose their tail permanently; fixed fields keep old wrong values; backfill queue stays unverified (`ARCH-13`) | Resume on failed/truncated/incomplete; retire all prior snapshot claims on full re-extraction; derive queue limit and drain; cap/backlog acceptance fixtures |
| **CR-12** | Append-only not enforced: entity merge updates `claims.entity_id` (`fmd/db/repositories.py:1383`); verification overwrites status (`:3061-3092`); docstring claiming unique UPDATE is false (`:3242`); no DB trigger; scope history overwritten (`:3825-3886`); score+insight separate transactions, no unique key (`fmd/score/persist.py:28-52`, `0001_init.sql:206-224`) | Attribution and verification history is silently mutable; score may publish without explanation (`ARCH-14`) | Trigger/revoke; verification/attribution history tables; single transaction/unique key; tests attempt mutation and expect failure |
| **CR-13** | Plan retry exhaustion calls `record_failure` but never parks (`fmd/plan/plan.py:637-647,681-688`), and exhausted rows are excluded (`repositories.py:2119-2131`); generic acquire failures never enter retry ledger (`fmd/orchestrate/acquire.py:497-518`) | Documents vanish with no review; poison documents re-selected forever (`ARCH-17`, `ARCH-19`) | Shared settlement: enqueue retry, park to needs_review on exhaustion; all conversion failures go through it; tests fault each path |
| **CR-14** | Ranking/exclusions truncate inventory and report partial totals as complete: default 100/200 (`fmd/api.py:484-490`), web never sends limit/paginates (`apps/web/lib/api.ts:481-488`, `shortlist/page.tsx:17`), `total = len(rows)` (`api.py:822`); default 500 scores, evidence capped at 200 (`apps/web/app/programmes/[id]/page.tsx:45`), score offset always 0; caps in acquire/extract/batched/plan/ingest (`fmd/orchestrate/acquire.py:161-163`, `extract.py:241-246`, `batched.py:712-718`, `plan.py:190,368`, `ingest.py:50`, `cli.py:634`) | With the brief's ≥150-programme target, at least a third of a valid inventory can silently vanish; good colleges invisible; totals lie (`ARCH-21`, upgraded) | Persisted scores + SQL pagination/true totals; remove Python-default caps or report remaining; tests >500 programmes/claims and >limit inventory |
| **CR-15** | Planner abstentions (`plan_state='abstained'`) with family+entity are still extracted because the queue selects everything except `needs_review` (`fmd/plan/planner.py:380-425` vs `repositories.py:2803`); MLT vocabulary hardcoded (`plan/gates.py:242-268`); relevance gate can drop documents | Bad/unscoped documents can enter the shortlist; if the predicate is fixed, the MLT gate withholds good documents (MLT deeper/in images) (`ARCH-17`) | Single extractability predicate (`linked`) + park; MLT/relevance becomes a post-extraction label, never a drop; vocabulary in config; every `PlanState` tested |

---

## 2. Correctness and data bugs (major / minor)

### API and CLI

- **CR-16 [major] Human review cannot correct a value** — `fmd/api.py:1928-1943` copies the
  old value/unit; only the quote changes; `tests/test_review_api.py:419-425` locks it.
  Fix: validated corrective claim that can change value/unit and supersedes. Test: correct
  a mis-extracted fee and see it in evidence/ranking.
- **CR-17 [major] API mixes claim status/method and misstates its envelope** — all claims
  returned together (`api.py:426-439,460-472`); detail envelope versions come from current
  config rather than the stored score row (`api.py:432-443`), `/api/exams` and GET filters
  omit `claims_hash`; `/api/rankings` claims hash/weights are correct (`api.py:819-825`).
  Fix: drive envelopes from the payload's stored row; partition; fewer envelope omissions.
- **CR-18 [major] `/api/compare` uses an empty profile and no cost model**
  (`api.py:1129-1133`), so comparison numbers disagree with the ranking. Fix: same
  profile/cost scoring path; parity test.
- **CR-19 [major] `/api/exams` reports DB failure as "no window extracted"**
  (`api.py:1340-1343`; message `:1210`) and duplicates filter logic (`:1207`). Fix: 503 on
  DB outage; share one window evaluator with filters.
- **CR-20 [major] `/api/scoring/rerun` ignores the brief's weights-version input, scores
  all claims with an empty profile/cost, caps at 500 and stores results the detail page
  shows** (`api.py:2148-2193`). Fix: same path as ranking + explicit version; parity test
  and >500 coverage.
- **CR-21 [major] The review console has no source-snapshot viewer** (brief §18.7):
  `apps/web/components/review-console.tsx:118-149` shows only quote/span numbers; no API
  returns extraction text. Fix: admin endpoint + highlighted source text; test
  mis-anchored claim rejection.
- **CR-22 [minor] Request-boundary validation gaps** — arbitrary profile dicts accepted
  without schema validation (`api.py:484-503`); unbounded `ids` in compare
  (`api.py:1096-1102`); `collateral_available` strings like `"false"`/`"no"` treated as
  available (`api.py:642-651`); hardcoded predicate names (`api.py:629,1284`) and
  `method="extracted"` for cost items (`api.py:694-695`). Fix: typed/validated models,
  caps, schema-driven predicates/method.
- **CR-23 [minor] Over-broad DB error handling** — every `psycopg.Error` becomes 503
  `database_unavailable` (`api.py:186-196`), hiding SQL/programming bugs; health swallows
  all exceptions (`:238-239`). Fix: distinguish connection vs SQL errors; log SQL errors.
- **CR-24 [minor] Dead CLI alternatives + stale device help** — `llm ping`/`llm-ping`
  aliases (`cli.py:656,776-779`); `acquire --device auto` help promises CPU
  (`cli.py:207-214`) while code rejects cpu/auto (`acquire/tiers.py:143-156`); duplicate
  `--from-cache`/`--no-acquire` (`cli.py:102-113`). Fix: delete aliases/options, align
  help and docs, CLI test.
- **CR-25 [minor] `/api/scoring/rerun` has no per-programme error isolation and can
  persist partial results** (same area as CR-20). Include in its fix.

### Scoring, filters, cost

- **CR-26 [major] `eligibility` returns PASS on partial evidence** — `filters/impl.py:247-320`
  appends checks only for threshold claims that exist; with any non-empty check and no
  failure/unknown it returns `pass` using `checks[0]`. A programme with only a PCB or
  age claim passes while the aggregate minimum and other criteria are missing;
  `tests/test_filters.py:137-159` never tests an incomplete set. Fix: enumerate required
  criteria from the registry; any unevidenced criterion is `unknown`, never `pass`.
- **CR-27 [major, likely] `cutoff_margin` compares class-12 aggregate % to cutoffs that
  may be percentiles or entrance marks** (`score/sub_scores.py:382-390`;
  `config/predicates.yaml:668-676`), and `_percent_value` multiplies any percent claim
  ≤1 by 100 (`sub_scores.py:305-312`, `score/evidence.py:84-86`). A 0.5% growth or rate
  becomes 50%. Fix: declare scale/type in the predicate rule; a mismatched scale yields
  no component; convert only by registry unit kind.
- **CR-28 [major] `intake_cycles` semantics contradict the filter** — registry defines a
  per-year count (`config/predicates.yaml:769-773`); the filter treats the value as a
  list of years (`filters/impl.py:866-911`), and `test_filters.py:276-287` hand-feeds
  `[2026, 2027]`. Once a producer emits the documented count, every programme fails.
  Fix: one value type/name across registry, producer and filter; contract test.
- **CR-29 [major] Gaming flags and integrity checks operate on obsolete predicate names**
  (`fmd/score/flags.py:50-60,122-123,226-227`), and
  `placement.internship_counted_as_employment` is never read. Tests use legacy names.
  Fix: resolve through the predicate registry; add canonical tests (also ARCH-04).
- **CR-30 [major] Recognition and legacy predicate names in filters** (see CR-04/05).
  This entry tracks the consumer-side test/fixture rewrite.
- **CR-31 [major] Score identity ignores predicate-registry changes** — `weights.yaml`
  version unchanged while predicates changed; `to_score_create` drops
  `predicate_registry_version`; skip check compares only claims/scorer/weights
  (`fmd/orchestrate/score.py:130-137`). Fix: version = scorer + weights + predicate
  registry + claims; test stale-score invalidation.
- **CR-32 [minor] Supersession filtering is applied only to exam windows** —
  `filters/impl.py:451` builds `_live_claims`, while the other filters
  (`:130-134,181-182,215,253-296,350-381,810,874-878,953`) call `.latest()` on claims
  without checking `superseded_by`. A corrected eligibility/fee claim can be overridden
  by the old one in raw/replay paths. Fix: filter live claims at the ClaimIndex/view
  boundary; supersede each filter's deciding claim in a test.
- **CR-33 [minor] Composite/quantile minimums are not enforced** — `score/aggregate.py:172-184`
  publishes a point with one known component despite `min_components_for_composite=2`
  (`config/weights.yaml:19-21`; `test_score_predicates.py:92-108` asserts the point).
  `score/quantiles.py:428-443` fabricates `n=1` when `n` is absent and returns a point
  (`:334-347,244-256`). Fix: withhold the point / return UNKNOWN; never invent n.
- **CR-34 [minor] `_cost_bands` reads the wrong attribute and hardcodes defaults** —
  `score/sub_scores.py:624-636` reads `getattr(cost, "affordability", None)` while the
  snapshot exposes `affordability_gap` (`cost/model.py:318-326,343`), so a configured
  `flag_above` is ignored; `affordability_roi` hardcodes `"dsr25"`/`"affordability_gap"`
  names and a 0.75 confidence (`sub_scores.py:651-693`). Fix: read the config model and
  drive components through registry rules with real claim ids/confidence.
- **CR-35 [minor] Multiple claims for one predicate are discarded; only the newest is
  used** — `score/sub_scores.py:278-293` returns `candidates[-1]` sorted by
  `(observed_at, str(claim_id))` (lexicographic ids: "9" > "10"), and
  `ClaimIndex.latest` (`score/evidence.py:254-261`) returns one claim. Five placement
  reports collapse to one; weaker newer evidence can override corroboration and
  `n_claims`/`n_sources` undercount. Fix: per-component aggregation/conflict rule with
  all supporting claims retained; numeric id ordering.

### Extraction, validation, LLM

- **CR-36 [major] Guards can be satisfied by model-supplied context** (`quote_requires`
  includes context even when `context_unmatched`, `validate.py:3851-3863,2233-2238`;
  verifier aggregate guard `verify/verifier.py:606-623`). Fix: only resolved quote/row
  cells; fixture attacking the guard.
- **CR-37 [major] Prompt injection is undefended** — no instruction hierarchy/escaping in
  `fmd/extract/prompts/__init__.py:115-141`, `verify/verifier.py:244-254`,
  `gapfill/planner.py:30-90`; deferred in `docs/.../14-deferred-items.md:138-146`. Fix:
  treat source text as untrusted data; red-team fixtures; provenance checks.
- **CR-38 [minor → latent blocker if enabled] T3 VLM adjudication is dead and unsafe**
  — never enabled (`extract/pipeline.py:210-211,270-271`); retired `ocr_vlm` default
  (`extract/pdf.py:209-216`); `_apply_adjudications` applies one verdict per predicate
  ignoring the claim key, and accepts `corrected_value` without re-resolving a quote
  (`pipeline.py:1434-1450`). Fix: wire claim-keyed, quote-revalidated adjudication or
  delete the path; add the brief's required VLM audit.
- **CR-39 [minor] Programme classifier swallows every exception as `uncertain` and can
  admit `yes` with unverified evidence** (`fmd/programmes/classifier.py:355-422`). Fix:
  propagate/record exceptions; require evidence for `yes`.
- **CR-40 [minor] Derived NAAC validity date uses the first Standing-Committee header
  document-wide** (`fmd/extract/derive.py:73-84`). Fix: scope to the relevant section.
- **CR-41 [minor] Silent guided-JSON degradation is misreported in the audit log** —
  `fmd/llm/router.py:356-375` switches `guided_json` off and appends a JSON instruction;
  `_audit` (`:441-447`) records the original profile value; `providers.py:209-220`
  acknowledges the degradation. `GeminiProvider.probe` passes an unsupported `timeout`
  keyword to `_probe_get` (`fmd/llm/providers.py:156-163` vs `566-573`), so a live
  Gemini probe raises TypeError. Fix: fail or record the effective/`degraded_json_schema`
  flag and reason; fix the probe signature; tests for both.
- **CR-42 [minor] Chunk prompt-overhead measurement omits `document_kind` metadata** —
  `fmd/extract/pipeline.py:1265-1284` measures `user_message(...)` without
  `document_kind`, while the real call (`:414-419,651-655`) passes it (prompt addition
  `fmd/extract/prompts/__init__.py:129-135`). Windows near the context ceiling can be
  under-sized. Fix: measure the same prompt shape; test boundary crossing.
- **CR-43 [minor/latent] Paid-provider cost/budget is inert for profiles with no
  pricing** (`fmd/config/models.py:536-545`; `config/models.yaml:181-216`;
  `router.py:245-248,387-394`); active default paths are local. Fix: require pricing or
  fail closed; delete paid profiles if v1 does not use them (invariant 10/12).
- **CR-44 [minor] `seats.intake` has no plausibility band** (covered in CR-09).

### Acquire, ingest, fetch, network

- **CR-45 [major] Conflicting supported claims resolved silently by confidence**
  (`fmd/ingest/programmes.py:476-488,662-700`; `_latest` keys on confidence). Fix:
  conflict policy + `needs_review` with both claim ids. (ARCH-16)
- **CR-46 [major] Parse cache key/metadata drift** (covered in CR-10):
  `min_box_confidence_devanagari` omission and T1/T0 library versions; guard/anomaly
  metadata lost on replay. Fix and round-trip tests.
- **CR-47 [major, latent] Firecrawl Local parses PDFs/Office to markdown in the fetch
  layer** (`fmd/fetch/firecrawl_local.py:258-341`, disabled by default via
  `FIRECRAWL_LOCAL_ENABLED` at `:198`, reached only after HTTP tiers block; stored
  `crawl.py:758-798`; treated as T0 text `extract/pdf.py:96-112`). Fix: return raw bytes
  or refuse document content types; use map/search for discovery only.
- **CR-48 [major] Browser tier substitutes accessibility snapshot text for page HTML on
  a 2xx** (`fmd/fetch/mcp_browser.py:489-504`, asserted by
  `test_fetch_mcp_browser.py:471-508`). Fix: honest failure or explicitly non-evidence
  representation.
- **CR-49 [major] Politeness/rate state is not shared or persisted; configured
  `default_rps` ignored** (`fetch/ladder.py:387,404-406`, `adapters/base.py:127`,
  `fetch/politeness.py:119-149`, `config/acquire.yaml:466`); crawl adapters share the
  orchestrator ladder (`orchestrate/orchestrator.py:160-170`), but gapfill/CLI/processes
  have their own. Fix: one store-backed manager using registry rps; concurrency test.
- **CR-50 [minor] Config errors fall back to code defaults** (`net/policy.py:393-404`).
  Fix: fail on invalid config.
- **CR-51 [minor] Legacy heading thresholds duplicate/override registry outline policy**
  (`acquire/canonical.py:457-503`). Fix: single policy source.
- **CR-52 [minor] Ingest silently inherits built-in programme vocabulary and guesses
  inventory `list_key`** (`ingest/programmes.py:51-141`, `ingest/inventory.py:150-158`).
  Fix: registry-driven mapping; fail/report unknown keys.
- **CR-53 [minor] Table header association is quadratic** (`acquire/tables.py:113-204`).
  Fix: linear association; medium-size table fixture.
- **CR-54 [minor] Unbounded HTTP response buffering** (`fetch/ladder.py:222-247,299-338`)
  and **robots stored per domain, fetched outside politeness, per-origin collision**
  (`fetch/robots.py:207-267,343-347`). Fix: streaming/max-size; per-origin key; route
  robots fetch through the politeness manager.
- **CR-55 [minor] `fetch.robots`/429 escalation and browser MCP unpinned** — the crawl
  register still lists `fetch/types.py:19` escalating 429, and
  `fetch/mcp_browser.py:72` uses `-y @playwright/mcp@latest`. Fix: pin the browser
  version; retain only block-signal escalation.

### Database, config, versioning, migrations

- **CR-56 [major] `food_topup` configured cost category cannot be stored**
  (`config/cost_rules.yaml:15,26,39` vs `0001_init.sql:307-310`,
  `repositories.py:678-693`; latent because no production cost writer yet). Fix: forward
  migration + pydantic literal from registry; round-trip per category.
- **CR-57 [major] Config loader accepts unknown keys (`extra="allow"`), untyped `phase_b`
  blocks, a second raw scoring loader and many dead keys** (`fmd/config/models.py:18-19,785-792`;
  `plan/planner.py:143-149`; `score/config.py:113-115`; dead keys listed in ARCH-26).
  Fix: strict loader; one scored-config schema; wire or delete keys; test each honoured
  key changes behavior.
- **CR-58 [minor] Duplicate `0017` migrations and duplicate-index `0019`; preflight blind
  to numeric collisions** (`0017_aishe_join_index.sql`, `0017_frontier_document_role.sql`,
  `db/migrations/0019_snapshot_sha_index.sql:10` vs `0001_init.sql:123`,
  `fmd/db/migrations.py:44-60`; `test_plan_db.py:126-150` encodes it). Fix: duplicate
  number rejection; reconcile history.
- **CR-59 [minor] Score and insight set written in separate transactions; no idempotency
  constraint** (`fmd/score/persist.py:28-52`, `0001_init.sql:206-224`). Fix: one
  transaction + unique key. (Also CR-12.)
- **CR-60 [minor] `evidence_with_provenance` drops `fetcher_tier`**
  (`fmd/db/repositories.py:3157-3174`); planner-reason sets duplicated/drifted
  (`repositories.py:30-36,468-476` vs `plan/versioning.py:41-54`). Fix: include field;
  one shared reason definition.

### Orchestration, logs, insights, eval

- **CR-61 [major] `--until-drained` checks the wrong queue/predicate**
  (`fmd/cli.py:3283-3305` vs `orchestrate/extract.py:241-246`, `batched.py:712-718`);
  stops early after prompt/model bumps, loops forever on crawl, ignores other queues.
  Fix: per-stage `remaining` from the same query; require `--max-cycles`.
- **CR-62 [major] Logs-manager metrics lie in edge cases** — zeros on unobserved stages,
  `UNKNOWN→False` (`logs_manager.py:239-272,288-333,365-468,474-542,621-639,1422-1429`),
  failed standalone run counted as ok/zero failures in analysis
  (`logs_manager.py:1521-1598`, `pipeline_insights.py:145-160,407-420`), failure double
  count and missing incident artifacts for OOM/timeout (`logs_manager.py:621-639,1333-1348`,
  `pipeline.py:704-727`), snapshot incidents use `FMD_SNAPSHOT_DIR` only
  (`logs_manager.py:1174-1184`), stderr regex classification (`pipeline.py:53-57,415-434`),
  dry-run writes/tears down (`pipeline.py:553-563,745-757`), honest no-op gates fail
  (`pipeline_gates.py:194-198` vs `config/pipeline.yaml:315-317`), dry/live batch sizing
  diverges (`batched.py:123-152,760-804`). Fix: tri-state UNKNOWN, canonical failure
  record/dedupe/artifacts, store-based snapshot path, structured reason codes, no
  writes on dry-run, per-stage work definitions, shared sizing.
- **CR-63 [major] Chain stage-name mismatch hides not-cached/pages**
  (`batched.py:616-621` vs `config/pipeline.yaml:194-208`, `pipeline.py:571-572`,
  `logs_manager.py:239-272,588-595`). Fix: canonical stage ids from registry. (ARCH-22)
- **CR-64 [major] Verify/gapfill cannot start/stop the GPU server**
  (`config/pipeline.yaml:203-208,213,222`); teardown failure does not fail the run
  (`pipeline.py:460-501,745-757`); duplicate server config
  (`pipeline.yaml:157-160` vs `acquire.yaml:407`); inline verification swallowed
  (`extract.py:669-713`) plus dedicated verify stage. Fix: shared resource wrapper, fail
  on cleanup, one server config, one verification path. (ARCH-22)
- **CR-65 [major] Batched planning scales with the remaining queue, not the batch**
  (`orchestrate/batched.py:1228-1243,975-1025,1248`): reads/T0-parses every uncached
  document per cycle; unknown page counts consume no budget; `shrinkable` counts the
  whole queue; dry run diverges. Fix: bounded probe prefix, memoise, shrink from actual
  planned scope; 10x fixture asserting bounded probes. (ARCH-23)
- **CR-66 [major] Materialisation loads all claims and does quadratic name matching**
  (`repositories.py:3571-3598`, `ingest/materialise.py:427-437`,
  `ingest/programmes.py:482-488,718-739`). Fix: SQL-side grouping/streaming; 100k-claim
  fixture.
- **CR-67 [major] Gap-fill scan/horizon/idempotency** (`gapfill/build.py:115-122`,
  `repositories.py:4517-4549` ignores configured bound; `:4584-4619` blocks retries;
  `gapfill/agent.py:290-325` keyword precheck; commit `7052be8` raised `max_steps` 8→40
  after hitting the cap). Fix: resumable attempt-keyed queue, bound in SQL, positive
  shape match. (ARCH-19)
- **CR-68 [major] Frontier head-of-line starvation and wrong stats**
  (`crawl.py:530-563`, `repositories.py:4767-4795`; yield/budget
  `frontier/queue.py:291-303,401-407`, `repositories.py:4929-4963` vs in-memory
  `queue.py:266-282`; quarantine never revived `queue.py:495,524-537`; no `in_progress`
  reaper; generic cadence unused `seed.py:74`). Fix as ARCH-18; parity + multi-domain
  tests.
- **CR-69 [major] Crawl effective counts include 404/410 and double-count fetched+stored**
  (`orchestrate/ledger.py:32`, `crawl.py:608,778,846`, `orchestrator.py:448`; zero-work
  is only a warning by design; 404 rows expire). Fix: effective = work that can
  produce/preserve usable evidence; test 404-only and one-page runs. (ARCH-18)
- **CR-70 [minor] Timeout clamp and hidden queue caps** (`pipeline_config.py:56-68`,
  `config/pipeline.yaml:34-35`, `acquire.py:181-191`) — latent at medium scale (only
  binds if a batch runs >24 h; configurable). Fix: stall watchdog or queue-scaled cap;
  remove hidden defaults. (ARCH-21)
- **CR-71 [minor] Eval integrity details** — precision ignores extra claims as FP
  (`eval/metrics.py:437-473`); `interval_coverage` hardcoded empty (`eval/run.py:246`);
  product proxy uses synthetic shortlists (`cli.py:1974-1976`); verdict-live audit
  ignores harness failures (`eval/verdict_live.py:1158-1204`). Fix with CR-08.
- **CR-72 [minor] Sources disabled instead of fixing dispatch** — `config/sources.yaml`
  entries disabled (`25cf521`), test `test_adapters_registry.py` pins it, dispatcher lacks
  `financing`/`searxng`/`common_crawl`/`ugc_pdf` (`orchestrate/adapters.py:22-35`); some
  hosts are unreachable/WAF, SearXNG still used by gapfill, Common Crawl has no consumer.
  Fix dispatch to separate crawl adapters from discovery backends; implement/re-enable
  or record blocked status. (ARCH-19)
- **CR-73 [minor] Device-path docs/CLI stale** — `acquire --device auto` help promises CPU
  (`cli.py:207-214`, `config/acquire.yaml:159-164`), `scripts/batch_extract.sh:11` and
  `orchestrate/batched.py:33-35` advertise `--device cpu` while code rejects it. Fix
  help/docs/script consistency. (ARCH-27)

### Web frontend

- **CR-74 [major] Rankings/exclusions truncated with no pagination; totals lie** — see
  CR-14 (`apps/web/lib/api.ts:481-488`, `shortlist/page.tsx:17`, `api.py:484-490,822`).
  Fix: server pagination + true totals; web controls.
- **CR-75 [major] Drill-down evidence capped at 200; claims beyond have no source**
  (`apps/web/app/programmes/[id]/page.tsx:45`, `badges.tsx:59-66`). Fix: paginate evidence;
  merge provenance by claim id.
- **CR-76 [major] No source-snapshot viewer in review console** — CR-21
  (`review-console.tsx:118-149`). Fix as CR-21.
- **CR-77 [major] Web cannot supply income / profile fields ignored** — CR-07
  (`profile-form.tsx:528-587`, `types.ts:60-64`, `api.py:592-615,742`). Fix as CR-07.
- **CR-78 [minor] Red-flag/claim-integrity section is a hardcoded empty state**
  (`apps/web/app/programmes/[id]/page.tsx:271-287`) even when scoring produces flags.
  Fix: render flags with claim citations.
- **CR-79 [minor] `user_provided` claims are dropped by evidence tabs**
  (`components/evidence-tabs.tsx:78-81`, method schema includes it
  `lib/types.ts:170`). Fix: render/flag all methods; test every method appears.
- **CR-80 [minor] Weak UI honesty gate** — `routes-contract.test.tsx:28-35` and
  `acceptance.py:323-345` scan HTML for NaN/undefined/infinities and one decimal regex;
  cannot detect a misleading 0% or missing UNKNOWN/method labels; acceptance
  `unknown_render_failures` only checks point 0/50 with a marker
  (`acceptance.py:101-128`). Fix: semantic UI checks against real API responses.
- **CR-81 [minor] Web contract drift** — Zod types are hand-mirrored from the API;
  `types-contract.test.ts` hand-builds payloads; changing the API would not be caught.
  Fix: generate/validate from the FastAPI schema in CI.
### Ops, scripts, infra

- **CR-83 [major] `make test` is not the offline full suite** — `Makefile:88-90` runs
  `uv sync --all-extras` (network) then pytest with no `DATABASE_URL`;
  `tests/conftest.py:44-56` silently skips Postgres tests (394 refs across 23 files);
  CI runs them with Postgres. Fix: ephemeral Postgres target, `--no-sync`, no silent
  skips; split unit vs DB targets.
- **CR-84 [major] Acceptance uses a profile the web cannot produce** — CR-07
  (`scripts/acceptance.sh:513-517`). Fix: generate acceptance profile from the shared
  schema.
- **CR-85 [minor] Hardcoded developer model path** in compose/scripts
  (`infra/docker-compose.yml:9,102,152,154`, `scripts/serve_ocr.sh:70`,
  `scripts/fetch_model.sh:89` default `/home/archit-gore/models`). Fix: `${HOME}` or
  required env.
- **CR-86 [minor] `run_logged.sh` emits START/HEARTBEAT/END + status but no final free
  GPU report** (`scripts/run_logged.sh`; AGENTS.md long-run protocol). Fix: print free
  VRAM at END when nvidia-smi exists; test.
- **CR-87 [minor] Acceptance/eval not wired into CI/Makefile** (`Makefile:81`,
  `.github/workflows/test.yml` does not run `scripts/acceptance.sh`; the audit found no
  CI gate for eval/acceptance beyond tests). Fix: add outcome gates to CI.

---

## 3. Test-suite audit (the suite protects the patches)

The suite is broad (172 pytest files, ~60k lines; 45 vitest tests) and some tests are
genuinely good (span resolution, ONNX provider proof, atomic cache, parse fixtures). But
a significant set **asserts the workaround**, which is why the loop stayed green. The
most dangerous examples, with the requirement test to write instead:

| Test / assertion | Pins | Requirement to assert instead |
|---|---|---|
| `tests/test_logs_manager.py:133-136` (`findings["unknown"] is False`, zeros on bare run) | UNKNOWN→False; missing stage→0 | Unobserved stage → UNKNOWN tri-state; a failed/missing stage never reads clean |
| `tests/test_acquire_tiers.py:759-785` (T1/T2 failure → T0) | Automatic tier downgrade | Tier failure fails the doc / routes T3+review; no T0 substitution |
| `tests/test_er_blocking.py:53-74` (deterministic fallback; skip if splink installed) | `auto` fallback | Pinned backend; missing dependency fails the run |
| `tests/test_verify.py:1106-1112` (asserts raised cap) | Cap value | Backlog is drained / queue limit derived from policy |
| `tests/test_plan_db.py:126-150` (orders duplicate `0017_*`) | Duplicate migration numbers | Duplicate numbers rejected by discovery/preflight |
| `tests/test_db.py:442-443` (unweighted yield) | Postgres/in-memory divergence | Weighted yield parity between SQL and in-memory; page-weighted budget |
| `tests/test_cost.py:103` (`food_topup` in config only) | Config-only category | Round-trip cost item through DB and API |
| `tests/test_eval_run.py:18-37` (5 entries, f1 1.0, 4 provenance numbers) | Its own fixture | Non-vacuous real-corpus provenance; extra claims as FP; golden target size |
| `tests/test_review_api.py:419-425` (correction keeps value) | Value can't be fixed | Correction changes value/unit and supersedes |
| `tests/test_fetch_mcp_browser.py:471-508` (snapshot text accepted) | Silent HTML substitution | Missing HTML is an honest failure/non-evidence representation |
| `test_orchestrate*` tests monkeypatching `_pending_extractable`, synthesised event fields | The seam, not drain semantics | Same queue predicate as live; failed standalone analysed end-to-end |
| `apps/web/__tests__/profile-panels.test.tsx:224-228,256` (`living:"hostel"`, UNKNOWN income) | Hardcoded hostel / impossible input | Profile-specified living; web-shaped point income changes affordability |
| `apps/web/__tests__/review-console.test.tsx:111-121` ("refuses without note" asserts submit) | Server-rejected action | Submit-without-note is rejected; note required |
| `tests/test_run_logged_heartbeat.py:57-63` (tautological final assertion) | A can't-fail assertion | Status/exit/GPU report verified |
| `tests/fixtures/score/sample_claims.json`, `test_score_subscores.py`, `test_filters.py` | Legacy hand-fed predicates | Producer→consumer end-to-end from extraction; canonical names |
| `tests/test_adapters_registry.py` (all enabled sources have adapters) | Source disabling | Discovery-only sources are skipped by crawl, not disabled in config |
| `apps/web/__tests__/types-contract.test.ts` | Hand-built API payloads | Generated/validated API↔zod contract |

Additional test gaps found:

- **No producer→consumer contract test** for the predicate registry (ARCH-04/06).
- **No end-to-end "reject a claim → shortlist changes" test**, no "unverified claim can
  never score" test, no "in_scope=false never appears" test, no "profile field changes
  output" test.
- **`make test` skips the DB suite** (CR-83); the CI-only DB path means local green
  misses exactly the SQL/data-path regressions this audit found.
- **No medium-scale fixtures:** no >500 programmes, >500 claims per entity, 100k claims,
  400+ pages, multi-domain blocked frontier, multiple OCR engines/pages; all scale
  defects are invisible.
- **Tiny golden set** (5 entries/16 verified rows vs the brief's 120–150 target) makes
  extraction/scoring quality unmeasured; interval coverage is hardcoded empty; panel and
  product streams are synthetic.
- **Acceptance is shape-level and outside CI:** accepts absent/UNKNOWN data, empty DB,
  broken model (SKIP) and unknown versions (CR-08/CR-84).
- **Unit tests mock the paths that matter:** DB paths are skipped without Postgres;
  device paths use mocks/replays; no live-model smoke; no negative-path fault injection
  (DB outage, tier failure, killed server, OOM classification).

---

## 4. Performance and medium-scale risks (ordered by likelihood of biting next)

1. **Batched planning probes the whole remaining queue every cycle** (CR-65,
   `batched.py:1228-1243,975-1025,1248`): O(remaining) store reads/T0 parses per batch;
   unknown-size docs never consume page budget; shrink path can retry the same oversized
   document up to 7 times. Measure probes/store reads per cycle at 10x queue.
2. **Materialisation loads every claim and compares names quadratically** (CR-66):
   memory/time blowup and stale shortlist at 100k claims.
3. **Rankings recompute at request time, per programme N+1 queries, cap 100/500**
   (`api.py:484-490,814-817`): slow and incomplete as inventory grows.
4. **Gap-fill scans all extractions** despite a configured bound (CR-67,
   `repositories.py:4517-4549`); keyset pagination/cursor needed.
5. **Politeness state is per-ladder/in-memory** (CR-49): multiple processes/commands can
   hammer one domain or ignore configured rps; quarantine/backoff not shared.
6. **ER planner reloads candidates/embedder per document and has a CPU
   SentenceTransformer path** (`er/planner.py:362,692-712,753`,
   `er/similarity.py:118-149`): slow/wrong-device once Splink/embeddings are wired.
7. **Unbounded HTTP response buffering** (`fetch/ladder.py:222-247,299-338`) and
   quadratic table header association (`acquire/tables.py:113-204`).
8. **Timeout clamp** (`pipeline_config.py:56-68`) is latent (only if a batch >24 h) but
   will bite medium batches; use a stall watchdog or queue-scaled bound.
9. **Medium-scale tests absent**; add synthetic 10x fixtures for queues, frontier, claims,
   pages, and measure peak memory/wall time in the phase loop.

---

## 5. Security and robustness

- **Prompt injection** (CR-37): untrusted public documents pasted into extraction,
  verification and gap-fill prompts with no instruction hierarchy; treat as v1 risk.
- **Path traversal in golden curation** — `fmd/eval/curator.py:371-380` interpolates
  `--entry-id` into `golden_dir/programmes/{entry_id}.yaml`; only the fixture path is
  checked with `relative_to(root)`; `--entry-id ../../outside` can create/overwrite YAML
  outside the directory. Fix: slug/canonicalise and verify both paths under `golden_dir`;
  test escape attempt.
- **Unbounded `ids` in compare** (`api.py:1096-1102`) and arbitrary profile dicts
  (`api.py:484-503`) let a request trigger unbounded per-id queries; validate/cap at the
  boundary (CR-22).
- **DB error masking** (`api.py:186-196,238-239`) hides SQL/programming failures as 503;
  narrow to connection errors and log the rest (CR-23).
- **Set-Cookie/headers persisted wholesale** in crawl snapshots (`crawl.py:841` stores
  `dict(result.headers)`), a privacy/security concern still open from register R102. Fix:
  allowlist headers for provenance; never store cookies/auth.
- **Unpinned browser MCP `@latest`** (`fetch/mcp_browser.py:72`) — supply-chain and
  reproducibility risk; pin the version.
- **Prompt/evidence injection into gapfill planner** (same as CR-37); the planner's
  keyword precheck can consume requests on any keyword (`gapfill/agent.py:290-325`).
- **Model/LLM provider cost**: paid profiles without pricing have inert budget stop
  (CR-43); hosting keys/cost must fail closed.
- **Secrets/artifacts in working tree**: staged Playwright logs and pipeline raw logs
  may contain URLs/untrusted output; no `.env` is tracked (good) but add ignores before
  committing (CR-88).

---

## 6. Hygiene and documentation drift

- **CR-88 [minor] Staged artifact pile / missing ignores** — 48 staged files: 18 audit
  docs, 8 Playwright console/page logs, 25 pipeline-run raw logs, `reports/eval.json`,
  and root `witch main` (52 KB). Add ignores for `packages/pipeline/.playwright-mcp/`,
  `reports/pipeline-runs/`, generated `reports/*.json`, and the typo file; remove the
  stray file. Acceptance: `git status --short` shows only intended changes.
- **CR-89 [minor] Stale decision/register/census docs** — the crawl-stage register still
  lists already-fixed rows (R12/R88/R127/R128/R131/R133) as open and old line anchors;
  `docs/product-development-cycle/decisions/cpu-exceptions.md` anchors are stale and
  omit the OCR-alternative decision; `packages/pipeline/CONTRACT.md:153-154` says review
  is 501/cost GET returns a snapshot, both outdated; reconcile against HEAD and carry
  commit SHAs. (ARCH-27)
- **CR-90 [minor] Eval/acceptance artifacts** — `reports/eval.json` is a tiny fixture
  result; reports directory mixes generated artifacts with reviewed reports. Define
  which are committed; ignore the rest.

---

## 7. Recommended fix order (before the medium-scale loop)

**Wave 1 — stop wrong/hidden data in the current pipeline (highest user impact):**
CR-01/02/03/04/05/06/07/08/09/10/11/12/13/14/15 plus ARCH-02/03/05/07. In practice:
one canonical chain + materialisation + pagination; one publishable-claim accessor;
identity/scope; recognition resolver; producer census + canonical predicates; cost
materialisation or formal defer; profile contract; non-vacuous provenance gate; value-in-
span; remove tier fallbacks/page drops; resume/stale claims; append-only enforcement;
plan settlement; remove caps/totals.

**Wave 2 — make green mean something**: rewrite the patch-pinning tests (§3), add
producer→consumer and invariant tests, make eval/acceptance fail non-zero and run in CI,
run DB tests in `make test` with ephemeral Postgres, expand the golden set, add
medium-scale fixtures.

**Wave 3 — coverage and scale**: exam-window producer; gap-fill cursor/attempts; frontier
state machine/recovery/accounting; discovery wiring; politeness shared manager; bound
batched planning; SQL-side materialisation; persisted scores + SQL ranking; remove
remaining caps/clamps and report `remaining`.

**Wave 4 — invariants/hygiene**: delete OCR/ER/router alternatives after measuring; one
SearXNG resolver/verification path/server config; strict config loader + dead keys;
duplicate migration cleanup; API/frontend contract generation; review snapshot viewer and
correction; docs/register/census reconciliation; repo ignores and staged artifact cleanup.

Each wave should end with `make test` (with DB) + non-vacuous `make eval` + acceptance on
a real corpus; none of the Wave 1 fixes should be considered closed by a unit test that
only asserts the new config value.

## 8. Checked and judged OK / not verified

**Sound (from the code review):** deterministic span-quote core; ONNX provider proof;
Docling/RapidOCR device rejection of cpu/auto; parse-cache atomic object-then-row
lookup; HTML-as-PDF content integrity; robots terminal-status handling; POST refusal;
PDF dedupe text basis; config-driven argv/env allowlist; fail-fast stage process
semantics with process-group TERM/KILL; server stopped around CUDA windows; dry/pytest
gates execute no real stage; score insert-only (aside from the transaction/id issues);
no user-specific logic found; no active paid API path; profile only travels in POST
bodies.

**Not verified statically (measure before acting):** actual DB counts (programmes,
in_scope, claims by status/method, claims per institution, >limit truncation); real
frequencies of T0 fallback / mixed scanned pages / truncated pages / 24-window caps;
value-vs-span mismatch frequency; OCR ground-truth comparison; whether Firecrawl Local
is enabled in deployment; concurrent ladder count; memory/time at 400+ pages / 100k
claims; whether any out-of-tree script writes cost_items/exam_windows/programmes; whether
the live verdict/panel runs exist; whether the acceptance/eval scripts run in an external
CI. No tests, DB or servers were run for this audit.
