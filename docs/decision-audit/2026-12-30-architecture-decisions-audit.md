# Architecture & decisions audit — patchy fixes vs. the user's goal

**Date:** 2026-12-30
**Base:** `94aeadd` (2026-12-13) plus the working tree's 48 staged, uncommitted artifact
files (see §8). No code or config was modified by this audit.
**Audited unit:** the whole product: `packages/pipeline/fmd/**`, `config/**`,
`db/migrations/**`, `apps/web/**`, `scripts/**`, `infra/**`, the test suite, and the
docs that define intent.
**Mode:** read-only static review. No tests, DB queries, model calls, or GPU work were run.
**Method:** eight parallel subsystem audits (orchestration, acquisition/fetch/ingest,
extraction/verify/gapfill/LLM, scoring/filters/ER/adapters, data/config/plan, API/CLI/
eval, web/ops/tests, forensic git+invariant scan), then three adversarial
counter-audits of the highest-impact claims. Counter-audits: **35 claims checked, 0
refuted, 13 corrected/downgraded, 3 upgraded**; corrections are already folded in below.
The audit asks one question, per the user:

> Does this help a user choose the best bachelor's college for them — directly, or by
> making that outcome more correct, more complete, or more trustworthy?

A finding matters only to that extent. Internal elegance that never changes a
recommendation is marked minor.

**Companion docs:**
- [`2026-12-30-code-review-audit.md`](./2026-12-30-code-review-audit.md) — concrete
  bugs/correctness/test findings (`CR-*`).
- [`2026-12-30-skill-improvements.md`](./2026-12-30-skill-improvements.md) — what was
  changed in `.opencode/skills/phase-improvement-loop.md` and why.
- Raw per-subsystem worksheets (scratch, not committed): `tmp/audit-2026-12-30/`.

---

## 1. Verdict

The loop has landed genuine root-cause fixes: proving the actual ONNX execution provider
instead of trusting the requested device, keeping NAAC grades whole, exact-byte cache
aliases, a T0 parse cache, expired-frontier revival, deterministic span anchoring. Those
are not patch-shaped and are recorded in §5.

But **the green small-batch result is not yet evidence that the product serves the user.**
The dominant problem is not one broken algorithm. It is that the decisions that make a
recommendation trustworthy live in one place while the paths that publish, score and rank
do something else. A user following the documented commands today would:

- run a chain that does not materialise programmes (and does not run inventory ingest),
  then get an empty shortlist (`ARCH-01`);
- have that shortlist driven by unverified/rejected claims and legacy predicate spellings
  that the extraction stage never emits (`ARCH-02`, `ARCH-04`);
- have no recognition hard cutoff, no cost/DSR, no exam deadlines, and no affordable-income
  input, so the hard filters and affordability weight mostly cannot fire (`ARCH-05`,
  `ARCH-06`, `ARCH-07`, `ARCH-08`);
- see a "100% provenance" gate that measured 1 replayed fixture and passes vacuously on
  zero claims (`ARCH-09`);
- receive "UNKNOWN" data silently replaced by cheaper representations (tier fallbacks,
  dropped pages, unverified claims) or silently truncated by caps (`ARCH-11`, `ARCH-13`,
  `ARCH-21`);
- be told the run was clean by a quality report that turns missing metrics into `0` and
  `UNKNOWN` into `False` (`ARCH-24`).

**Four failure classes account for almost every finding:**

1. **Disconnected contracts.** A rule (only supported claims publish; a W9 scope guard; a
   predicate vocabulary; a profile field; a stage name; a server config) is enforced in the
   one reader the test exercises and not in the other readers that score, rank, show or
   log. Fixes land in one copy.
2. **Gates that measure fixtures or shape, not outcomes.** Unit tests hand-feed
   predicates; acceptance checks HTTP shape; eval replays five entries; provenance is
   1.0 on zero claims; golden/panel streams are synthetic; tests assert the fallback or
   the cap rather than the requirement.
3. **Failure → cheaper substitute instead of honest failure.** T1/T2 failure becomes T0;
   verification fails silently; model context satisfies guards; exceptions become
   "uncertain"/None; sources are disabled instead of making the dispatcher correct.
4. **Silent truncation and derived-metric drift.** Hardcoded 500/5000/50/100/200 caps,
   offsets that never advance, newest-2000 windows, timeout clamps, `total = len(rows)`,
   and stage-key mismatches hide work while reporting success.

**What must be fixed first (ordered by user impact):**

| # | Fix | Finding |
|---|---|---|
| 1 | One canonical chain that ingests inventory, acquires/parses, extracts, verifies, materialises programmes, and scores — and scores **all** of them, not the first page | ARCH-01, ARCH-21 |
| 2 | One publishable-claim boundary (`supported`, non-modelled, in-scope) used by materialisation, score, filters, API and eval | ARCH-02 |
| 3 | Correct score identity/attribution: programme-scoped claims, correct entity key, scope enforced on every reader | ARCH-03 |
| 4 | Make the registry a real contract: every consumed predicate/input has a producer; no legacy predicate spellings; recognition cutoff consumes institution-level evidence | ARCH-04, ARCH-05 |
| 5 | Wire or explicitly defer cost/affordability and exam windows — and stop advertising them as active | ARCH-06, ARCH-08 |
| 6 | Consume the profile fields the UI collects, or remove them; resolve the income-band vs point contract | ARCH-07 |
| 7 | Make the provenance/eval/acceptance/test gates non-vacuous on real corpus data, and fail when not met | ARCH-09, ARCH-25 |
| 8 | Enforce evidence integrity at the value/span, guard-context, append-only and review layers | ARCH-10, ARCH-12, ARCH-14, ARCH-15 |
| 9 | Delete the acquisition fallbacks and page-loss paths; every page is converted or explicitly T3/review, never silently T0/dropped | ARCH-11 |
| 10 | Fix resume/truncation and stale-claim handling; remove hardcoded caps and the wrong drain predicate | ARCH-13, ARCH-21 |
| 11 | Fix plan/frontier loss transitions (retry exhaustion, quarantine, cadence, yield accounting, head-of-line) | ARCH-17, ARCH-18 |
| 12 | Delete remaining fallbacks/alternatives and config drift; make observability and tests tell the truth | ARCH-20, ARCH-24, ARCH-25, ARCH-26 |

---

## 2. Method, scope and confidence

Each subsystem auditor read its source, the relevant registry files, the relevant brief /
runbook sections, targeted tests and recent commit diffs. They were asked for evidence
(`path:line`, commits), to separate proven from inferred, and to rank by user impact.
A counter-auditor then verified the blockers and top majors across reports.

- **"Proven"** means found in the code/doc with the cited evidence and the stated reasoning
  holds statically. It does not mean a test executed it.
- **"Likely"** means the mechanism is clear but a runtime condition could change the
  frequency or impact.
- **Severity** is user-impact based:
  - **blocker** — a user following the product's own commands can get no, wrong,
    misleading, or materially incomplete recommendation, or false confidence in it;
  - **major** — concrete user harm on real data or at the next scale, or a defect that
    makes blockers invisible;
  - **minor** — indirect, latent, or operator-only harm.

Corrections from the counter-audits are applied; the most important ones are recorded in
the finding notes (e.g. the verify 500 cap affects the backfill queue because inline
verification exists; the scanned-page downgrade goes to T3, not T0; ER fallbacks are
recorded in logs rather than fully silent; the rankings 500 fires only when an
out-of-scope row falls within the fetched page).

**Not established by this audit (needs measurement against the real DB/artifacts):** how
many real documents currently hit the 24-window cap or the T0 fallback; how many
`abstained` documents are actually extractable; claim counts by verification status;
delivered OCR comparison results; real frontier blocked-head statistics; memory and wall
time of materialisation at 400+ pages / 100k claims; whether cost/quantile code has an
out-of-tree caller. These are listed in §7 and are the first measurements for the fixing
round.

---

## 3. Systemic decision patterns (the "patchy fix" signature)

**P1 — Gates inspect shape/fixtures, not outcomes.** Acceptance checks HTTP 200 + keys;
eval replays fixtures; provenance returns 1.0 on zero claims; product/verdict streams set
`ok: true`; panel/curation use synthetic data; tests assert the patched configuration.
(A meta-pattern: it makes every other defect invisible.)

**P2 — One invariant, many readers.** "Only supported, non-modelled claims publish" is
enforced in materialisation only; scoring, filters, API evidence and eval each re-read
`claims` differently. "In-scope" is enforced by `ScoreProgramme` only for attribute
objects; dict callers bypass it. "A stage owns the GPU server" is true for acquire/extract
but not verify/gapfill. Every consumer is a new chance to forget the rule.

**P3 — Producerless contracts.** 43/101 registry predicates lack extraction field specs
and ~42 have no producer anywhere; several pure modules (quantiles, insights, splink path,
discovery, exam-window writer) have passing unit tests and no production call site;
profile fields are collected by the UI with zero consumers; many config keys are read by
nobody. Tests hand-feed what production never produces.

**P4 — Failure becomes a cheaper representation.** T1/T2 unavailability → flat T0 text;
scanned pages → dropped; truncated OCR pages → quarantined and the doc cached as clean;
verifier errors → extraction continues; `except Exception` → "uncertain"/None/cache miss;
DB outage → "no exam window extracted"; a missing adapter → disable the source. Each
converts an explicit failure into plausible-looking missing/wrong data.

**P5 — Silent caps and truncation.** 500 (score, verify backfill, claim lists, rerun),
5000/50 (plan/ingest), 100/200 (rankings/exclusions API), 200 (web evidence), 2000
(gap-fill horizon), 24 (chunk windows), 8→40 (gapfill steps), a 24 h timeout clamp, and
`total = len(rows)`. Small-batch runs never see the edge; medium-scale runs silently lose
the tail of the corpus and the UI reports it as complete.

**P6 — Two definitions of one state.** In-memory vs Postgres crawl stats; Python vs SQL
planner-reason sets; `extract` vs `extract_batched` stage ids; inline verify vs verify
stage; two SearXNG resolvers; two server-script configs; legacy vs namespaced predicates;
config defaults duplicated in constructors and the loader; migration 0017 twice. The tests
exercise the convenient copy.

**P7 — Exclusion to avoid UNKNOWN/compute.** Pre-extraction MLT/relevance gates were
added because "a no-MLT document spends extraction on UNKNOWNs". AGENTS.md is explicit:
never exclude a document to save compute; fix the QA stage that produces the UNKNOWN. The
current implementation is inconsistent — the planner marks abstained rows but they are
still extracted (ARCH-17); once that bug is fixed, these gates would start withholding
real documents unless redesigned.

**P8 — Alternatives kept "for now".** Three OCR engines with a provisional default;
ER `auto` backend, fallback adjudication purpose and silent embedding deactivation;
router fallback machinery retained with `fallbacks: []`; duplicate resolvers/paths. These
are invariant-11/12 violations and each is a branch where behaviour and stats diverge.

---

## 4. Findings

### A. The product path is not connected

#### ARCH-01 — The one-command path does not assemble a shortlist — **blocker, proven**
**Evidence:** `config/pipeline.yaml:267-268` — `e2e` is
`[crawl, plan, acquire, extract, gapfill, verify, score]`; `e2e-full` adds `programmes`
(and reports) but neither chain contains `ingest`. The worker runs `ingest`
(`fmd/orchestrate/orchestrator.py:1087-1105`) but not `programmes`. The score stage reads
the programmes table (`fmd/orchestrate/score.py:79`), and `fmd score` exits 0 with zero
programmes. The score stage itself always uses `offset=0` and a default limit
(`fmd/orchestrate/score.py:79`, `fmd/cli.py:634`).
**User impact:** a user who follows the documented path gets `programmes=0` → empty
`/api/rankings`, or only the first N programmes ever scored; the best college beyond the
cap is invisible while the run looks green.
**Root cause:** the chain is a hand-maintained list of optional stages, not a derivation
of the product's required path; pagination is left to callers.
**Fix + acceptance:** one canonical chain (and worker) containing ingest → plan →
acquire → extract → verify → gapfill → programmes materialisation → score, with the stage
list driving both; score consumes a work queue until exhaustion (see ARCH-21). Acceptance:
fresh DB + the one documented command → `programmes > 0`, rankings non-empty, scored count
== in-scope programme count. Fixture: 3 programmes across 301 rows must all be considered.

#### ARCH-02 — The publishable-claim boundary is enforced in one place only — **blocker, proven**
**Evidence:** materialisation selects supported, non-modelled claims
(`fmd/db/repositories.py:3571-3595`); scoring loads all claims for the entity
(`fmd/orchestrate/score.py:90`), the API loads all claims for evidence/ranking
(`fmd/api.py:426,776-777`), and `list_for_entity` filters only entity/superseded
(`fmd/db/repositories.py:3176-3200`); `fmd/score` has no status filter. The API also
mixes modelled claims into the evidence response (`fmd/api.py:426-439,460-472`) while
brief §6 requires a separate modelled array.
**User impact:** rejecting a claim does not change the shortlist; unverified and
rejected claims change sub-scores, hard filters and the displayed evidence; modelled
numbers are shown beside quoted facts with no reliable separation.
**Root cause:** a read-time invariant re-implemented by every consumer instead of a
single publishable-claim accessor (or DB view) with status semantics.
**Fix + acceptance:** define one publishable-claim contract (`verification_status =
'supported'`, `method != 'modelled'`, not superseded, entity/programme-scoped) in the data
layer; make score, filters, materialisation, API, eval and materialisation all use it;
partition the API response into extracted/verified vs modelled. Acceptance: a claim
rejected in review changes at least one hard-filter outcome or score deterministically;
an unverified/modelled claim cannot appear in a ranked score input.

#### ARCH-03 — Score attribution and scope use inconsistent identities — **blocker, proven**
**Evidence:** the score stage reads institution-wide claims
(`fmd/orchestrate/score.py:88` `claims.list_for_entity(programme.institution_id)`), calls
`score_programme(programme.id, ...)` and persists with `scores.entity_id` while reads
look up by `institution_id` (`fmd/api.py:431-432,742`; `fmd/orchestrate/score.py:130`;
schema `db/migrations/0001_init.sql:206-209`). Every programme at a college receives the
same mixed institution claims; the skip check compares the wrong key. The W9 scope guard
uses `getattr` on dicts (`fmd/score/__init__.py:164-170`) so dict callers bypass it; the
API lists `in_scope=false` rows in `/api/programmes` (`fmd/api.py:550-553,772-773`) and
crashes `/api/rankings`/`/api/scoring/rerun` when such a row is in the fetched page
(`fmd/api.py:811-817,2168-2178`; compare `fmd/api.py:1129-1133`).
**User impact:** one programme's outcome/cost evidence can be attributed to another at
the same college, the stored score can be attached to the wrong entity, out-of-scope
programmes can be ranked or crash the ranking endpoint.
**Root cause:** no single identity model for "claim belongs to programme/institution" /
"score is stored for programme X and read for programme X"; scope enforced by one
attribute-only guard.
**Fix + acceptance:** decide the attribution key once (programme-scoped claims or an
explicit programme→institution evidence resolution), make score/read/API use it, filter
`in_scope=true` at the repository boundary for user-facing reads, isolate per-programme
errors in ranking. Acceptance: two programmes at one institution with different seat/
fee claims produce different scores; a mixed-identity test fails on the old code; an
out-of-scope row never appears in a user list/ranking and never 500s the endpoint.

#### ARCH-04 — The scoring/filter predicate vocabulary has no producers and is read under legacy names — **blocker, proven**
**Evidence:** static census: 43 of 101 registry predicates lack an extraction `FieldSpec`
and ~42 have no producer anywhere (`config/predicates.yaml`, `fmd/extract/schemas/*`,
`fmd/filters/impl.py:433-984`). Six of the eight hard filters and most sub-scores cannot
be fed by real extraction. Worse, filters/flags read bare legacy spellings (`recognition_status`,
`placement_rate`, `median_salary`, `internship_hours`, `seats`, `naac_grade`, …:
`fmd/score/evidence.py:29-52`, `fmd/filters/impl.py:209-241,425-430,571,810`,
`fmd/score/flags.py:50-60,122-123,226-227`) while extraction emits namespaced predicates
(`exam.*`, `placement.*`, `accreditation.*`). Gaming flags and
`placement.internship_counted_as_employment` are therefore inert. Tests hand-feed the
legacy spellings (`tests/fixtures/score/sample_claims.json`, `test_score_*`, `test_filters`).
**User impact:** eligibility, language, exam registration, travel, intake, budget,
recognition, gaming/internship protections and most sub-scores cannot fire on real data;
the score defaults to UNKNOWN and the UI treats UNKNOWN as "all clear" for several rules
(`unknown_blocks_ranking: false`, `config/weights.yaml:78`).
**Root cause:** registry-driven vocabulary was added to extraction and predicates but the
consumers were never migrated/tested against the producer; no producer→consumer census
is a test.
**Fix + acceptance:** produce a producer/consumer matrix for every predicate the
product consumes (filters, sub-scores, flags, insights, API). Add missing producers
(derived/materialised claims with spans) or explicitly mark a rule unimplemented and
remove it from the UI/acceptance claims. Migrate all consumers to canonical
registry names via the registry (no string literals). Add a loader/contract test: every
consumed predicate must have a producer or be declared unimplemented; every emitted
predicate must be mapped or reported as `unknown_predicates`. Acceptance: a fixture
extracted from a real placement/fee document drives at least one hard filter and the
affordability/outcomes components without hand-fed claims.

#### ARCH-05 — The recognition hard cutoff cannot consume the evidence that exists — **blocker, proven (upgraded)**
**Evidence:** the hard filter reads programme/legacy recognition
(`fmd/filters/impl.py:209-241`), while NAAC/UGC/state-council recognition is deliberately
rerouted to the institution-level predicate `accreditation.institution_recognition_status`
(`fmd/extract/accreditation.py:60-75`, `fmd/extract/validate.py:3345-3393`) and has no
consumer. `unknown_blocks_ranking: false` (`config/weights.yaml:78`) leaves unrecognised
programmes rankable. `fmd/ingest/programmes.py:70` maps only
`accreditation.recognition_status`.
**User impact:** the brief's hard cutoff ("unrecognised institute ⇒ excluded regardless
of score") is effectively inert for institution-level evidence; a user can rely on a
degree the system could not recognise. This was upgraded from major by the counter-audit.
**Root cause:** the recognition chain (institution → affiliation → council) was modelled
as a programme field while the evidence is captured at institution level; no resolver
feeds the cutoff.
**Fix + acceptance:** implement a recognition-chain resolver that reads institution-level
UGC/NAAC/council evidence (with the deciding claim and span), resolves programme
affiliation, and returns pass/fail/unknown with a reason. Decide the product rule for
unresolved chains (unknown must block or be explicitly labelled, never silently pass).
Acceptance: a fixture with a recognised institution + unrecognised programme fails the
cutoff with the deciding claim; a fixture with no recognition evidence yields unknown and
the documented behaviour.

#### ARCH-06 — Cost, DSR and quantile machinery is written but never wired or storable — **blocker, proven**
**Evidence:** `cost_items` has no production writer (only repository/API reads; API
returns `None` at `fmd/api.py:684`); `fmd/score/quantiles.py` is exported and tested but
never called; no stage derives `tcoa`, `p25_first_year_salary`, `dsr25` or
`affordability_gap`; the affordability sub-score needs hand-made claims and hardcodes
`0.75` confidence (`fmd/score/sub_scores.py:651-710`); cost items returned by the API
hardcode `method="extracted"` and confidence `1.0` (`fmd/api.py:694-695`); the configured
`food_topup` category cannot be stored (`config/cost_rules.yaml:15,26,39` vs
`db/migrations/0001_init.sql:307-310`, `fmd/db/repositories.py:678-693`).
**User impact:** no TCOA, living scenarios, budgeting, DSR25 or affordability — a
mandated 20%-weight decision dimension and one hard filter are permanently UNKNOWN, and
the hostel TCOA component cannot be persisted/provenanced.
**Root cause:** the cost library was built bottom-up and tested in isolation; the
materialisation bridge (claims → cost items → derived score claims) and the schema
category list were never closed. This also duplicates ARCH-04's producer gap.
**Fix + acceptance:** add a cost/derived-claim materialisation stage with spans and
method (`modelled` where appropriate), write `cost_items` with the registry's full
category set (forward migration), call the quantile estimators, and feed the
affordability/outcomes inputs from produced evidence. Acceptance: a real fee + placement
fixture produces TCOA, DSR25 and affordability with traceable claim ids and a cost
snapshot in the score; 100% of config categories round-trip through the DB.

#### ARCH-07 — The profile contract the UI advertises is not consumed — **blocker, proven**
**Evidence:** the web form collects `regions`, `living_preference`, `risk_appetite` and
`qualitative` (`apps/web/components/profile-form.tsx:550-587`), but grep finds zero
consumers in `fmd`. Ranking hardcodes `living="hostel"` (`fmd/api.py:742`). Qualification:
the cost endpoint computes both scenarios (`fmd/api.py:943`) and the UI renders both
(`apps/web/app/programmes/[id]/profile-panels.tsx:341-349`); the defect is the ranking/
profile contract, not the display. The web cannot supply point income: the schema/form
store only `financing.family_income_band` (`apps/web/lib/types.ts:60-64`,
`apps/web/components/profile-form.tsx:528-539`), while the API refuses to turn a band into
a point (`fmd/api.py:592-615`); `scripts/acceptance.sh:513-517` posts
`financing.annual_family_income`, which the web cannot produce — the only reason
acceptance check 9 passes. The brief §16 itself specifies only the band.
**User impact:** a user who restricts to a state, prefers independent living, or gives
income/risk context gets a shortlist computed for a different person; affordability is
always UNKNOWN for real web users.
**Root cause:** UI fields and acceptance payloads evolved ahead of a defined profile
contract; no test varies each field and observes output.
**Fix + acceptance:** decide each field's semantics: implement it in filters/scoring or
remove it from the UI with an explicit "not used". Resolve the income contract (add an
optional point-income field to brief+web+API, or formally accept UNKNOWN affordability
and stop presenting it as available) and make acceptance post a web-shaped profile.
Acceptance: a test that changes each advertised field changes at least one output, and
the acceptance script builds its profile through the same schema as the web.

#### ARCH-08 — Exam registration windows have no production writer — **major, proven**
**Evidence:** `fmd/seed.py:92-108` seeds `registration_* = NULL` and ignores
`config/exams.yaml:38`; `ExamWindowCreate`/`upsert_window` (`fmd/db/repositories.py:4122`)
has no caller; `/api/exams` reads `exam_windows` (`fmd/api.py:1360`);
`config/exams.yaml:13-23 window_semantics` has zero readers.
**User impact:** the exams screen can never show an open/close deadline or "next action"
even when an exam notification claim was extracted — a core decision fact is withheld.
**Root cause:** schema and API were built, the producer was not; seed silently drops
config data.
**Fix + acceptance:** derive exam windows from verified exam claims (or explicit seed
data where a window is authoritative) into `exam_windows` with observed_at/source claim;
map registration config in seed; consume window semantics from config. Acceptance:
end-to-end fixture exam-notification → `/api/exams` returns the observed window and a
freshness verdict.

### B. Evidence integrity and trust

#### ARCH-09 — The provenance/quality gates are fixture-only and can pass vacuously — **blocker, proven**
**Evidence:** `fmd/eval/run.py:241,244,246` scans replayed golden claims with
`require_snapshot=False`, hardcodes `interval_coverage([])`, and ignores `run.py:308-324`
passing only coverage; `ProvenanceReport.gate_failed` (`fmd/eval/metrics.py:785-793`)
returns coverage 1.0 for zero claims and ignores `vacuous`. `require_snapshot=True` is
used only by a test (`tests/test_eval_metrics.py:200`). `reports/eval.json` reports 5
entries, 1 measured, 4 numbers; the golden set is 5 files and `test_eval_run.py:18-37`
asserts those exact counts and f1=1.0. Precision counts only golden rows, so extra/
hallucinated claims are never false positives (`fmd/eval/metrics.py:437-473`). Eval
streams do not gate: `cli.py:1827-1845` (`--verify-fixtures` exit),
`cli.py:2447-2449` (verdict-live always 0), `fmd/eval/product.py:585` (`ok: True`),
`fmd/eval/verdict_live.py:1158-1204` (ignores harness failures). Acceptance passes on an
empty DB and broken model: `scripts/acceptance.sh:352-359`,
`fmd/acceptance.py:78-86,111-138`.
**User impact:** a broken span, a rejected claim still published, or an empty corpus can
still pass "provenance 1.0" and "acceptance"; quality claims rest on one synthetic
fixture, so the team and user get false confidence.
**Root cause:** gates were written to keep the small fixture green rather than to measure
the real corpus; eval checks shape/fixture rather than outcome; no non-vacuity rule.
**Fix + acceptance:** a real-corpus provenance scan over all published claims requiring
resolvable snapshot URL + fetched_at + sha256; fail on zero/vacuous; count extra claims
as FP; expand the golden set to the brief's target with stratified real documents; make
every eval/acceptance stream return non-zero on its own gate failure and run in CI;
remove the synthetic product/panel/curation substitutes or label them clearly non-quality
evidence. Acceptance: `make eval` on a DB with one broken span exits non-zero; an empty
corpus fails the gate; a clean real corpus passes with counts.

#### ARCH-10 — A claim's value can lie outside its published quote span — **blocker, proven**
**Evidence:** row-scoped numeric values are parsed from `row.value_cell`
(`fmd/extract/validate.py:3213-3227`, cell selection `:1137-1150`) while the claim's
quote/char span remains `match.quote`; `value_quote` is only recorded and never checked
(`:4095-4097`). The documented ≥0.95 fuzzy quote gate was removed
(`:3431-3439`) while brief §9 and doc 10 still require it; `seats.intake` has no
plausibility band (`config/bands.yaml:34-38`) and count parsing takes the first number
(`validate.py:3073-3091`).
**User impact:** a published fee/intake can show a number that is not in its own quote
link — false evidence, violating invariant 3; OCR near-miss quotes become UNKNOWN;
implausible seat values pass.
**Root cause:** the row-level extraction path was added without re-deriving the claim
span/value relationship; the guard tests assert quote existence, not containment.
**Fix + acceptance:** parse the value from the resolved span (or require the value cell
to sit inside `[char_start,char_end]`), validate `value_quote` containment, restore or
remove the fuzzy gate consistently with docs, add plausibility bands sourced from data/
measurement. Acceptance: every published claim's value occurs within its span (property
test over real artifacts); a mismatched row fixture is rejected.

#### ARCH-11 — Acquisition silently substitutes or drops evidence — **blocker, proven**
**Evidence:** tier fallback: `fmd/acquire/tiers.py:1560-1584,1615-1616,1779-1802`
returns flat T0 text when a T1/T2 engine fails (counter-audit correction: scans go T3,
not T0; non-scan T1/layout and Devanagari/legacy T2 are affected; `AcquisitionFailed`
propagates at `:1560-1563,1610-1614`). `tests/test_acquire_tiers.py:759-785` asserts the
fallback. Docling OCR is disabled globally (`tiers.py:845-850 do_ocr=False`, "HOTFIX") and
routing is whole-document (`:435-446`); T1→T2 only when the entire result is empty
(`:1597-1604`), so scanned pages in mixed PDFs are silently dropped. Truncated OCR pages
are quarantined (`:1429-1433,1474-1512`) and the document continues/caches clean
(`fmd/acquire/parse_cache.py:755-768`). The parse cache drops guard/anomaly/review
metadata on serialization (`parse_cache.py:291-323` vs `fmd/acquire/types.py:93-108`,
reconstruct `:376-396`) and its key omits `min_box_confidence_devanagari` and T1/T0
library versions (`:161-175`; T2 engine ids are fingerprinted at `:203-238`).
**User impact:** wrong or missing fee/seat/placement evidence; documents look complete
and cache clean while pages are absent; a config change to the Devanagari floor may not
invalidate stale parses. This is exactly the "good data withheld / bad data kept" harm.
**Root cause:** failures are handled at the filter/downstream stage (drop/quarantine/T0)
instead of fixing page-level routing and failing honestly; cache schema is a hand-kept
allowlist.
**Fix + acceptance:** remove automatic tier downgrades — an unavailable tier yields
failure/T3/review, never T0 or plain-text substitution; page-level image-only detection
with per-page page-range OCR/T3; never cache/drop a truncated page as clean; serialize
all audit fields (bump schema version) and derive the cache key from every parse-shaping
field + engine/library versions. Acceptance: mixed PDF with one scanned page extracts
that page (or marks it T3/review) with page provenance; a forced engine failure fails the
document with reason; cache round-trip preserves/page-loss metadata; each key field
change invalidates a fixture.

#### ARCH-12 — Guards trust model context; prompt injection is undefended; T3 adjudication is dead and unsafe if enabled — **major, proven**
**Evidence:** `quote_requires` includes `extracted.context` even when `context_unmatched`
(`fmd/extract/validate.py:3851-3863`, `:2233-2238`); the verifier's aggregate guard uses
model context (`fmd/verify/verifier.py:606-623`). No prompt has an instruction hierarchy
or delimiter escaping (`fmd/extract/prompts/__init__.py:115-141`,
`fmd/verify/verifier.py:244-254`, `fmd/gapfill/planner.py:30-90`); the injection defense
is deferred (`docs/product-development-cycle/14-deferred-items.md:138-146`). The T3 VLM
adjudication pass is never enabled (`fmd/extract/pipeline.py:210-211,270-271`); its PDF
route defaults to a retired `ocr_vlm` (`fmd/extract/pdf.py:209-216`,
`config/models.yaml:333-336`); if enabled, `_apply_adjudications` ignores the claim key
and applies one verdict to every claim of the predicate, and accepts LLM
`corrected_value` without re-resolving a quote (`pipeline.py:1434-1450`).
**User impact:** a wrong-row/aggregate number can pass the guards because the model's own
context is trusted; a hostile public document can steer extraction/verification; the
mandatory VLM audit is missing, and the latent path could corrupt claims.
**Root cause:** second-pass design split into verifier vs adjudicator; unvalidated model
output treated as evidence context; injection not treated as a v1 threat despite
untrusted source text.
**Fix + acceptance:** guards may use only resolved quote + table-row cells, never
model context; add an instruction hierarchy + delimiters + red-team fixtures; decide
whether T3 adjudication is still required (wire a live profile and make it claim-keyed,
no value channel, re-validate quotes) or delete the path. Acceptance: a fixture whose
context claims an eligible value absent from the quote is rejected; a red-team document
with instructions cannot change schema output/verdict; if T3 exists it matches claims
individually and rejects unvalidated corrections.

#### ARCH-13 — Truncation and stale evidence survive across runs — **blocker, proven**
**Evidence:** cap-truncated chunked extraction: `fmd/extract/pipeline.py:287-296,1066-1090`
treats only `status == "failed"` as resumable (ignores `budget_exhausted`/`incomplete`;
`fmd/extract/chunking.py:911-913`, `config/models.yaml:454-460`); the SQL selector
advertises partial auto-resume (`fmd/db/repositories.py:2603-2638`) but the pipeline skip
ignores it (`pipeline.py:1051-1089`), so a capped document is selected then skipped
repeatedly. Stale claims: `supersede_previous` only retires predicates present in the new
extraction (`repositories.py:3270-3308`; `pipeline.py:1125-1140`), so a field a fixed
prompt stops emitting stays live. Verify backfill intake is 500 while the cap is 10,000
(`fmd/cli.py:364-366,1724-1729`, `fmd/verify/runner.py:25-27`, `repositories.py:3102`,
`config/models.yaml:322-325`); inline verification exists
(`fmd/orchestrate/extract.py:133,247,523`, `fmd/verify/verifier.py:436-440`), so this
affects the backfill queue (ingest claims, inline failures/overflow), not every normal
run (counter-audit correction).
**User impact:** long reports permanently lose their tail; a fixed extraction can keep
old wrong values published; queued unverified claims (ingest/backfill) stay unverified
and excluded from materialisation.
**Root cause:** resume predicates cover one failure mode; supersession is keyed to
predicates present rather than a snapshot-version boundary; queue intake and policy cap
are separate numbers.
**Fix + acceptance:** resume on `failed OR truncated OR incomplete`, reusing completed
windows and processing only uncovered ranges; on a full re-extraction retire all prior
active claims for that snapshot/document with an explicit reason; derive the verify queue
limit from the policy and drain to empty/budget. Acceptance: cap-2 of 4 windows then cap-4
extracts only the 2 new ranges; a prompt change that stops emitting a field retires the
old claim; a 600-claim backfill all gets processed.

#### ARCH-14 — Append-only evidence is convention, not enforcement — **blocker, proven**
**Evidence:** entity merge rewrites `claims.entity_id` in place
(`fmd/db/repositories.py:1383`), contradicting the docstring claiming `supersede` is the
only claim UPDATE (`:3242`); verification overwrites `claims.verification_status`
(`:3061-3092`) and loses the previous verdict; no DB trigger/revoke prevents mutation
(`db/migrations/0001_init.sql`); scope decisions overwrite classifier history
(`repositories.py:3825-3886` vs migration 0010's audit claim); score + insight set are
written in separate transactions with no unique idempotency key
(`fmd/score/persist.py:28-52`; `0001_init.sql:206-224`).
**User impact:** a claim's institution or verification history can change silently, so
provenance/trust claims cannot be audited; a crash can publish a score without its
explanation; duplicate scores are possible.
**Root cause:** append-only was implemented as a repository convention with a few
supersede helpers; schema constraints/audit tables were never added.
**Fix + acceptance:** add append-only enforcement (trigger/revoke on content/identity
columns), a `claim_verifications` history table, append-only entity-attribution events
(or superseding rows), and one transaction + unique key for score+insight. Acceptance:
attempts to UPDATE/DELETE a claim content/identity column fail; a merge preserves old and
new attribution; verification history shows every verdict; a crash between score/insight
leaves no partial publication.

#### ARCH-15 — Human review cannot correct a wrong value, and the API misstates what it shows — **major, proven**
**Evidence:** review "correct" copies the old value/unit and only changes the quote
(`fmd/api.py:1928-1943`; `tests/test_review_api.py:419-425` locks it); the review console
has no source-snapshot viewer with highlighted span (`apps/web/components/review-console.tsx:118-149`);
no API returns extraction text. The API mixes modelled/unverified/extracted claims
(`fmd/api.py:426-439,460-472`); envelope versions/hash: the ranking passes the claims hash
and resolved weights (`api.py:819-825`) and programme detail returns the stored score row
(`api.py:432-443`), but detail's envelope versions come from current config rather than
the stored row, and `/api/exams` + GET filters omit `claims_hash` (counter-audit
correction — downgraded from major to moderate). `/api/compare` scores with an empty
profile (`api.py:1129-1133`); `/api/scoring/rerun` has no weights-version input, scores
all claims, no profile/cost and caps at 500 (`api.py:2148-2193`); `/api/exams` turns a DB
error into "no window extracted" (`api.py:1340-1343`, message `:1210`) and duplicates
filter logic (`:1207`); request parsing accepts arbitrary profile dicts and unbounded
`ids` (`api.py:484-503,1096-1102`).
**User impact:** a mis-extracted number can be human-reviewed and still survive; a
reviewer cannot see the source context; modelled values sit beside quoted facts; compare
disagrees with the shortlist; a DB outage masquerades as "no deadline".
**Root cause:** the correction model only re-spans a quote; the API re-implements readers
instead of sharing publishable-claim/cost/scoring projections.
**Fix + acceptance:** validated corrective claims that can change value/unit and supersede
the old claim; serve extraction text + highlighted span to the review console; partition
claims by method/status in every response and drive envelope fields from the payload's
stored row; compare uses the same profile/cost scoring path; exams returns 503 on DB
failure and shares the window evaluator; validate profile/ids at the boundary (with
ARCH-02/03 fixes). Acceptance: correcting a value changes the published evidence and
score; a reviewer sees the quote in source context; compare numbers equal ranking numbers
for the same profile.

#### ARCH-16 — Conflicting supported claims are resolved silently by confidence — **major, proven**
**Evidence:** `fmd/ingest/programmes.py:476-488,662-700` picks the highest-confidence claim
(`_latest` keys on confidence, ties by larger id) for seats/duration/recognition and sets
no conflict/needs_review flag (other `needs_review` reasons exist — credential default,
ambiguous recognition, similar names, scope).
**User impact:** two supported claims with different seat counts/durations silently pick
one; the user sees a confident wrong value.
**Root cause:** conflict policy was never defined; "latest" is not "best".
**Fix + acceptance:** define a configurable conflict policy (prefer source trust/freshness
or mark `needs_review` with `conflicting_claims:<predicate>` + both claim ids). Acceptance:
a fixture with two different supported values yields needs_review with both citations.

### C. Coverage and lossy transitions

#### ARCH-17 — Planning/extraction queues disagree, and the MLT gate is a no-op or a harmful exclusion — **blocker, proven**
**Evidence:** plan retry exhaustion calls `record_failure` but never
`is_exhausted`/`park_document` (`fmd/plan/plan.py:637-647,681-688`); exhausted rows are
excluded (`repositories.py:2119-2131`) with no park/review — documents disappear. The
planner's `no_mlt_programme` abstention sets family+entity with `plan_state='abstained'`
(`fmd/plan/planner.py:380-425`), while the shared extract queue selects everything except
`needs_review` (`repositories.py:2803`), so abstained rows are still extracted (the
"excluded to save compute" gate is currently a no-op). The earlier relevance gate can
withhold documents (entity None). `DEFAULT_MLT_PROGRAMME_TOKENS` lives in code
(`fmd/plan/gates.py:242-268`) despite config intent; commit `55aed57`'s rationale is
"instead of spending model calls". Counter-audit: fixing the extract predicate makes the
MLT exclusion real — sequence the two fixes together.
**User impact:** documents lost at retry exhaustion; the MLT gate either fails to filter
(wrong data/scope) or, once wired, withholds documents whose MLT signal is deeper or
image-only; both harm coverage. Violates AGENTS.md "never exclude a document to save
compute".
**Root cause:** `plan_state` is enforced inconsistently and gates were designed as
exclusions rather than labels; token vocabulary in code.
**Fix + acceptance:** make `plan_state='linked'` the single extraction predicate (with
crawl-era NULL handled explicitly), park retry-exhausted documents to review, and turn
MLT/relevance into post-extraction labels/deprioritisation, never a drop; move vocabulary
to config. Acceptance: every `PlanState` has a test; an exhausted document appears in
needs_review; a document with MLT only deeper/in an image still gets extracted.

#### ARCH-18 — Frontier lifecycle and crawl accounting lose or mis-measure coverage — **major, proven**
**Evidence:** blocked rows become `quarantined` (`fmd/frontier/queue.py:495`); only
`failed`/`expired` have revival paths (`queue.py:524-537`, `repositories.py:4843,4873`) —
no quarantine revival; `in_progress` has no lease/reaper (`crawl.py:434`, `queue.py:434`).
Generic source cadence is stored (`seed.py:74`) but only `institution_sites` honors it via
`ingest._recrawl_policy` (`ingest.py:624-644`). Postgres yield/budget accounting sums
fractions per row and updates the latest row, not the fetched URL
(`queue.py:291-303,401-407`, `repositories.py:4929-4963`), while the in-memory version
(`queue.py:266-282`) is what tests exercise. Head-of-line: `list_due(utc(), 25)` +
Python gating + `if not progressed: break` (`crawl.py:530-563`) blocks other domains
behind one budget-exhausted/quarantined domain (`repositories.py:4767-4795`). Effective
work counts 404/410 (`orchestrate/ledger.py:32`, `crawl.py:608`) and counts fetched+stored
for one page (`crawl.py:778,846`); the zero-work failure only triggers at `effective == 0`
(`orchestrator.py:448`). Counter-audit: zero-work is a warning by design and 404 rows
expire; the harm is suppressed warning/misleading stats, not corruption.
**User impact:** blocked/crashed/stale URLs never retried; missing/outdated colleges and
evidence; wrong stop-crawl decisions and page budgets; later domains starved.
**Root cause:** two crawl-stat implementations, state transitions without recovery,
domain gating after selection.
**Fix + acceptance:** one frontier state machine with timestamped quarantine/lease and
generic `revive_due` (quarantined, stale `in_progress`, failed, done per source cadence);
push domain budget/quarantine/yield into the SQL claim with `FOR UPDATE SKIP LOCKED`;
one page-weighted stats table/sum in SQL; effective = counters that can produce/preserve
usable evidence (no 404/410, no double count). Acceptance: fault-injection tests for
blocked/crashed rows, a multi-domain starvation test, parity between in-memory and
Postgres accounting, and a 404-only run reporting zero effective work.

#### ARCH-19 — Gap-fill, generic acquire failures and discovery lose good work — **major, proven**
**Evidence:** gap-fill scans only the newest 2,000 extractions
(`fmd/gapfill/build.py:115-122`; `repositories.py:4517-4549` computes `DISTINCT ON` over
all extractions; config claims a bound at `config/gapfill.yaml:35-37`), and
`ON CONFLICT (snapshot,field)` returns an existing consumed/failed row (`repositories.py:4584-4619`),
permanently blocking a field; the keyword precheck can consume the only request on any
keyword (`gapfill/agent.py:290-325`). Generic conversion failures never enter the retry
ledger (`orchestrate/acquire.py:497-518`; only `AcquisitionFailed` at `:466-496`). Discovery:
no callers for `SitemapDiscovery`/`CommonCrawlIndex`; SearXNG is used only by gapfill.
Commit `25cf521` disabled sources without adapters (UGC PDF, AISHE final reports,
financing, SearXNG, Common Crawl) and added a test pinning "every enabled source has an
adapter" (`config/sources.yaml`, `orchestrate/adapters.py:22-35`,
`tests/test_adapters_registry.py`); counter-audit notes some disabled hosts are currently
unreachable/WAF-blocked and SearXNG is still used by gapfill, so user impact varies —
but the dispatch root cause (`orchestrate/crawl.py`) was not fixed.
**User impact:** old UNKNOWN fields never recovered; stuck gap request blocks a field;
poison documents re-selected forever, burning GPU; coverage limited because discovery
sources are off/unwired; financing/inventory evidence missing.
**Root cause:** bounded scans/queues with no resume; retry policy only on one exception;
source dispatch assumed every enabled source is a crawl adapter.
**Fix + acceptance:** cursor/resumable gap queue keyed by attempt/version; only positive
field-shape match triggers precheck; classify retryable vs deterministic acquire failures
and park/fail loudly; fix crawl dispatch to distinguish crawl adapters from discovery
backends; implement or explicitly block missing adapters, then re-enable; wire
sitemap/Common-Crawl/SearXNG discovery with attribution. Acceptance: an old extraction's
UNKNOWN can still be gap-filled; a failed gap request can be retried; a poison document
is parked/reviewed after bounded attempts; enabling a discovery-only source does not
fail crawl.

### D. Automation, scale and truthful observability

#### ARCH-20 — Fallbacks and alternatives still live despite invariants 11 and 12 — **major, proven**
**Evidence:** OCR: `tiers.py:1632` and `1712-1765` auto-switch PP-OCR → Qwen3-VL/T2b on a
self-check ratio; `config/acquire.yaml:5-20,249-253` keeps three engines with a
"provisional until measured" default (gaps G6.3 says the choice awaits a GPU sweep).
ER: `fmd/er/config.py:138` defaults blocking backend to `auto`; `:201` defaults
`fallback_purposes=("adjudicate",)`; `er/blocking.py:258-303` deterministic fallback;
`er/decide.py:211-230` tries fallback profiles; `er/similarity.py:199-224` disables the
embedding backend per run on any exception and returns `None`; a CPU
`SentenceTransformer` path exists alongside the CUDA-only LLM embedder
(`er/similarity.py:118-149`, `er/service.py:124-125`); tests assert/skip the fallback
(`test_er_blocking.py:53-74`). Router still implements a fallback table +
`allow_fallback=True` default while `config/models.yaml:518` sets `fallbacks: []`
(`fmd/llm/router.py:270-284`). Duplicate SearXNG resolver (`cli.py:2216-2229` vs
`gapfill/search.py:50-76`); duplicate verification paths (inline verify + verify stage);
two server-script configs (`pipeline.yaml:157-160` vs `acquire.yaml:407`). Counter-audit:
ER records `used_fallback`/`blocking_fallback` and tiers record `fallback_from`, so not
fully silent — still automatic degradation, and the user cannot tell which engine/model
produced a value.
**User impact:** the same data is read with different quality/provenance depending on a
self-check or exception; institution matching can use a different/missing model; engine
choice remains unmade; maintenance branches multiply.
**Root cause:** unresolved measurement decisions encoded as automatic second paths;
invariants 11/12 were applied to CPU device selection only, not to engine/model
alternatives.
**Fix + acceptance:** measure the OCR comparison via `ocr_validate --ground-truth`, pick
one engine per language/shape, delete the others; pin the ER blocking backend, remove
fallback purposes and per-run embedding deactivation (fail fast or configured mode), use
the CUDA embedder; delete router fallback machinery, the duplicate resolver and one
verification path; single server config. Acceptance: one engine/model in the production
config for each task; a forced primary failure fails the run with a reason; no
`fallback_purposes`/`allow_fallback` code path remains; one resolver test matrix.

#### ARCH-21 — Hidden caps, wrong drain predicate and timeout clamps truncate medium-scale work — **blocker, proven (latent timing on the clamp)**
**Evidence:** Python defaults become silent limits: 500 in acquire/extract/batched
(`orchestrate/acquire.py:161-163`, `extract.py:241-246`, `batched.py:712-718`) and
`score.py:62`/`cli.py:634`; 5000 plan (`plan.py:190,368`); 50 ingest
(`ingest.py:50,221`); claim lists default 500 (`repositories.py:3181`), rerun 500
(`api.py:2164`), exam mapping 1000 (`api.py:1282`); user-facing APIs default 100/200
(`api.py:484-490`) and the web never paginates (`apps/web/lib/api.ts:481-488`,
`shortlist/page.tsx:17`, evidence request 200 at `app/programmes/[id]/page.tsx:45`).
`total = len(rows)` is reported (`api.py:822`), so a page count looks like the inventory.
`--until-drained` hardcodes `DEFAULT_TOOL_VERSION` and calls `list_extractable` without
the prompt/model filters the real queue uses (`cli.py:3283-3305` vs
`orchestrate/extract.py:241-246`, `batched.py:712-718`); it ignores frontier/gapfill/
verify/score queues and can loop forever on crawl. Timeout clamp: per-item timeout is
clamped to `timeout_max_s: 86400` (`pipeline_config.py:56-68`,
`config/pipeline.yaml:34-35`) while acquire allows 1800 s/item (`:185-191`), so a batch
>~46 items can be killed; the counter-audit notes this only binds if a batch actually
runs >24 h and the ceiling is configurable, so treat it as a medium-scale risk to
measure, not a daily failure.
**User impact:** at medium scale the best college/claims beyond the first page vanish
silently; totals lie; drain stops before stale-prompt/model work or loops forever;
long batches are killed and lose uncached work.
**Root cause:** development limits as constructor defaults; two implementations of the
queue predicate; no "remaining" contract.
**Fix + acceptance:** remove numeric defaults from code; paginate scoring/ranking/claim
reads from persisted scores or a work cursor; report true totals and `remaining`; drain
uses each stage's own queue predicate and requires `--max-cycles` for non-extract chains;
use a progress/stall watchdog (or size the timeout from item × queue) instead of a fixed
wall clamp. Acceptance: >500 programmes and >500 claims are all scored/listed with
correct totals; a prompt-version bump is drained; a crawl chain cannot loop forever; a
medium batch never hits an unexplained timeout.

#### ARCH-22 — The one-command GPU lifecycle is not autonomous for every phase — **major, proven**
**Evidence:** verify/gapfill have no `serve_local`/`ResourcePhaseManager`
(`config/pipeline.yaml:203-208,213,222`); standalone phase runs fail or need a
hand-started server, and chains not starting with extract are unrunnable. Verify is also
inline in extract (`orchestrate/extract.py:133,247,523`) and as a stage, with
`_get_verifier` swallowing errors (`:669-713`, counter-audit: the dedicated stage
recovers in `e2e`, so the harm is standalone extract/score or >500 claims). Teardown
failure is recorded but not propagated (`orchestrate/pipeline.py:460-501,745-757`);
duplicate server configs (`pipeline.yaml:157-160`, `acquire.yaml:407`). Stage identity
by string literal: batched summary says `extract_batched` (`batched.py:616-621`) while
the chain stage id is `extract` (`config/pipeline.yaml:194-208`); raw keys use filenames
(`pipeline.py:571-572`); `_aggregate_not_cached` reads only `acquire`/`extract_batched`
(`logs_manager.py:239-272`) and pages prefer `acquire` (`:588-595`), so the main chain
can report zero not-cached and wrong throughput while uncached conversions happen.
**User impact:** operator must orchestrate by hand (violates the pipeline-autonomy
rule); exit 0 can leave the GPU occupied; the loop's quality stats miss the chain's real
cache/throughput failures.
**Root cause:** server lifecycle tied to specific stages instead of a shared resource
wrapper; stage names hand-maintained; teardown best-effort.
**Fix + acceptance:** shared `ResourcePhaseManager` wrapper for every GPU/LLM stage;
teardown failure fails the run; one canonical stage id emitted to summary/events/DB and
aggregators iterate the registry stage list; one server-script config. Acceptance: after
`serve_local.sh stop`, each phase command and chain starts, runs, and cleans up; a forced
stop failure returns non-zero; a chain run reports the same not-cached/pages counts as
the equivalent standalone runs.

#### ARCH-23 — Medium-scale hot spots are hidden by small fixtures — **major, proven**
**Evidence:** batched planning appends every cache-missing doc to `to_convert` (unknown
page counts consume no budget), then reads and T0-parses every one before the window;
`shrinkable` counts the whole queue (`fmd/orchestrate/batched.py:1228-1243,975-1025,1248`;
dry-run sizing diverges `:123-152,760-804`). Materialisation loads every claim into
memory and does quadratic name comparison (`repositories.py:3571-3598`,
`fmd/ingest/materialise.py:427-437`, `fmd/ingest/programmes.py:482-488,718-739`).
Gap-fill scans the whole extractions table despite its configured bound
(`repositories.py:4517-4549`). Ranking does per-programme queries/N+1 and recomputes at
request time (`api.py:814-817`); rerun caps 500. ER reloads candidates/embedder per
document (`fmd/er/planner.py:362,692-712,753`). Politeness state is not shared/persisted
between ladders/processes and configured `default_rps` has no consumer
(`fetch/ladder.py:387,404-406`, `adapters/base.py:127`, `fetch/politeness.py:119-149`,
`config/acquire.yaml:466`); crawl adapters share the orchestrator ladder
(`orchestrator.py:160-170`) but gapfill/CLI have their own. Table header association is
quadratic (`acquire/tables.py:113-204`); HTTP bodies are buffered unbounded
(`fetch/ladder.py:222-247,299-338`); robots stored per domain not per origin
(`fetch/robots.py:207-267,343-347`); politeness constant/config errors fall back to code
defaults (`net/policy.py:393-404`).
**User impact:** medium batches stall or OOM before producing results; rankings slow as
inventory grows; sites get hammered or blocked; a prompt/model change becomes
unmeasurable.
**Root cause:** load-everything/loop-whole-queue implementations with unit tests only at
small N; per-ladder state; config not passed to producers.
**Fix + acceptance:** bounded planning/probe prefix with memoised probes and a shared
live/dry sizing rule; SQL-side grouped/streaming materialisation; keyset/cursor bounded
gap queries; persisted scores + paginated SQL ranking; load ER models once per run;
shared store-backed politeness manager using the registry rps. Acceptance: 10x synthetic
fixtures bound reads/probes per cycle and complete within measured memory/time budgets;
one site is never hit faster than configured under concurrency.

#### ARCH-24 — The quality observability the loop relies on can report clean on missing data — **major, proven**
**Evidence:** logs-manager aggregates default to `0` when a stage was never observed
(`logs_manager.py:239-272,288-333,365-468,474-542,621-639`) and `UNKNOWN` collapses to
`False` (`:1422-1429` `bool(unknown.get("count"))`); `tests/test_logs_manager.py:133-136`
asserts `findings["unknown"] is False` for a bare run. A failed standalone run
synthesises only `stage.end` with returncode 1 (`logs_manager.py:1521-1598`); insights
sets `ok = kind == "stage.end"` and counts failures only from `stage.failed`
(`pipeline_insights.py:145-160,407-420`) — the counter-audit confirms top-level
status/exit_code are honest, but stage ok/failures/findings are wrong. Failure counts
double-count summary+event and incidents are built only from summary failures
(`logs_manager.py:621-639,1333-1348`; `pipeline.py:704-727`), so OOM/timeout leaves no
artifact. Incidents resolve snapshots via `FMD_SNAPSHOT_DIR` only
(`logs_manager.py:1174-1184`) while the store uses `resolve_snapshot_dir()`. Stage-key
mismatch is ARCH-22. Gates treat honest idempotent no-ops as failures
(`pipeline_gates.py:194-198` vs `config/pipeline.yaml:315-317`); failure classification
is regex over stderr (`pipeline.py:53-57,415-434`); dry-run still persists/tears down
(`pipeline.py:553-563,745-757`).
**User impact:** the loop's own quality signals (not-cached, T3, UNKNOWN, failures,
pages/s) can show clean when stages are missing or failed; the next fixing round would
chase the wrong failures or miss real ones.
**Root cause:** "friendly fixed table" output plus `bool(None)`; two failure carriers
without canonical identity; no UNKNOWN/not-observed state in derived metrics.
**Fix + acceptance:** aggregates return `count: None` when unobserved and findings are
tri-state; failed runs emit `stage.failed`/derive ok from returncode; one canonical
failure record with dedupe and artifacts for both summary/event (including OOM/timeout);
derive incident paths from the store; per-stage work definition/no-op policy in config;
classify from structured reason codes; dry-run writes nothing. Acceptance: a bare or
failed run reports UNKNOWN/failed, never clean/0; a timeout yields an artifact; failure
count matches distinct events; dry-run performs zero writes.

#### ARCH-25 — The test suite and acceptance certify the patch, not the requirement — **major, proven**
**Evidence:** tests assert the current workaround: fallback to T0
(`test_acquire_tiers.py:759-785`), legacy bare predicate spellings
(`tests/fixtures/score/sample_claims.json`, `test_score_*`, `test_filters`),
`living="hostel"` (`apps/web/__tests__/profile-panels.test.tsx:224-228`), income UNKNOWN
(`:256`), a review-console test named "refuses to submit without a note" that asserts
submission (`review-console.test.tsx:111-121`), ER deterministic fallback
(`test_er_blocking.py:53-74`), raised verify cap instead of backlog
(`test_verify.py:1106-1112`), duplicate `0017` ordering (`test_plan_db.py:126-150`),
unweighted yield (`test_db.py:442-443`), `food_topup` in config without persistence
(`test_cost.py:103`), fabricated-zero quality findings, a tautological GPU heartbeat
assertion (`test_run_logged_heartbeat.py:57-63`), review correction only quote
(`test_review_api.py:419-425`), fixtures that hand-build the predicates production
never emits (`tests/fixtures/score/sample_claims.json`, `test_score_subscores.py`,
`test_filters.py`, `test_cost.py`). `make test` runs `uv sync --all-extras` (network) then
pytest without the DB; Postgres tests are silently skipped (`Makefile:88-90`,
`tests/conftest.py:44-56`, ~394 refs in 23 files; CI runs them with Postgres). Web
contract tests hand-build payloads (`apps/web/__tests__/types-contract.test.ts`),
acceptance posts a profile the web cannot produce (`scripts/acceptance.sh:513-517`), and
`packages/pipeline/CONTRACT.md:153-154` still describes review as 501/cost snapshot.
**User impact:** the green suite is not evidence the user's recommendation is correct;
it actively protects wrong behavior and hides DB/data-path regressions locally.
**Root cause:** tests were written to the implementation after each fix; no
requirement-level acceptance or producer-consumer contract test; DB tests optional.
**Fix + acceptance:** rewrite the named tests to assert requirements (rejected claim
changes the shortlist; unknown stays unknown and blocks; review corrects the value;
span contains value; fallback banned; cap does not lose work); add generated API↔zod
schema contract tests, a `make test` that runs DB tests against ephemeral Postgres
offline, and non-vacuous eval gates. Acceptance: reverting any fix breaks a test; DB
suite runs in `make test`; a contract drift test fails on schema/API mismatch.

### E. Config, schema and documentation debt

#### ARCH-26 — Config/registry is not a contract and the schema history drifted — **major, proven**
**Evidence:** the loader silently accepts unknown keys (`fmd/config/models.py:18-19`
`extra="allow"`), including untyped `phase_b` blocks (`:785-792`, read via `getattr` in
`fmd/plan/planner.py:143-149`). Many keys have zero readers: `weights.yaml`
`salary.preferred_statistic`, `target_quantile`, `assume_lognormal_when`,
`col.numbeo_*`, `peer_groups`, filter policy keys; `exams.yaml window_semantics`;
`models.yaml thinking/quantization/repair_attempts_per_claim/require_quoted_evidence`;
`acquire.yaml default_rps`. `WeightsConfig.gaming_flags` is never populated while the real
`confidence_penalties` is parsed by a second raw loader (`fmd/score/config.py:113-115`)
outside `load_registry`. Scoring versioning ignores `predicates.yaml` changes
(`config/weights.yaml:4-5` unchanged while predicates changed through 12-12;
`to_score_create` drops predicate_registry_version; skip check `orchestrate/score.py:130-137`).
Two `0017_*` migrations (`0017_aishe_join_index.sql`,
`0017_frontier_document_role.sql`), `migrations.py:44-60` keys on full stem, and
`test_plan_db.py:126-150` encodes both; `0019_snapshot_sha_index.sql:10` re-creates an
index from `0001_init.sql:123`; preflight cannot see numbering collisions. Planner-reason
sets are duplicated (`repositories.py:30-36` dead, `468-476` vs `plan/versioning.py:41-54`);
`evidence_with_provenance` drops `fetcher_tier` (`repositories.py:3157-3174`); source
enablement was used as a code-behaviour switch.
**User impact:** a typo silently disables the MLT gate or leaves a policy at code
defaults; operators believe the registry took effect; scoring fixes change behavior
without a version bump so old scores are silently reused; schema history is ambiguous
for future migrations/cutover.
**Root cause:** config models were added per feature with `extra="allow"` to avoid
validation work; parallel loaders and migration checks not enforced.
**Fix + acceptance:** `extra="forbid"` everywhere with declared/validated blocks; unify
the scoring config on `WeightsConfig`; either wire or delete every key; make score identity
include the predicate registry version; add duplicate-migration detection to
discovery/preflight and reconcile `0017`/remove dead `0019`; deduplicate reason sets.
Acceptance: an unknown config key fails startup; changing a key changes behavior or the
key is gone; predicate changes bump score identity; duplicate migration numbers fail the
preflight test.

#### ARCH-27 — Evidence of decisions and repo hygiene lag the code — **minor, proven**
**Evidence:** `docs/product-development-cycle/decisions/cpu-exceptions.md` line anchors
are stale (`tiers.py:413-426` vs actual 504; `logs_manager.py:504-532` vs 695) and the
census omits the OCR engine alternative; the staged crawl register still marks fixed
rows as `CHANGE` and several items are stale; `packages/pipeline/CONTRACT.md:153-154` is
out of date; the working tree has 48 staged artifact files: 18 audit docs, 8 Playwright
console/page logs, 25 pipeline-run raw logs, `reports/eval.json`, and a root file named
`witch main` (a redirected branch listing); `.gitignore` covers none of these.
**User impact:** indirect, but next-round agents act on stale decisions and may commit
scraped logs/artifacts; the audit trail cannot be trusted.
**Root cause:** no reconciliation step after fixes; artifact directories not ignored.
**Fix + acceptance:** reconcile the register/census/CONTRACT with HEAD (mark rows
fixed with commit SHAs); add ignores for run artifacts/Playwright/typo file and remove
the stray file; keep only intentional docs under version control. Acceptance: `git
status --short` shows only intended changes; a doc/line-anchor check runs in CI.

---

## 5. What is already sound (do not regress it)

- **Device policy is genuinely CUDA-enforced** for T0/T1/T2/embeddings; RapidOCR proves
  actual ONNX execution providers with `enable_fallback=False`; Docling rejects
  `cpu`/`auto`; approved CPU utility paths are documented (though census anchors are
  stale). No automatic CPU device fallback was found.
- **Quote-first deterministic span core, parse-cache atomicity/lookup, ONNX proof, exact
  byte alias, T0 parse cache, expired-frontier revival, NAAC grade regex, HTML-as-PDF
  integrity, robots/terminal-status handling, POST refusal, PDF dedupe text basis** are
  real fixes, not patches.
- **Fail-fast stage process semantics**: registry-driven argv, shell-free env allowlist,
  process-group TERM/KILL, server stopped around CUDA windows, VRAM verdict after
  server stop, dry/pytest gates execute no real stage, slot sizing config-driven with no
  document drop.
- **Append-only event log; score insert-only; no user-specific logic found; no paid API
  in the active path; profile travels only in POST bodies.**
- **UI shell**: cost scenarios are rendered side by side (the defect is ranking living
  selection, not the cost display); honest 501/503 states for some legacy surfaces.

---

## 6. Recommended target architecture and decisions

These are the design decisions the next fixing round should converge on. They are
deliberately few and opinionated (invariant 12).

1. **One canonical pipeline graph.** Stage order (ingest → plan → acquire → extract →
   verify → gapfill → programmes → score → reports) is data in `config/pipeline.yaml`;
   the CLI, worker and chains are generated from it. There is one definition of "the
   product pipeline" and no hand-maintained list that can omit a required stage.
2. **One publishable-evidence boundary.** A single repository/service function (and a DB
   view/constraint where practical) defines which claims may affect a recommendation:
   verified supported, non-modelled, non-superseded, attributed to the right programme/
   institution, in scope. Every consumer (materialisation, score, filters, API, eval,
   insights) reads through it; API explicitly partitions the rest for display. Adding a
   consumer must be unable to bypass it.
3. **Producer–consumer contract tests.** The predicate registry is the product contract:
   every consumed predicate has a producer (extraction field or derived/materialisation
   step) or is declared unimplemented and absent from the UI; every emitted predicate is
   mapped or reported as unknown. Loader validation plus a generated matrix test makes
   quiet drift impossible. Derived values (TCOA, DSR25, affordability, insights) are
   claims or score inputs produced by named stages with spans/method, not hand-fed
   fixtures.
4. **Evidence integrity is enforced at the boundary, not per guard.** Claim value must
   be contained in its span; only resolved quote/row cells satisfy guards, never model
   context; append-only is enforced by DB constraints/history tables; corrections
   supersede; verification history is versioned; prompt-injection is treated as a v1
   threat with an instruction hierarchy and red-team fixtures.
5. **Fail fast, no substitutes.** Fetch/acquire returns raw bytes; parsing happens only
   at the acquisition boundary; an unavailable tier fails or flags T3/review, never
   returns a cheaper representation; page-level failures are tracked per page, not
   hidden by the document; source/engine/model alternates are decided by measurement and
   deleted; no automatic fallback, no broad swallow on data paths.
6. **Explicit coverage accounting.** Every document has a plan state that is the single
   extraction predicate; exclusions are labels with reasons, never silent drops; every
   boundary (retry exhaustion, quarantine, timeout, cap, gap horizon) has a durable
   disposition and review path; rejections/UNKNOWNs are traced to source-or-pipeline.
7. **Non-vacuous, outcome-level gates.** Acceptance and eval assert user-visible
   outcomes on the real corpus (provenance over published claims with snapshot chain,
   a rejected claim changes the shortlist, a filter fires, a window has observed_at,
   every displayed number links to a span). Zero data is a failure, not a pass. Tests are
   written to requirements, fail on the old code, and run with the DB.
8. **Cursor-based scale contracts.** Work queues expose `remaining`; caps are physical
   bounds with a measured reason and a reported remainder; no Python default silently
   truncates; scores are persisted and rankings paginate in SQL; planning is bounded by
   the batch; materialisation/streaming is SQL-side; models/politeness are loaded once
   and shared.
9. **Truthful observability.** The logs manager computes metrics from the same durable
   event/DB state the product uses, preserves UNKNOWN vs zero, derives stage identity
   from the registry, emits artifacts for every negative incident, dedupes failures, and
   exposes a `source_stages_observed` set. The phase loop can trust a clean run.
10. **Config is the only source of truth and rejects noise.** Strict loaders, no
    duplicate schemas, no dead keys, no code literals for tunables, version identity
    covers every behavioural input (scorer + weights + predicate registry), and one
    migration per number.

## 7. What remains uncertain — measure these next

1. Real DB/artifacts: `programmes` count and `in_scope=false` presence; claims by
   `verification_status`/`method`; claims per institution (do 500/200 caps already bite?);
   documents with `plan_state='abstained'` + family + entity and their extractability.
2. Long-document distribution: `chunking.window_count`, `budget_exhausted/\`incomplete\``
   counts, how many hit `max_windows_per_document=24`; tail-loss frequency.
3. Value/quote mismatch frequency (`value_quote != quote`, value absent from span).
4. OCR comparison outcome from `scripts/ocr_validate.py --ground-truth`; T0 fallback and
   mixed-PDF scanned-page counts; Firecrawl enablement/snapshot content types.
5. Frontier: blocked-head frequency, quarantined rows never revived, real per-domain
   yield/pages distribution; concurrent ladder count per domain.
6. Scale timings: materialisation memory/time at 400+ pages/100k claims; batched planning
   probe cost at 10x queue; ranking latency/N+1; gap-fill scan EXPLAIN; conversion time
   vs the 24 h clamp.
7. Contract decisions requiring a product owner: income band vs point; whether T3
   adjudication is still required or superseded; whether hosted provider blocks are
   intended in v1 (if not, delete them); whether discovery-only sources are in v1.
8. Whether any out-of-tree script populates `cost_items`, `exam_windows`, or `programmes`
   outside the repository (grep found none in-tree).

## 8. Working-tree state observed at audit time

`git status --short` showed 48 staged additions and no unstaged code changes:
`docs/decision-audit/crawl-stage/*` (18), `packages/pipeline/.playwright-mcp/*` (8),
`reports/pipeline-runs/...` (25), `reports/eval.json`, and the root file `witch main`
(52 KB of branch-list output). `.gitignore` ignores `/tmp/` and `.venv`/node/data but not
those paths or files. This audit's reports live under the ignored `/tmp` scratch area;
the two audit docs, the skill update and this file are the intended deliverables.
