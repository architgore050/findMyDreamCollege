# Contract — stage 04 `verify`

**Status:** contract v1 (proposed; `contract_version` not yet in code/config — §4).
**Base:** `6979e821154e77931a0be67919e401e78097ae40`. **Chain position:**
`extract → gapfill → verify → programmes → score` (`config/pipeline.yaml:303`).
**Stage argv:** `fmd verify --limit {limit}`, `count_key: verified`, `categories: [llm]`
(`config/pipeline.yaml:246-252`). Gate `min_count: 0` — the stage may legitimately be empty (§5).

Recording surfaces: §3 of `crawl.md`. Verify has **no dedicated DB counter columns** —
counters live in run summaries + quality-stats JSON (`pipeline_run_quality.stats_json`).

## 1. INPUT promise (what extract guarantees verify)

| Guarantee | Enforced by |
|---|---|
| Claim rows exist with verification columns: `verification_status NOT NULL DEFAULT 'unverified'`, CHECK `∈ unverified\|supported\|rejected`, `verified_by`, `verified_at`, `verification_notes jsonb` — added by migration **0005** (the base `claims` table in `0001:140-158` has none) | `0005:20-47`; `fmd/db/repositories.py:387,408,3684-3687` (create omits them ⇒ default) |
| Content immutable + spans present: `quote NOT NULL`, `char_start≥0≤char_end`, `method ∈ extracted\|derived\|modelled\|user_provided`, `extractions.text NOT NULL` | `0001:133,142-158`; `fmd/extract/pipeline.py:670-677` |
| Verifier-visible view is bounded + value-blind: verifier sees `predicate,quote,char_*,qualifier-derived context` (row label, column header, institution+spans, scope page/spans) — **never the claimed value** (carried for metrics/tests only) | `fmd/verify/types.py:18-20,71-113`; payload excludes value `fmd/verify/verifier.py:219-254` |
| Pending queue definition (standalone): `verification_status='unverified' ∧ superseded_by IS NULL ∧ ¬recognition-review`, ordered by id, `LIMIT` | `repositories.py:3777-3782` (`list_unverified`); `fmd/verify/runner.py:22-36` |

Extract **may** already have verified inline (§5); verify must therefore treat an empty
pending queue as a normal drained state, not an error.

## 2. OUTPUT promise (what score/programmes may assume)

- **Verdict vocabulary:** model verdicts `supported\|contradicted\|absent\|wrong_field`
  (`fmd/verify/types.py:9-10`), forced schema with `extra="forbid"` and **no `value` field**
  (`fmd/verify/schemas.py:16-28`). DB `FinalStatus ∈ unverified\|supported\|rejected`.
- **Decision mapping** (`fmd/verify/verifier.py:532-641`): `supported`+scope-guard-pass →
  `supported`; guard-fail → `rejected` (`rejected_by_predicate_scope:<pred>`,
  `scope_term_missing:<pred>`, `aggregate_scope_*:…`); `absent` → `rejected` immediately;
  `contradicted/wrong_field` → **up to `repair_attempts_per_claim` repairs** (config, today
  `1`; `0` rejects on the first verdict with `verifier_<verdict>_repair_attempts_exhausted`);
  repair-supported → `supported`
  (`supported_after_repair`); repair unavailable → `unverified`
  (`budget_exhausted_before_repair\|verifier_unavailable:<err>`); repair `wrong_field` with
  validated overlap → `rejected` with `belongs_to:<target>` in notes only (claim never rewritten).
  No verdict → `unverified/no_verdict`; empty text → `unverified/missing_source_text`;
  budget → `unverified/budget_exhausted`.
- **Deterministic pre-model policy:** duration claims decided without a model call when the
  window text matches exactly (`verified_by="duration_policy"`;
  `supported/duration_unit_conversion:<pred>` vs `rejected/…_mismatch|…_ambiguous`;
  `fmd/verify/duration.py:200-222`, `verifier.py:418-432`).
- **Persistence:** verify writes **only** the 4 verification columns
  (`repositories.py:3738-3755`); claim content never touched; rejected rows stay in-table,
  auditable (`0005:11-15`). Verify **never** sets `superseded_by` (extract/re-extraction does).
- **Downstream meaning of `supported`:** `verification_status='supported'` is the *only*
  positively-verified state. Programme materialisation and exam-window ingest require
  `supported ∧ superseded_by IS NULL ∧ method<>'modelled'` (`repositories.py:4304-4306,4897-4899`).
  ⚠️ **Score itself does not** — see `score.md` §1/§5. That divergence is a known contract gap.

## 3. Measurable quality gates (4 signals, verify-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | No fabricated claim passes; verdicts never coerce values | Per claim: `verification_status`, `verification_notes{verdict,reason,repair_attempted,corrected_quote,derived_from,belongs_to,prompt_version,policy_version,expected_type,row_context,policy{window_chars,bundle_fields_per_call,repair_attempts_per_claim}}` (`verifier.py` `_persist`); eval-only metrics `fabrication_caught_rate,false_accepts` (`fmd/verify/metrics.py:49-63`) — note its `verified_rate=(supported+rejected)/total` **differs** from logs-manager's (below) | `claims` columns; eval report |
| **Coverage** | Attempted = supported+rejected+unverified, every pending claim accounted | `VerificationRun.counts(){attempted,supported,rejected,unverified,calls,repairs}` (`types.py:179-185`) → summary bumps `considered,verified,verification_rejected,unverified,verifier_calls,verifier_repairs` (`runner.py:82-98`); inline path same keys (`orchestrate/extract.py:1053-1072`); `metadata.verifier{estimated_cost_usd,budget_exhausted,error}` | `summary.json` counts; `pipeline_runs.counts_json`; gate `count_key: verified, min_count: 0` (`config/pipeline.yaml:395-404`) |
| **Scalability** | Bounded calls/cost; empty queue ⇒ no server load | `max_claims_per_run/max_usd_per_run` (`config/models.yaml:326-330`, paid-only per `policy.py:62-70`); server phase entered only `if pending` (`runner.py:44`); `verifier_calls/verifier_repairs` counters; `llm_calls{purpose='verify',tokens,latency,cost,cache_hit}` (`0001:164-181`) | summary; quality-stats; `llm_calls` |
| **Logging** | Rejection reasons machine-readable per claim; rates computable offline | Logs-manager per-doc `verified/unverified/verification_rejected` (stages acquire/extract/extract_batched/verify), context-bucket `verified_rate = verified/(verified+unverified+verification_rejected)` (`logs_manager.py:971-1032,1168-1260`) — **≠** `metrics.py` definition; rejected decisions in `summary.outcomes` | `logs/quality-stats.json` + `pipeline_run_quality.stats_json`; `fmd pipeline insights` quality block |

Caveat: eval `provenance_coverage` (`fmd/eval/metrics.py:810-865`) checks quote/span (+snapshot
when `require_snapshot`), **not** `verification_status`; it is called with
`require_snapshot=False` (`fmd/eval/run.py:244`). Provenance ≠ verification — do not conflate.

## 4. Producer stamp

**Required (proposed v1):** `stage:"verify"`, `contract_version:1`, `code_sha`,
`produced_at`, `run_id`, `prompt_version` (main **and** repair), `policy_version`,
`policy_digest` (full policy, not just window/bundle), predicates-registry version/hash,
provider+model.

**Home:** `config/pipeline.yaml:contracts.verify` (`crawl.md` §4); carrier (done for
`policy_version`): `VerifyPolicy.policy_version` from
`config/models.yaml:profiles.verify.policy_version`, stamped into every new
`verification_notes` + decision dict (no migration needed), then
`summary.metadata["producer_stamp"]` still outstanding.

**Present today:** `verified_by` = verify model id (`config/models.yaml:307`,
`${FMD_VERIFY_MODEL:-gemma-4-26b-a4b-gguf}`) except `duration_policy`; `verified_at` (single
timestamp per persist batch); `verification_notes.prompt_version` = the deciding prompt —
`verify@v3`, or `verify_repair@v3` once a repair was attempted (files
`prompts/verify/v1..v3.md`, `prompts/verify_repair/v1..v3.md`);
`verification_notes.policy_version` = `profiles.verify.policy_version` in
`config/models.yaml` (`v1` today; bump it on any change to the verify policy surface —
window, bundle, caps, repair bound, prompt versions — so records stay reproducible);
`llm_calls` row per call (`purpose,prompt_sha256,model,provider,params,input_ref,raw_response,tokens,latency,cost`, `fmd/llm/router.py:434-454`).
`VerifyPolicy.load` reads `repair_attempts_per_claim` and the verifier loop stops at that
bound (`0` = no repair; a bad verdict on the last allowed repair rejects the claim).
Legacy records keep whatever refs they were stamped with — append-only, stamps apply to
new records only.
**Gaps (remaining):** no `prompt_sha256`/provider/predicates version/code SHA on the claim
(provider only in the unlinked `llm_calls` row, joinable via `input_ref` keys);
`policy_digest`/`contract_version`/`run_id` producer stamp (§4 above) not yet stamped.

## 5. Known deviations

- **“Verify is a structural no-op when extract verifies inline” — mechanism VERIFIED.**
  Inline: `Extractor(verify=True)` default (`orchestrate/extract.py:150`); verifier built only
  if a `verify` profile exists (`:1144-1152`); claims verified after persist (`:967,1155-1160`).
  Standalone queue is then empty by construction (`list_unverified`, §1); empty ⇒ no model
  load (`runner.py:44`). Corroborated in-config: “drained10 verified 944 claims in extract and
  left verify with nothing to do” (`config/pipeline.yaml:399-404`) — hence `min_count: 0`.
- ⚠️ **“0 unverified claims now” — UNVERIFIED** (no DB queried for this doc; 944 is a config
  comment, not a live count). Queue is non-empty when: no verify profile / `verify=False`
  (standalone then fails rc=1, `cli.py:1840-1846`), `_verify` exception swallowed → claims stay
  unverified (`extract.py:1161-1163`), budget/missing-text/no-verdict leftovers, pre-verifier-era claims.
- Two divergent `verified_rate` definitions (logs-manager vs `metrics.py`, §3) — pick one in v2.
- `pipeline.py` has zero verify-specific code; the stage is a generic config subprocess
  (`config/pipeline.yaml:246-252`). Contract enforcement for verify therefore lives in
  `fmd/verify/*` + the inline path, not in the orchestrator.

## 6. Frozen-corpus boundary (verify shadow harness)

Freeze **inputs**: `claims` (0001+0005 columns) + `extractions.text` (grouped by
`extraction_id`; `runner.py:40-55`) — that is all the standalone path reads
(`snapshots/documents/entities` are FK parents only). Schema: apply `0001_init.sql` +
`0005_claim_verification.sql` minimum (`0014` only for the quality-stats mirror).
Freeze **versions**: `config/models.yaml:291-333` (`profiles.verify`: provider/model env,
`prompt_name/prompt_version`, `window_chars:1200`, `bundle_fields_per_call:8`,
`max_claims_per_run:10000`, `max_usd_per_run:0.05`), `config/predicates.yaml`
(expected-type/description/scope/overlap authority, `verifier.py:359-384,654-713`),
`fmd/verify/prompts/{verify,verify_repair}/v3.md`, all of `fmd/verify/*.py`.
Offline alternative (no DB): `tests/fixtures/verify/<case>/{case.json,page.txt,llm/verify/*.json}`
via `run_case(persist=False)` (`fmd/verify/casefile.py:145-155`).
Freeze **expected outputs**: the 4 verification columns per claim, `llm_calls` rows,
summary counts (`considered/verified/verification_rejected/unverified/verifier_calls/verifier_repairs`).
