# Contract — stage 03 `extract`

**Status:** contract v1 (proposed; `contract_version` not yet in code/config — §4).
**Base:** `6979e821154e77931a0be67919e401e78097ae40`. **Chain position:**
`acquire → extract → gapfill → verify` (`config/pipeline.yaml:303`); `plan` is the
standalone stage before acquire (see `plan.md`). `extract` argv: `extract --batched --keep-server`,
`count_key: extracted`, `categories: [gpu, llm]` (`:216-231`).

Recording surfaces: §3 of `crawl.md` (RunSummary counts → summary/`pipeline_runs.counts_json`;
logs-manager quality-stats + `pipeline_run_quality`).

## 1. INPUT promise (what plan+acquire guarantee extract)

| Guarantee | Enforced by |
|---|---|
| Plan columns on `documents`: `source_id,extraction_family,entity_id,plan_state,plan_confidence,plan_reason,role` | `0003:27-34`, `0004:27-48` |
| Plan decisions themselves — two `plan_state` vocabularies, `role` semantics, Phase A/B precedence, `defer_for_text` persistence, T0-only standalone pass, extract-time PlanStage re-resolution (acquisition T0→T1→T2/T2b, gated twice before conversion) — are contracted standalone in `plan.md` §§1–2 and not restated here | `plan.md` |
| Family vocabulary (7): `placement_report,fee_structure,seat_matrix,accreditation,curriculum,exam_notification,cost_of_living`; `adjudication` is not a family. Planner-extractable ⇔ `family ∧ entity ∧ state='linked'`; SQL queue is wider (below) | `fmd/extract/schemas/__init__.py:28-45`; `planner.py:236-238`; `fmd/db/repositories.py:3430-3475` |
| Post-acquisition admission re-check on acquired text before any model call (human-reviewed bypass): reasons `not_mlt_relevant\|mlt_relevance_ambiguous\|no_mlt_programme` | `fmd/extract/pipeline.py:490-508,721-746`; `fmd/plan/gates.py:375-433,631-713` |
| Parsed text: canonical text + `document_parses` payload from acquire (§2 of `acquire.md`); T3/OCR-anomaly docs route to human queue with **no claims** | `fmd/extract/pipeline.py:476-488` |

**Volume profile:** extract queue at cycle start (`queued`) is the offered set; per-document
refusal/target-refusal/admission-refusal are recorded outcomes, so a queued doc with *no*
outcome is a silent loss and fails the gate (`config/pipeline.yaml:373-385`).

## 2. OUTPUT promise (what verify/score may assume)

- **Extraction row:** `extractions{id,snapshot_id FK,tool,tool_version,model,prompt_version,page_range,text NOT NULL,structure_json,created_at}` (`0001:125-136`).
  `structure_json` carries `prompt_sha256,family,rejections,rewrites,outcomes,outcome_counts,flags,adjudications,chunking,sections`
  (`extract/pipeline.py:646-660`). Resume key = `(tool_version, prompt_version, model)` (`:1321-1340`).
- **Claim row:** `claims{id,extraction_id FK RESTRICT,entity_id,predicate,value_json,unit,qualifier_json,quote NOT NULL,char_start≥0,char_end≥char_start,confidence 0..1,observed_at,method ∈ extracted\|derived\|modelled\|user_provided,superseded_by}`
  (`0001:140-158`). **Quote-first:** the model emits only `quote,context?,confidence,reason_if_null,abstain`
  — never value/unit/offsets; deterministic code derives value+unit from the resolved span
  (`fmd/extract/schemas/base.py:3-10,69-93`; `fmd/extract/validate.py:67-88`). Offsets are absolute
  into canonical text. Non-unique span ⇒ abstain/UNKNOWN, never a guess. Money needs exactly one
  amount+currency+period; rates need denominator in `qualifier_json` (`validate.py:76-84`).
- **Rejection taxonomy (exact):** `missing_quote,ambiguous_span,unresolved_span,uncertain_column_header,unparseable_value,unparseable_unit,ambiguous_money,missing_denominator,missing_period,out_of_band,guard_violation,institution_ambiguous`
  (`validate.py:125-138`). Per-field outcomes `resolved\|ambiguous\|unresolved\|rejected\|abstained`.
  Structured abstain `reason_code ∈ not_in_source\|not_visible\|not_requested\|extraction_failed`
  (source-gap vs conversion-gap vs out-of-scope vs prompt-gap); null without flag = `unflagged`. Never a claim.
- **Provenance chain (exact join):** `claims.extraction_id → extractions.snapshot_id →
  snapshots{document_id,sha256,fetched_at} → documents.url` (`0001:110-142`;
  `repositories.py:3831-3845`). `observed_at` defaults to `snapshot.fetched_at`.
  Store bytes re-verified (sha) on every read (`snapshot_store.py:138-148`).
- **Inline verification:** runs after claims persist, before counters
  (`orchestrate/extract.py:967,1155-1163`); **optional** — no `verify` profile ⇒ all claims
  stay `unverified`, honestly (`:1127-1145`). See `verify.md`.
- **Append-only:** re-extraction supersedes via `superseded_by` (`extract/pipeline.py:677,1276`);
  derived accreditation claims appended alongside. `document_sections` written here
  (wholesale replace, non-empty outline only; `0009:25-42`, `pipeline.py:1514-1549`) — derived, never evidence.
- **UNKNOWN semantics:** `unresolved\|ambiguous\|abstained` outcomes **are** UNKNOWN; a missing
  counter is `None`, never 0 (`orchestrate/logs_manager.py:78-80`; `ledger.py:162-174`).
  Money without period is *rejected* (`missing_period`), not defaulted.
- **Date derivation is predicate-aware** (derivation v5): `exam.registration_opens` takes the
  first date in a span, `exam.registration_closes` the last, and every other date predicate
  (`exam.date`, `accreditation.valid_until`, any future date predicate) refuses a multi-date
  span coded (`unparseable_value`) instead of taking the first. Month-precision spans follow
  the same first/last/single rule. Prompt v6 additionally requires minimal single-date
  window quotes (the pattern that worked) as defence in depth.
- **`exam.state` rule (ratified):** valid iff a state-name candidate token (Titlecase,
  non-generic institution vocabulary; acronyms never count) appears in the state's own
  quote, the extractor-cited context for that field, or a sibling head quote
  (`exam_name`/`scope`) of the same document — a deterministic guard
  (`exam_state_token_missing`, `guard_violation`) in `validate.py:_cross_guards`, replacing
  the verifier's inconsistent absent-vs-supported verdicts on the same
  institution-name/head inference. Prompt v6 instructs quoting the minimal state-name
  span; the guard is the enforcement, not the prompt.
- **Verifier override on non-exam documents (ratified semantics):** the verifier
  may override the `exam.state` token guard on non-exam documents — `exam_name`
  abstained, no exam context (doc156/2460 shape) — and that override is the
  ratified semantics for that shape. The extract-side state guard itself
  (token rule above) is unchanged.
- **Document-level `needs_review` ≠ abstained ≠ unplanned:** `needs_review` = human queue,
  **never extracted** (excluded in SQL queue); `abstained` = planner terminal answer with reason;
  `unplanned` = whole-corpus tally (`corpus_unplanned`, below).

## 3. Measurable quality gates (4 signals, extract-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | Every published claim resolves: span→text→snapshot→URL+fetched_at+sha256; no silent wrong claim | In-run: per-doc `rejections[]/reasons[]`, `outcome_counts{resolved,…}` in `structure_json`. Eval (not run-local): `provenance_coverage{coverage,total,resolved,modelled_excluded,non_numeric_excluded,unresolved[],bbox_coverage,offset_resolvability}`, gate 1.0 (`fmd/eval/metrics.py:795-865`; `eval/run.py:265,314`). Rejection reasons above; verifier split `verified/verification_rejected/unverified` | `structure_json`; quality-stats `rejected_claims{count,by_reason,by_field,records}`, `abstain_flags{count,by_reason,by_field,unflagged}` (`logs_manager.py:458-639`); eval report |
| **Coverage** | Offered (`queued`) = accounted (`extracted+refused+t3+skipped+reused+deferred+abstained+acquisition_failed`); whole-corpus unplanned visible | Extract counts: `queued,queue_deduplicated,extracted,claims,rejected_claims,superseded,unknown,abstained,abstain_reason:<code>,abstain_unflagged,refused,extract.refused.<reason>,extract.refusal_settled,t3,t3_reason:<anomaly>,skipped,reused,acquisition_failed,parsed,cache_hits,pages_converted,llm_calls,chunked_documents,chunk_windows,chunk_failed_windows,chunk_budget_exhausted,deferred,missing_parse_cache` (`orchestrate/extract.py:315-380,788-983`); corpus: `corpus_unplanned{reason:n},corpus_not_applicable,corpus_parked,corpus_settled` (`:1286-1321`); plan counts: `plan.md` §3 | summary counts; quality-stats `t3{count,by_reason}`, `unknown{count,source}`; gate `config/pipeline.yaml:373-385` |
| **Scalability** | Pages/s, chunk windows, cache reuse; GPU window serialised by pipeline (one consumer) | `pages_converted,chunk_windows,chunk_failed_windows,chunk_budget_exhausted,focused_reextractions,cache_hits`; quality-stats `pages.pages_per_s`, `vram_peak_mib` (LLM phase), `vram_conversion_peak_mib` (acquire samples or conversion-window self-reported peaks; `None` = never measured), `tiers{}`; `metadata.verifier{model,prompt_version,estimated_cost_usd,budget_exhausted,error}` | summary; quality-stats; `events.ndjson` resource samples |

Field-semantics note (quality-stats v6): `rss_conversion_tree_peak_mib` is
the **stage-cumulative** whole-tree RSS peak sampled while the stage child
ran — despite the historical name it is not scoped to conversion windows
inside a batched stage; read it beside `rss_tree_peak_mib` (which adds
stage-end readings) and `field_semantics` in the report.
| **Logging** | Per-doc outcomes + reasons queryable offline; incidents for every negative | per-doc outcome entries (`extracted/refused/t3/…` + `verified*` keys, `extract.py:1053-1078`); `summary.failures[]`; incidents | `raw/` logs, `incidents/*.json`, `logs/quality-stats.json`; `fmd pipeline insights` |

## 4. Producer stamp

**Required (proposed v1):** `stage:"extract"`, `contract_version:1`, `code_sha`,
`produced_at`, `run_id`, `tool_version` (`1.0.0`), `prompt_version=<family>@<vN>` +
`prompt_sha256`, `model`, `planner_version`, extraction **schema version**, config hashes.

**Home:** `config/pipeline.yaml:contracts.extract` (`crawl.md` §4); carrier
`summary.metadata["producer_stamp"]` + a new `extractions.schema_version` column (next migration).

**Present today:** `extractions{tool,tool_version,model,prompt_version}`; `prompt_sha256` in
`structure_json`; `planner_version` = `config/plan.yaml:33` `"6"` stamped **only** as a
`plan_reason` suffix `<code>|plan_v6` + `summary.metadata` (`fmd/plan/versioning.py:3-12,83-91`;
`defer_for_text` rows unstamped); sections `extractor/extractor_version`; chain manifest
`git_sha/config_sha256` (pipeline path only).
**Gaps:** **no code SHA on any evidence row** (standalone extract rows tie to a commit only via
`tool_version+prompt_version+model+prompt_sha256`); **no extraction schema-version stamp** —
family FieldSpecs are code (`fmd/extract/schemas/`), a spec change without a prompt bump is
invisible in stored rows; claims carry no model/prompt stamp directly (join via `extraction_id`);
bands/predicates/chunking config not stamped per extraction.

## 5. Known deviations

- ⚠️ **“1,041 unplanned docs” — VERIFIED as a historical `drained13ad` snapshot; REFUTED as a
  current value.** Recorded verbatim in `fmd/db/repositories.py:2195-2197` (“1,041 unplanned,
  1,095 settled”) and `05-gaps-…md:1027-1035` (buckets `{duplicate:48,missing_family:470,
  needs_review:362,unresolved_entity:53}`). Mechanism: `count_unplanned` partition
  (`repositories.py:2180-2246`) + `corpus_*` tally (`extract.py:1306-1321`). **Current count: UNVERIFIED.**
- ⚠️ **“307 extractions / 4,846 docs” — numerator VERIFIED (historical), denominator REFUTED.**
  Source says “307 extractions for 3,088 documents (9.9%)” (`05-gaps-…md:1030-1031`); `4,846`
  occurs nowhere as a corpus count. Low-yield mechanisms verified: SQL queue gates
  (`repositories.py:3433-3475`), target refusals (`extract/pipeline.py:229-244`), admission
  refusals before any model call (`:490-508`). **Current totals: UNVERIFIED.**
- **`needs_review` accumulation — mechanism VERIFIED, current size UNVERIFIED.** Producers:
  planner (`mlt_relevance_ambiguous`, `ambiguous_family`, `entity_ambiguous`;
  `fmd/plan/planner.py:499-633`), retry-bound parking `park_document`
  (`orchestrate/retry.py:420-571`; budgets `config/pipeline.yaml:25-32`: max_attempts 5,
  family_undetected 2), T3 escalation (`extract/pipeline.py:476-488`), planning-pass exhaust
  (`orchestrate/plan.py:1574-1606`). Backlog note: “still grows with the corpus until a person
  works it… no automatic adjudicator” (`05-gaps-…md:1046-1052`).
- No code SHA / schema version on evidence rows (§4) — frozen-corpus reuse (§6) cannot be
  proven safe from rows alone today.

## 6. Frozen-corpus boundary (extract shadow harness)

Freeze **inputs**: `documents` (all plan columns + `role`), `snapshots` rows + bytes
(`objects/<aa>/<sha256>`), `entities` (link target; AISHE join exact-only, unmatched=UNKNOWN;
`fmd/extract/join.py:1-19`), registry `sources`, `retry_state` (0015; policy
`config/pipeline.yaml:25-32`), `document_parses` rows+payloads (same store) — or snapshot
bytes + acquire frozen separately and let acquire rebuild parses. Freeze **versions**:
`fmd/extract/prompts/<family>/v<N>.md` (current highest: accreditation v8, cost_of_living v4,
curriculum v5, exam_notification v5, fee_structure v7, placement_report v7, seat_matrix v9,
adjudicate v1), `fmd/extract/bands.yaml`, `config/{predicates,plan,models}.yaml` (models
chunking block `:411-490`), `config/pipeline.yaml` contracts block once added.
Note: the planning pass records under `stage='crawl'` with
`metadata.stage_detail='planning_pass'` — there is **no `plan` value** in the
`pipeline_runs.stage` CHECK set (`0013:23-27`; `orchestrate/ledger.py:157-158`).
Freeze **expected outputs**: `extractions` (+`structure_json` keys §4), `claims` (+
`superseded_by`), `verification_status` outcomes, `document_sections`, `llm_calls` audit
(`0001:164-179`), corpus tallies. Canonical text = `extractions.text`; spans index into it.
