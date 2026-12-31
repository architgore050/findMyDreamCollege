# Contract — stage 05 `score`

**Status:** contract v1 (proposed; `contract_version` not yet in code/config — §4).
**Base:** `6979e821154e77931a0be67919e401e78097ae40`. **Chain position:**
`programmes → score` (`config/pipeline.yaml:303`); `programmes` materialisation is score's
input producer (whole-table stage, `supports_limit: false`, `count_key: programmes`).
**Stage argv:** `fmd score --limit {limit}` (no `--force` — idempotent), `categories: [db]`
(`config/pipeline.yaml:261-273`). **Pure/deterministic: no model, no network**
(`fmd/score/sub_scores.py:1-11`). LLMs never emit scores (invariant 2).

Recording surfaces: §3 of `crawl.md` (summary counts → summary/`pipeline_runs.counts_json`;
logs-manager quality-stats). ⚠️ Logs-manager UNKNOWN aggregate reads **extract only**, not
score's `unknown` (`logs_manager.py:432-452`).

## 1. INPUT promise (what verify+programmes guarantee score)

| Guarantee | Enforced by |
|---|---|
| Programme queue: `in_scope=True ∧ needs_review=False`, keyset-paged (`after_id`), defensive re-checks counted as `out_of_scope`/`needs_review` skips | `fmd/orchestrate/score.py:136-170`; `fmd/db/repositories.py:4495-4499,4768-4777`; scorer refusal `fmd/score/aggregate.py:56-85` |
| **Entity-keyed identity:** `entity_id = programme.institution_id`; one score per entity shared by all its programmes; `scores.entity_id → entities(id)`, no `programme_id` column | `score.py:19-23,171-175`; `0001:206-224` |
| Programme schema assumed: `institution_id,name,credential_level,duration_months,internship_months,affiliated_university_id,recognition_status('unknown' default),seats,medium` (all nullable = absent, never backfilled) + `normalised_name,field_sources,needs_review,review_reasons,source_family` (0006) + `in_scope,scope_reason,scope_tier,scope_evidence,scope_model,scope_prompt_version` (0010); `credential_level ∈ degree\|diploma\|lateral_entry\|certificate\|postgraduate\|unknown` (0026) | `0001:184-201`, `0006:22-51`, `0010:33-65`, `0026:13-25` |
| Claim tuple: `extraction_id,entity_id,predicate,value,unit,qualifier,quote,char_start,char_end,confidence,observed_at,method ∈ extracted\|derived\|modelled\|user_provided`; append-only, `superseded_by` | `repositories.py:369-384`; `0001:140-158` |
| **UNKNOWN semantics:** missing claim ⇒ `None` ⇒ UNKNOWN, never 0/50; sub-score UNKNOWN = `point=None, lo=0, hi=100, evidence_tier='insufficient'` | `fmd/score/evidence.py:3-5`; `fmd/score/sub_scores.py:140-150` |
| **Composite NULL rule (exact):** `min_claims_for_score:1`, `min_components_for_composite:2`, `min_claims_for_confidence:5`. 0 known components ⇒ `point=None,bound='unknown',[0,100]`; some unknown ∧ known<2 ⇒ `NULL/partial_wide`; ≥2 known ⇒ point published (renormalised) even if `partial`. UNKNOWN component always contributes full `[0,100]` interval mass | `config/weights.yaml:27-31`; `aggregate.py:204-258`; `sub_scores.py:575-606` |

**Verified-only input is enforced at the score index boundary.** Score still
loads claims via `claims.list_for_entity(entity_id)` = `superseded_by IS NULL`
(limit 500; the repo stays general for review/evidence callers), but every
score consumer — sub-scores, hard filters, gaming flags, `claims_hash` —
reads them through `ClaimIndex`, which admits only
`verification_status ∈ {supported}` (the only supported value in the
`unverified|supported|rejected` enum, migration 0005) and retains the rest on
`excluded_claims` with short-code reasons (`verification_rejected` /
`verification_unverified`), counted per run as `claims_excluded` /
`claim_excluded.<reason>` stage counters. `ClaimView` carries
`verification_status` and `claims_hash` includes it, so a verifier flip
changes the hash and forces a rescore via the idempotency path. Materialisation
(builds `programmes`) additionally requires `method<>'modelled' ∧ role='evidence'`
(`repositories.py:4304-4311`); score does not impose the method/role gate —
`modelled` claims remain scoreable with their modelled share reported.

## 2. OUTPUT promise (what consumers may assume)

- **Score row:** `scores{id,entity_id,scorer_version,weights_version,claims_hash,computed_at,sub_scores_json,composite,composite_lo,composite_hi,evidence_tier ∈ well_evidenced\|partial\|thin\|insufficient,result_json}`
  (`0001:206-224`, `result_json` added by `0034`). `composite` nullable 0–100. **No unique constraint** — writer enforces
  `(entity_id,claims_hash,scorer_version,weights_version)` + skip-if-current
  (`orchestrate/score.py:19-27,189-202`). Append-only; insight set written to
  `insight_sets(entity_id,scores_id,insight_ids_json,coverage_json)` (`fmd/score/persist.py:32-54`).
- **Sub-scores (7):** `outcomes,clinical_training,academic_quality,affordability_roi,
  financing_feasibility,student_life_safety,admission_realism`; weights `30/20/15/10/10/10/5`
  =100, validated, never renormalised (`weights.yaml:9-19`; `aggregate.py:141-149`;
  ids `sub_scores.py:40-48`). Each entry `{point,lo,hi,n_claims,n_sources,evidence_tier,
  measured,prior_adjusted,components[{name,label,value,score,lo,hi,method,claim_id,source_id}],
  unknown_reason,modelled_share,widened,shrinkage_inactive,rejected[{predicate,claim_id,reason}]}`
  (`sub_scores.py:67-120`). Component weights equal within a sub-score (stated assumption).
- **Intervals:** component `lo/hi` from claim confidence × gaming-flag penalty (floor 0.05);
  <5 claims widened `sqrt(5/n)` with `single_claim_interval_half_width` floor. No peer prior
  is supplied on the score path ⇒ `prior_adjusted=measured`, `shrinkage_inactive=true` (honest
  flag, not a fallback). Persisted flat `composite_lo/hi` = **comonotonic** bounds only; the
  independent (quadrature) bound is persisted inside `result_json.composite`
  (`lo_independent/hi_independent`, `aggregate.py:230-258`).
- **Filters are binary, never weighted penalties** (invariant 4): 8 ids
  (`credential_level,recognition_status,eligibility,language,exam_registration_open,exam_travel,
  intake_year_available,budget_ceiling`), result `pass\|fail\|unknown`;
  `unknown_blocks_ranking:false`. In the score stage filters do **not** gate persistence nor
  enter the composite — they become mandatory insights; exclusion applies at ranking/API layer
  (`weights.yaml:71-83`; `score.py:206-215`; `fmd/score/insights.py:89-119`; `fmd/api.py:1614`).
  The only weighted penalties are gaming flags on per-claim confidence (`weights.yaml:87-102`).
- **Idempotency:** rerun with unchanged `(claims_hash,versions)` ⇒ `written=0, skipped=N`,
  still counts as evaluated work (`programmes` gate key, `config/pipeline.yaml:414-430`).

## 3. Measurable quality gates (4 signals, score-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | Scores reproducible from claims_hash+versions; UNKNOWN never becomes a point | `scores{scorer_version,weights_version,claims_hash,composite,composite_lo,composite_hi,evidence_tier}`; per-component `rejected[{predicate,claim_id,reason}]` (unit mismatch/period/denominator refused, never coerced; `fmd/score/predicates.py:327-339`); recomputation identity is the test (`weights.yaml:1-10` header) | `scores.sub_scores_json`, `insight_sets.coverage_json` |
| **Coverage** | Every selected programme accounted: `programmes+out_of_scope+needs_review+failed = selected` | Score counts: `selected,programmes,written,skipped,unknown` (iff `composite.point is None`; `score.py:232-233`),`out_of_scope,needs_review,failed` (`orchestrator.py:1870-1882`); per-entity coverage (diagnostic, not persisted): `programme_coverage{populated,total=7,feeding_claim_ids,sub_scores{status:populated\|unknown\|absent}}` + `populated_histogram{"n/7"},missing_by_sub_score` (`fmd/score/coverage.py:39-107`); materialise side: `claims,programmes,written,created,updated,unchanged,rejected,merged,retired,aggregates_refused`, `table{with_seats,with_duration,…}`, `scope{in_scope,out_of_scope,…}` (`fmd/cli.py:3052-3099`) | summary counts; `pipeline_runs.counts_json`; coverage report (⚠️ pipeline `coverage` stage declares `count_key: covered` but the report dict has no `covered` key) |
| **Scalability** | CPU-bound, deterministic; cost is claims×components | No GPU/network/model (categories `[db]`); `min_claims_for_score/min_components_for_composite`; limits: `list_for_entity` cap 500 claims/entity (`repositories.py:3864`) — silent truncation risk at scale, flagged here | summary `duration_ms`; logs-manager pages/tiers n/a |
| **Logging** | Every NULL composite carries its reason chain | `unknown` count; per-sub-score `unknown_reason` (`no usable evidence for <id>`); `components_used/components_unknown`, `partial`, `bound` are persisted in `scores.result_json` (full `ScoreResult.as_dict()`, §4); claims excluded at the verified-only boundary are counted as `claims_excluded` / `claim_excluded.<reason>` with short-code reasons (`verification_rejected`, `verification_unverified`) | summary; `scores.sub_scores_json`; `scores.result_json`; quality-stats (extract-only UNKNOWN caveat above) |

## 4. Producer stamp

**Required (proposed v1):** `stage:"score"`, `contract_version:1`, `code_sha`,
`produced_at`, `run_id`, `scorer_version`, `weights_version`, `predicates_version`,
`claims_hash`, `cost_rules` version/hash, `profile_hash` (or explicit `profile: none`).

**Home:** `config/pipeline.yaml:contracts.score` (`crawl.md` §4); carrier: `scores.result_json`
(migration `0034`) persists the full `ScoreResult.as_dict()` payload written by
`to_score_create()`; `sub_scores_json` keeps its existing seven-sub-score shape.

**Present & persisted:** `scorer_version` (`"0.5.0"`), `weights_version` (`"2026-11-18.1"`),
`claims_hash` (sha256 over canonical claim fields incl. `claim_id` and
`verification_status`), `computed_at` (`weights.yaml:9-10`; `repositories.py:693-703`); and,
inside `result_json`, the full result: `predicate_registry_version`
(`predicates.yaml:35` = `"2026-12-17.1"`), `gaming_flags`, `unknown_predicates`,
`alias_predicates`, `assumptions`, composite `bound`, `lo/hi_independent`,
`known_weight/total_weight`, `components_used/components_unknown`, `partial`,
`excluded_claims`, and `profile_hash` (sha256 of the canonical profile; the
profile itself is never persisted, and an explicit `persist_score(...,
profile_hash=...)` overrides the computed value).
**Absent entirely:** no `cost_rules` version (`config/cost_rules.yaml` has no version field),
no `exams` version. Known residual: changing profile marks does not change `claims_hash`, so
the idempotent skip can still reuse a score computed under a different profile
(`cutoff_margin` components depend on `profile.marks`, `sub_scores.py:476-484`) — the score
now *names* its profile via `profile_hash` in `result_json`, but the skip key is unchanged.
Verification flips alone **do** invalidate a score row: `claims_hash` includes
`verification_status` and the index admits only `supported` claims (§1).

## 5. Known deviations

All live counts below are **UNVERIFIED** (no DB queried for this doc); mechanisms verified in code.

- **“7/10 entities composite NULL” — mechanism VERIFIED & consistent.** NULL ⇔ ≤1 known
  sub-score (`aggregate.py:228-258`). Reachable predicates are only those with `component:` set
  in `predicates.yaml`; most are evidence-only (`component: null`). `affordability_roi` needs
  literal `dsr25/affordability_gap` claims or a `CostSnapshot` — score path passes neither
  (`sub_scores.py:748-756`; `score.py:207-215`) ⇒ structurally UNKNOWN. `cutoff_pct` needs
  profile marks (default profile `{}` ⇒ admission_realism rests on `seats.intake` alone).
  An entity with only academic_quality (inventory recognition/NAAC claims) ⇒ NULL by construction.
- **“Seats 2/85” — UNVERIFIED (both numbers; denominator undefined).** Mechanism:
  `programmes.seats` set only from `seats.intake\|seats.sanctioned` eligible claims;
  `seats.total` refused as aggregate (`aggregates_refused`; `fmd/ingest/programmes.py:803-966`);
  count source `with_seats = count(seats IS NOT NULL)` (`repositories.py:4327`).
- **“cost_items 0” — gates VERIFIED.** Fee tuple needs amount+currency+representable period
  (semester refused); attribution: exactly-1 programme ⇒ attach, >1 ⇒ `ambiguous_programme`
  for every fee, 0 ⇒ institution row only if document wording matches `INSTITUTION_SCOPE`
  (`fmd/ingest/cost_items.py:83-295,448-596`). Migration `0032` widened schema only — it did
  not relax the wording gate. Zero is provable per run via `cost_item_skipped.<reason>` /
  `fee_extraction_skipped.<reason>` (`cli.py:3089-3097`). Separately: **score never reads
  `cost_items`** — 0 blocks only the affordability proof path, not scoring itself.
- **“exam_windows 0” — gates VERIFIED.** Requires eligible supported evidence claims, ≥1 window
  field, printed `exam.name` matching the catalogue, and a cycle year
  (`fmd/ingest/exam_windows.py:116-524`); catalogue `config/exams.yaml` ships all-null
  registration windows; claims never merge across documents. Provable via
  `exam_window_skipped.<reason>` with `exam_window_accounted == exam_window_claims` (`cli.py:3066-3076`).
  Score reads exam *claims* for filters, not the `exam_windows` table.
- ~~**Contract breach (§1):** score consumes unverified/modelled claims; `claims_hash` ignores
  verification flips; dropped producer fields (§4).~~ **Fixed** (branch
  `v1/score-verified-only`): `ClaimIndex` admits only `supported` claims (exclusions counted
  with reason codes), `claims_hash` includes `verification_status`, and `scores.result_json`
  (migration `0034`) persists the full `ScoreResult.as_dict()` payload incl. `profile_hash`.
  `modelled` claims remain scoreable by design (modelled share is reported per sub-score);
  they are not part of the verified-only gate.

## 6. Frozen-corpus boundary (score shadow harness)

Freeze **inputs (tables)**: `programmes` (queue+view), `entities`, `claims` (≤500/entity —
**preserve claim ids**: `claims_hash` canonical form includes `claim_id`, `evidence.py:167-177`,
so re-created claims change the hash even with identical values), `scores` (latest-check +
`unscored_first`), `insight_sets` (write target), `er_audit` (read via
`invalidated_score_ids`, `repositories.py:4814-4853`). Schema: apply all migrations
`0001–0032`, record `schema_migrations` (minimum 0001+0005+0006+0010+0026).
**Not read:** `documents/snapshots/extractions`, `cost_items`, `exam_windows`, `exams` table,
snapshot store.
Freeze **versions**: whole registry (`load_registry` reads all 11 files,
`fmd/config/loader.py:40-52,758-826`) — pin `weights.yaml:9-10`, `predicates.yaml:35`,
`pipeline.yaml:17` by value; `cost_rules.yaml`/`exams.yaml` have no version field — pin by
content hash. Pin the **profile** (file or explicit `{}`; affects filters + admission margins;
not stored, §4) and the code tree (`fmd/score/*`, `fmd/filters/*`, `fmd/config/*`,
`fmd/db/repositories.py`). Freeze **expected outputs**: `scores` rows (full
`sub_scores_json`), `insight_sets` rows, summary counts
(`selected/programmes/written/skipped/unknown/out_of_scope/needs_review/failed`).
