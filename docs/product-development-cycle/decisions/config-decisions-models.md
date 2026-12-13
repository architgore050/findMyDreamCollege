# Config decisions: models, predicates, bands, ablation

Status: decided 2026-12-13, branch `v1/config-decisions-models` (base
`origin/main` 6d535c4). Scope: `config/models.yaml`, `config/predicates.yaml`,
the bands registry (`packages/pipeline/fmd/extract/bands.yaml`; there is no
`config/bands.yaml`), `config/ablation.yaml`.

Every value in those files was walked one by one: where it is read in code,
what it controls, what breaks if it is too low/high/absent, and what was
silently deferred. A value is changed only when a first-principles or measured
argument says the current one is wrong; otherwise it is kept with the reason it
is already right.

## Facts and constraints used

* Served context is **64k TOTAL** shared by `-np` slots (`FMD_MAX_MODEL_LEN`,
  runbook §2.8.3); at `-np 2` one request gets 32,768 tokens.
* The served model's completion ceiling is **4,096** tokens.
* Chunking density on the held corpus: median **3.175 chars/token** (p10 2.0,
  p90 4.399; decisions/assets/token-footprint-summary.json).
* Prompt sizes grew: the placement prompt alone was ~2.7k tokens
  (runbook §9), `placement_report@v7` is 15.7 kB, `accreditation@v8` 12.6 kB.
* `-np 4` at 64k leaves 487 MiB and OOMs the 4th generation; 1-3 succeed;
  `-np 2` is the measured-safe default (runbook §2.8.3).
* `verify.max_claims_per_run` now covers a full 10k-claim backlog.
* AGENTS.md invariants 11 (no fallbacks/degraded modes) and 12 (one best way).
* `config/weights.yaml` is **out of scope** by instruction. The
  `min_claims_for_score`, `min_claims_for_confidence`, `evidence_tiers`,
  `single_claim_interval_half_width` and transform scales the task asked about
  live there (`config/weights.yaml:22-64`), not in `predicates.yaml`; they are
  therefore reported, not decided here (see "Out-of-scope findings").

## Changes applied

| File | Value | Old | New |
|---|---|---|---|
| config/models.yaml | `extract.concurrency` | `4` | `${FMD_PARALLEL_SLOTS:-2}` |
| config/models.yaml | `chunking.prompt_headroom_tokens` | `2048` | `4096` |
| config/models.yaml | `profiles.hard_pdf.max_tokens` | `8192` | `4096` |
| config/models.yaml | `profiles.programme_equivalence.max_tokens` | `1024` | `4096` |
| config/models.yaml | `profiles.nlp_rubric.guided_json` | absent (false) | `true` |
| config/models.yaml | `profiles.adjudicate.bundle_pairs_per_call` | `20` | removed (unread) |
| config/models.yaml | `profiles.entity_adjudication.bundle_pairs_per_call` | `20` | removed (unread) |
| config/models.yaml | `routing_rules` | 4 rules | `[]` |
| config/models.yaml | `fallbacks` | 4 rules | `[]` |
| config/ablation.yaml | extract role `prompt_version` (baseline + mock) | `placement_report/v3` | all current family refs |

Everything else below is a **keep** with its reason.

## config/models.yaml

### providers

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `local.max_concurrency` | `${FMD_PARALLEL_SLOTS:-2}` | keep | The client semaphore must equal the served `-np`. Measured safe: 2 (4 OOMs the 4th generation). It is the same env var `serve_local.sh` passes to `-np`, so they cannot disagree at boot. | `fmd/llm/providers.py:320` (`_endpoint_slot`), `fmd/config/loader.py:362-366`, runbook §2.8.3 |
| `local.kind/base_url/api_key/*_env/requires_api_key/supports_guided_json/base_url_example` | openai_compatible, `${FMD_LOCAL_LLM_URL:-http://localhost:8010/v1}`, ... | keep | Each is read by `build_provider` or the doctor; the loopback default is the only host default that is valid outside compose (compose overrides it). llama.cpp supports guided JSON. | `fmd/llm/providers.py:686-720`, `fmd/llm/doctor.py:17-77` |
| `api.*` | `${FMD_API_LLM_URL}`, `${FMD_API_LLM_KEY}`, openai_compatible, requires key | keep | Deployment-supplied endpoint for the optional hosted tier; unset is reported as a blocker, never guessed. | `fmd/llm/doctor.py:33-66` |
| `api.model` / `api.model_env` | `${FMD_API_MODEL:-}` / `FMD_API_MODEL` | keep | Declared shared id. `hard_pdf` reads `FMD_API_MODEL` directly, so this is descriptive rather than read; it is kept because it names the one variable the hosted tier uses (removing it would not remove the knob). | `config/models.yaml:56-57`, `fmd/llm/doctor.py:33-36` |
| `anthropic.*` / `gemini.*` | env-driven endpoints, requires key, guided JSON | keep | Optional hosted providers behind the same router; each is only usable when the operator supplies URL+key. `AnthropicProvider` does guided JSON through a `respond` tool and Gemini through `responseSchema`, so `supports_guided_json: true` is accurate. | `fmd/llm/providers.py:358-435`, `fmd/llm/providers.py:499-580` |
| `mock.kind` | replay | keep | Test/offline replay provider. | `fmd/llm/providers.py:603-682` |
| `mock.fixtures_dir` | `packages/pipeline/tests/fixtures/llm` | keep | Committed fixtures are per-case trees, not one global tree, so no single directory is correct; the declared path is where a shared replay tree would live and its absence is reported ("fixtures directory missing") instead of hidden. Real callers pass `--fixtures` (or the case dir). The scaffold value predates any fixtures and is not silently mistaken for data. | `fmd/llm/providers.py:589-601`, `fmd/cli.py:361-368`, `fmd/verify/casefile.py:164` |
| `sentence_transformers.*` | in-process backend, no URL | keep | Placeholder the loader cross-checks; the embedder resolves it by name. `supports_guided_json: false` is correct (not a chat endpoint). | `fmd/llm/embeddings.py:486-520`, `fmd/config/loader.py` profile-provider check |
| `embed_openai.*` | `${FMD_EMBED_URL}`, `${FMD_EMBED_KEY:-not-needed}` | keep | No default URL on purpose: an unset URL is `embeddings_unavailable`, never a hit on the chat server. | `fmd/llm/providers.py:686-720`, runbook §8 |

### profiles

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `bulk_extract.provider/model` | `local` / `gemma-4-26b-a4b-gguf` | keep | The only model that must exist; env-switchable. The alias must match `serve_local.sh`. | `fmd/llm/router.py:310-319`, `scripts/serve_local.sh` |
| `bulk_extract.temperature` | 0 | keep | Deterministic extraction; guided JSON is a grammar, sampling would only add variance. No `top_p`/`seed` keys exist in the registry and no provider forwards them (`providers.py:308-315`), so temperature is the only determinism control; adding more would be code, not config. | `fmd/llm/providers.py:308-315` |
| `bulk_extract.guided_json` | true | keep | llama.cpp `response_format json_schema` → GBNF. | `fmd/llm/providers.py:310-322` |
| `bulk_extract.max_tokens` | 4096 | keep | Equals the served completion ceiling (measured fact); also the chunker's output reservation when `chunking.output_tokens` is unset. | `fmd/llm/providers.py:309`, `fmd/extract/chunking.py:348`, `fmd/net/policy.py:939-961` |
| `bulk_extract.context_tokens` | 65536 | keep | The server's `-c` is a TOTAL; the chunker divides it by the live slot count. Declaring the total (not a per-slot number) is what the resolution rule expects. | `fmd/extract/chunking.py:319-343` |
| `bulk_extract.quantization/thinking` | int4 / false | keep | Declarative model metadata: not forwarded (`thinking` is enforced by the served chat template flags), pinned by tests so the served configuration stays documented. | `scripts/serve_local.sh`, `packages/pipeline/tests/test_bakeoff.py:290-292` |
| `bulk_extract.required` | true | keep | Text extraction cannot run without it. | `fmd/llm/router.py:166-174` |
| `hard_pdf.provider/model` | `api` / `${FMD_API_MODEL}` | keep | The only hosted-vision tier; unset model is an honest unresolved profile, not a guess. | `fmd/llm/doctor.py:33-66` |
| `hard_pdf.max_tokens` | 8192 | **change → 4096** | No measurement ever justified 8192. 4096 is the one measured output ceiling, is enough for one page's claim JSON, halves the max read timeout (llm_timeouts scales with max_tokens: ~542 s → ~286 s), and avoids exceeding a hosted model's completion cap (a 400). | `fmd/llm/providers.py:249`, `fmd/net/policy.py:939-961` |
| `hard_pdf.required/degrade_reason` | false / `vision_unavailable` | keep | v1 forbids paid APIs (invariant 10) and there is no local vision chat profile (OCR is an acquisition stage), so the tier cannot be required. The degrade is per document and named, never silent. | `fmd/llm/router.py:166-174`, `fmd/llm/doctor.py:130-140` |
| `adjudicate.provider/model` | `gemini` / `gemini-2.5-flash` | keep | Optional hosted cross-check; inert without `FMD_GEMINI_KEY`. The repo already accepts one hosted-default profile (`hard_pdf`); v1's required path never reaches it. The comment's 2026-12-01 reroute is unverified offline and is not acted on. | `fmd/er/decide.py:205-235` |
| `adjudicate.required` | false | keep | ER adjudication is consulted only for the ambiguous band; if it is absent the pairs stay in the adjudicate band for review (an abstention, not a model downgrade). ER records the note. | `fmd/er/decide.py:205-235` |
| `adjudicate.bundle_pairs_per_call` | 20 | **remove** | Nothing reads it. The real bundle size is `config/er.yaml` `adjudication.bundle_size: 20` (`fmd/er/config.py:202`) and `config/programmes.yaml:58` for the classifier. A dead duplicate knob is exactly the "second way" invariant 12 forbids. | `fmd/er/decide.py:168`, `fmd/er/config.py:202` |
| `entity_adjudication.provider/model` | `local` / gemma | keep | Pairwise matching stays local/free. | `fmd/er/config.py:200`, `packages/pipeline/tests/test_er_router.py:106-109` |
| `entity_adjudication.context_tokens` | 65536 | keep | Declared ceiling of the local server total; not read for this purpose (only the extract purpose is chunked) but it states the same served limit as bulk_extract. | `fmd/extract/chunking.py:332-343` |
| `entity_adjudication.quantization/thinking` | int4 / false | keep | Declarative served-model metadata (see bulk_extract). | `scripts/serve_local.sh` |
| `entity_adjudication.bundle_pairs_per_call` | 20 | **remove** | Unread; `er.yaml` owns the bundle size. | `fmd/er/config.py:202` |
| `entity_adjudication.required` | false | keep | ER runs in the plan stage too, where no GPU server need be up; requiring a model would fail planning. Missing adjudication leaves pairs for review, not merged. | `fmd/er/decide.py:205-235`, `fmd/llm/router.py:166-174` |
| `nlp_rubric.provider/model` | gemini / gemini-2.5-flash | keep | Optional enrichment profile; currently not called anywhere (`fmd/eval/ablation.py:610` says so). Hosted default is consistent with `adjudicate`/`hard_pdf`; it is inert without a key. | `packages/pipeline/fmd/eval/ablation.py:610` |
| `nlp_rubric.guided_json` | absent (false) | **change → true** | Every other structured-output profile uses guided JSON when the provider supports it; Gemini supports `responseSchema`. Leaving it off silently appends the whole JSON schema to the prompt instead. | `fmd/llm/router.py:356-375`, `fmd/llm/providers.py:520-535` |
| `nlp_rubric.require_quoted_evidence` | true | keep | Declarative requirement of the rubric contract; not read by code today (the profile is unreferenced), but it is the right contract and removing it would lose it. | grep: no consumer |
| `nlp_rubric.required` | false | keep | Optional enrichment; an abstention is the honest state. | `fmd/llm/router.py:166-174` |
| `gapfill.*` | local gemma, 512 max tokens, 64k context, `required: false`, `gapfill_unavailable`, `allow_fallback: false` | keep | One planner decision per call is short: 512 is ample. Disabling the global fallback is right: a schema error must reach the backend retry, not switch model. The gap-fill stage is optional by its own config (`config/gapfill.yaml`, out of scope) and the degrade is named. | `fmd/gapfill/types.py:89-107`, `fmd/llm/router.py:270-272` |
| `programme_equivalence.max_tokens` | 1024 | **change → 4096** | One call decides a bundle of up to 20 names (`config/programmes.yaml:58`) and each decision carries a rationale and evidence quotes; 1024 can truncate a full bundle into a schema violation. 4096 is the served ceiling. | `fmd/programmes/classifier.py:271-300`, `fmd/llm/providers.py:309` |
| `programme_equivalence.context_tokens` | 65536 | keep | The same served total; the classifier prompt is small. | `fmd/extract/chunking.py:332-343` |
| `programme_equivalence.required/degrade_reason` | false / `programme_classifier_unavailable` | keep | When absent, names stay `uncertain`/needs_review, never a guessed yes. | `fmd/programmes/classifier.py:260-280` |
| `verdict_live.max_tokens` | 1024 | keep | One action/verdict turn; the recorded sessions fit. `allow_fallback: false` is kept as an explicit guard even though the registry now has no fallback table: it states the invariant at the profile. | `fmd/eval/verdict_live.py:145-170` |
| `verdict_live.required/degrade_reason` | false / `verdict_live_unavailable` | keep | Eval-only research loop; an unresolved profile must surface, not guess. | `fmd/llm/router.py:166-174` |
| `verify.provider/model` | local / gemma | keep | Verification is free local work; a hosted verifier is an env switch. | `fmd/verify/policy.py:40-60` |
| `verify.max_tokens` | 1024 | keep | A bundle of 8 judgements (key + verdict + short reason/quote) fits; repairs are single-field. | `fmd/verify/schemas.py:16-30` |
| `verify.context_tokens` | 65536 | keep | Declared served total (same as bulk_extract). | `fmd/extract/chunking.py:332-343` |
| `verify.required/degrade_reason` | false / `verifier_unavailable` | keep | Documented design: a missing verifier leaves each claim `unverified` (an explicit state, persisted per claim), it does not fail extraction. This is an abstention, not a fallback to a weaker model. | `fmd/orchestrate/extract.py:669-700`, `fmd/verify/verifier.py:400-430` |
| `verify.prompt_name/prompt_version` | verify / v3 | keep | `verify/v3.md` is the latest committed prompt and matches the policy. | `packages/pipeline/fmd/verify/prompts/verify/v3.md`, `fmd/verify/policy.py:36-59` |
| `verify.window_chars` | 1200 | keep | A bounded source window around the span; `bounded_window` always contains the quote even when it is longer, so 1200 cannot hide the evidence. | `fmd/verify/verifier.py:114-153, 404` |
| `verify.bundle_fields_per_call` | 8 | keep | Groups only claims with identical windows; 8 keeps the prompt and 1024-token output bounded. | `fmd/verify/verifier.py:180-200` |
| `verify.max_claims_per_run` | 10000 | keep | Measured fact: covers a full 10k backlog. A lower cap silently leaves claims unverified (`budget_exhausted`). | `fmd/verify/policy.py:20,51`, `fmd/verify/verifier.py:433-440` |
| `verify.max_usd_per_run` | 0.05 | keep | Paid-provider guard only; `usd_cap` is 0 for the local provider, so it cannot stop free verification. Inert in v1 (no pricing) and documented as such. | `fmd/verify/policy.py:62-70` |
| `verify.repair_attempts_per_claim` | 1 | keep | Matches the implemented behaviour (exactly one single-field repair, then reject), so the declaration is right even though the policy class does not read it yet - wiring it is a code fix outside this scope. | `fmd/verify/verifier.py:25-29, 538-540` |
| `verify.pricing/cost_model` | 0/0; 900 in / 120 out | keep | Inert while the verifier is local and free; the estimate only drives a priced provider's cap. It is a rough estimate (the v3 prompt alone is 7.6 kB) and must be re-measured when a paid verifier is priced. | `fmd/verify/policy.py:46-87` |
| `embed.provider/model/dim` | sentence_transformers / BAAI/bge-m3 / 1024 | keep | bge-m3 dense dimension is 1024; a mismatch is rejected, never truncated. | `fmd/llm/embeddings.py:109-153` |
| `embed.batch_size/device` | `${FMD_EMBED_BATCH:-32}` / `${FMD_EMBED_DEVICE:-cuda}` | keep | CUDA-only (invariant 11: a `cpu` request raises). Batch 32 is the documented default; when VRAM is short the env lowers the batch, never the device. Throughput is unverified (runbook §8.4) but 32 is a bounded default, not a claim. | `fmd/llm/embeddings.py:306-330, 456` |
| `embed.required/degrade_reason` | false / `embeddings_unavailable` | keep | The lexical mode is surfaced in every artifact (ER features, insight coverage, scorer mode), so this is an explicit heuristic, not a silent fallback. | `fmd/llm/embeddings.py:595-615` |

### retry and timeout (not values in this file)

| Value | Where | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| retry policy (`max_attempts`, `backoff_s`, `max_backoff_s`) | `config/pipeline.yaml:retry` | out of scope, unchanged | The task scoped `pipeline.yaml` out; the policy is loaded from there and validated (>=1 attempt, backoff bounds). | `fmd/orchestrate/retry.py:53-97` |
| HTTP read timeout | derived, no config key | keep | `llm_timeouts(max_tokens)` = `30 s + max_tokens/16` capped at 600 s, so the per-profile `max_tokens` audit above is also the timeout decision; there is no separate timeout knob to set. | `fmd/net/policy.py:939-961`, `fmd/llm/providers.py:249` |
| `top_p` / `seed` | absent | keep absent | No provider forwards them and no schema reads them; adding them would be a code change, and temperature 0 already gives deterministic decoding. | `fmd/llm/providers.py:308-315` |

### budgets

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `daily_usd` / `per_run_usd` / `hard_stop` / `cache` | 5.00 / 2.00 / true / true | keep | These are deployment policy caps. With v1's no-pricing rule no profile can accrue cost, so they cannot bind today; the real per-run bounds are `max_claims_per_run` and `max_windows_per_document`. `cache: true` is real and keyed by (purpose, prompt, input, model). Removing the caps would delete the guard for any future priced profile; keeping them with this note is honest. The scaffold `api -> mock` budget fallback (removed below) was the only thing that made `hard_stop` look weaker than it is. | `fmd/llm/router.py:387-404`, `fmd/config/models.py:574-585` |

### extract pools and slots

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `extract.concurrency` | 4 | **change → `${FMD_PARALLEL_SLOTS:-2}`** | 4 came from the commit where `-np` defaulted to 4; later measurement showed 4 slots OOM and moved the default to 2, but this pool was never revisited. The endpoint semaphore is the hard cap, so a wider document pool only queues behind the same slots while holding more documents' state and DB work. Reading the same env var as the server and the semaphore keeps the three from disagreeing (the value stays 2 by default). | `fmd/orchestrate/extract.py:143-180, 257-290`, `fmd/orchestrate/batched.py:409-428`, `fmd/llm/providers.py:320` |
| `extract.window_concurrency` | 2 | keep | Two windows per document can overlap on two slots; the size-aware scheduler clamps it to the phase's slot count (1 when the server is pinned to one slot), so it can never over-subscribe a reconfigured server. | `fmd/orchestrate/extract.py:277-281`, `fmd/extract/pipeline.py:685-700` |
| `extract.slots.total_context` | `${FMD_MAX_MODEL_LEN:-65536}` | keep | Measured: 64k is the served total that fits with 1,153 MiB free; 96k/256k do not. | `fmd/orchestrate/batched.py:432-450`, runbook §2.8.3 |
| `extract.slots.max_slots` | `${FMD_PARALLEL_SLOTS:-2}` | keep | Measured-safe slot count; must match the served `-np`. | `fmd/orchestrate/slots.py`, runbook §2.8.3 |
| `extract.slots.min_slots` | 1 | keep | The floor for a large document: one slot still gets the full 64k, which is the maximum the card can serve. | `fmd/orchestrate/slots.py` |

### chunking

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `enabled` | true | keep | Long documents must be read, not dropped; disabling it turns them into `context_exceeded`. | `fmd/extract/pipeline.py:354-404` |
| `chars_per_token` | 2.0 | keep | p10 of the measured density, i.e. the conservative fallback: it can only under-fill a window when the true density is higher. Never 4.0 (that over-filled ~25% and overflowed). | `fmd/extract/chunking.py:404-430`, decisions/document-reading-strategy.md §F3 |
| `tokenizer` | auto | keep | Uses the served GGUF vocab when it can be loaded (an approved CPU vocab-only exception, cpu-exceptions.md #3), else the conservative ratio; the choice is recorded as `token_source` in the chunk summary. `measured` would fail loudly in every offline test that has no GGUF. | `fmd/extract/tokens.py`, `fmd/extract/chunking.py:395-402` |
| `tokenizer_model` / `tokenizer_lib` | `${FMD_TOKENIZER_MODEL:-}` / `${FMD_LLAMA_CPP_LIB:-}` | keep | Deployment-supplied paths; `config/pipeline.yaml` exports them into stage processes (out of scope, verified by the chunking code reading the env). | `fmd/extract/chunking.py:368-369` |
| `prompt_headroom_tokens` | 2048 | **change → 4096** | The measured prompts (placement ~2.7k tokens, `placement_report@v7` 15.7 kB ≈ 3.2k at prompt density, `accreditation@v8` ~2.6k) exceed 2048; the envelope adds more. With the served tokenizer the real overhead is measured and the floor is harmless, but with `tokenizer: estimated` (or an operator using the measured 3.177 ratio as `chars_per_token`) 2048 under-reserves and a full window can overflow. 4096 covers the largest current prompt plus envelope while leaving 24,576 of the 32,768-token slot for document text. | `fmd/extract/pipeline.py:354-369`, `fmd/extract/chunking.py:354, 374-376`, runbook §9 |
| `output_tokens` | unset | keep | Defaults to the profile's max_tokens (4096, the served ceiling): a hard guard must reserve the maximum completion, not a hope. | `fmd/extract/chunking.py:348` |
| `overlap_tokens` | 1024 | keep | ~1 page at the measured density; guarantees a quote straddling a cut is whole in one window. Structural windows only overlap inside an oversized section, so this is not duplicated wholesale. | `fmd/extract/chunking.py:384-386`, `fmd/extract/chunking.py:469-477` |
| `min_window_chars` | 2000 | keep | ~630 tokens at p10: merges a tiny tail instead of paying a stub model call, only when the merge fits. | `fmd/extract/chunking.py:357` |
| `max_windows_per_document` | 24 | keep | An explicit decision (document-reading-strategy.md DR-6): a per-run cost guard with per-document coverage reporting (`chunk_budget_exhausted`, pages covered vs total) and a resume path for the tail. Raising it without a measurement would just move the truncation point. | `fmd/extract/pipeline.py:572-592`, `fmd/orchestrate/extract.py:586`, decisions/document-reading-strategy.md:163 |
| `window.strategy` | structural | keep | DR-1 (2026-12-09): pack whole sections/table blocks; fixed stepping is retired as the default. | `fmd/extract/chunking.py:469-477`, decisions/document-reading-strategy.md |
| `window.max_window_chars` | unset | keep | The token budget is the hard guard; a second char guard would be a redundant limit that could only shrink windows silently. | `fmd/extract/chunking.py:349-360, 389-393` |
| `dedupe.similarity` | 0.95 | keep | Exact span/context keys always merge. 0.95 additionally merges only same predicate + same row/section location + near-identical normalised values (SequenceMatcher); a lower threshold could collapse distinct values (e.g. `2024` vs `2025` is 0.75, but long values differing in one digit are ~0.86), and 1.0 would let normalisation variants double-count claims. | `fmd/extract/chunking.py:1410-1416, 1436-1487`, runbook §9 |
| `max_window_splits` | 2 | keep | Bounded recovery: parent → 2 children → 4 grandchildren, every split recorded; an unrecovered failure stays visible (invariant 11), never silently dropped. | `fmd/extract/chunking.py:370`, runbook §9 |
| `context_tokens` | unset | keep | Resolution to min(chunking block, served -c / slots, profile ceiling) is the correct rule and must stay live; writing a number here would shadow the served value. | `fmd/extract/chunking.py:319-347` |

### routing_rules

Old (scaffold, never re-decided; `git log -S routing_rules` = 145fb29 only):
`pdf_scan/pages_gt 30 → hard_pdf`, `pdf_text → bulk_extract`,
`purpose entity_adjudication → adjudicate`, `default → bulk_extract`.

Decision: **remove all four; `routing_rules: []`**.

* Only purpose-only rules are ever evaluated (`ModelRouter._routed_purpose`),
  and only when the purpose is not already a profile name. Every purpose is a
  profile name, so the entity rule is shadowed by the dedicated
  `entity_adjudication` profile; the doc-kind and default rules are not read
  by any code path at all.
* Extraction's tier → profile map is `packages/pipeline/fmd/extract/tiers.yaml`
  (out of scope), not this block.
* Keeping them would claim routing that never happens (e.g. that scanned PDFs
  go to a hosted vision model), which is worse than an empty list.

Evidence: `fmd/llm/router.py:321-340`, `fmd/programmes/classifier.py:433-455`.

### fallbacks

Old (scaffold, never re-decided): local/anthropic/gemini → api on
connection_error/timeout/json_schema_violation; api → mock on budget_exhausted.

Decision: **remove all four; `fallbacks: []`** (invariant 11).

* The router consults the table on any provider error (`router.py:266-275`);
  a hit silently switches model/vendor mid-run. Invariant 11 forbids exactly
  that: fail fast, surface the reason, and let the caller retry the same model.
* `api → mock` is worse than a model downgrade: it would replay committed
  fixtures as if they were answers. It is also dead in practice, because the
  budget check runs again at the top of the next loop iteration and raises
  `BudgetExhausted` before the mock provider is called (`router.py:214-218`).
* `allow_fallback: false` on `gapfill`/`verdict_live` is kept as an explicit
  per-profile statement even though the table is empty.
* Code support for the mechanism stays (tests exercise it with constructed
  configs); this decision is about what the registry declares.

## config/predicates.yaml

Audited all 101 predicate rows and 13 aliases.

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `version` | `2026-12-12.1` | keep | No row changed, so no bump. | `fmd/config/models.py:373-385` |
| `predicates.*.unit_kind` | per row | keep | Every value is one of the validated kinds (`fmd/config/models.py:362-370`) and agrees with the extraction schema that emits it (checked against all `FieldSpec` declarations). `percent` rows are stored as ratios, which is why `placement.rate`'s band is 0..1 and `_percent_value` multiplies by 100 for scoring. | `fmd/extract/validate.py:3040-3155, 4090-4145`, `fmd/score/sub_scores.py:298-305` |
| `predicates.*.component` | 7 components | keep | The set is exactly `weights.yaml:weights` (checked: no dangling component, no weight without a predicate). | `fmd/score/sub_scores.py:239-275` |
| `predicates.*.scoring.transform` | naac_grade, recognition_status, internship_hours, internship_months, seats | keep | Every named transform exists in `weights.yaml:transforms`, and all five are used. | `fmd/score/sub_scores.py:154-202` |
| `predicates.*.scoring` saturating/decay/margin scales | p25 ratio 1.0, departments 6.0, faculty 40.0, nirf rank 100.0, student work 20.0, support services 3.0, cutoff margin 10.0, eligibility margin 8.0, applicants/seat 10.0 | keep | Each is a modelled curve (saturating `100·(1−e^(−x/s))`, decay `100·e^(−x/s)`, margin `100·Φ(m/s)`). No measurement exists to justify a different scale, and changing one changes published scores, which AGENTS.md requires to be paired with a `weights_version`/`scorer_version` bump and an eval report diff - `weights.yaml` is out of scope here. Two observations for a later scoring pass: the two margin scales (10 vs 8) have identical meaning and should probably be one value, and the p25 ratio anchor puts "salary = cost of living" at 63 rather than 50 (scale 1/ln2 ≈ 1.44 would anchor it). Recorded, not changed. | `fmd/score/sub_scores.py:298-368` |
| `requires_denominator` | placement.rate, internship_to_offer_conversion_12m, registration_conversion_12m | keep | Rate claims without a cohort denominator are unscorable; enforced per claim. | `fmd/score/sub_scores.py:369-371` |
| `requires_period` | every money row | keep | Invariant: money always carries a period; a period-less money claim is rejected, never annualised by default. | `fmd/extract/validate.py:4005-4017` |
| `aggregate` | seats.total only | keep | Aggregate scope is verified explicitly and seats.total is never scored as a programme's admission signal. | `fmd/verify/verifier.py:640-655`, `packages/pipeline/tests/test_predicates.py` |
| `reject_patterns` | recognition_status, seats.total, placement.eligible_count | keep | Each encodes a known scope confusion (institution accreditation in a programme slot; institution-wide total; batch strength as eligible). Data, not a branch per predicate. | `fmd/extract/validate.py`, `fmd/verify/verifier.py` |
| `scope_terms` | placement.eligible_count | keep | A count the source never calls eligible is not an eligible count. | `fmd/verify/verifier.py:640-655` |
| `aliases` | 13 | keep | All targets exist, none shadows a canonical name, and each is a declared legacy spelling. | `fmd/config/models.py:373-385`, `packages/pipeline/tests/test_predicates.py` |

Silently deferred in this file: 18 predicates are referenced nowhere outside
`predicates.yaml` (`nabl_accredited_lab`, `nabh_hospital`,
`departments_rotated`, `lab_equipment_verified`, `autonomous_status`,
`faculty_count`, `nirf_rank_institution`, `loan_terms_published`,
`subsidy_eligible`, `collateral_free_available`, `student_work_legal_hours`,
`city_safety_index`, `hostel_available`, `gender_safety_measures`,
`support_services_count`, `review_aspect_safety`, `cutoff_pct`,
`applicants_per_seat`). They are forward vocabulary with no producer yet, so
their components can never be scored. Kept: the registry is the contract and
the adapters will emit them; deleting them would silently shrink the vocabulary.
This is recorded as a coverage gap, not a config error.

`adjudication.*` field specs exist in the adjudication schema but not in this
registry. That is correct: adjudication verdicts are not persisted as claims
(`ExtractPipeline._adjudicate` returns verdict dicts), so they need no
predicate row.

## Bands registry (`packages/pipeline/fmd/extract/bands.yaml`)

There is no `config/bands.yaml`; `Bands.load()` reads
`fmd/extract/bands.yaml` (`fmd/extract/validate.py:116,168-200`). Audited all
26 bands, 10 currencies and 11 units.

| Value | Decision | Rationale | Code evidence |
|---|---|---|---|
| `currencies` | keep | INR is the v1 scope; the others are plausible printed currencies for fee/salary documents and a currency outside the list is rejected, never coerced. | `fmd/extract/validate.py:4020-4028` |
| `units` | keep | Declarative vocabulary (the eval's unit normaliser reads it). It omits `boolean`/`semesters`, but counts are stored as `count` so nothing needs them; the list is not a validation gate. | `fmd/eval/metrics.py:43-60` |
| `bands` (26) | keep | Each is a sanity limit, not an expected range: wide enough for a legitimate private-medical/MLT fee (10 crore ceiling) or a 96-month programme, tight enough to catch a zero/parse-garbage salary (min 1000) or a 100k-month rent. `placement.rate: 0..1` matches the ratio storage (verified). `placement.eligible_count: min 1` is kept deliberately: a zero-eligible cohort cannot produce a meaningful rate, and admitting it would let a 0/0 rate score as 0 %; the absence of a rate is the honest representation. Any band rejected value is recorded as `out_of_band`, never clamped. | `fmd/extract/validate.py:4099-4125` |

## config/ablation.yaml

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `version` | "1" | keep | Shape unchanged. | `fmd/eval/ablation.py:100-140` |
| `roles.*.model_profile` | extract→bulk_extract, verify→verify, nlp→nlp_rubric, embed→embed | keep | Every target exists in models.yaml (cross-checked at load). | `fmd/eval/ablation.py:143-200` |
| `profiles.baseline.extract` | local / gemma / UD-IQ4_XS / placement_report/v3 | **prompt_version → all current family refs**; rest keep | The extract role spans every family (accreditation, curriculum, ...), so one family at v3 misstates what produced the outputs and hides a prompt bump from the confound check. Provider/model/revision match the registry defaults. The string is a snapshot and must be updated on a prompt bump. | `fmd/extract/prompts/__init__.py:51-64`, `fmd/eval/ablation.py:287-290` |
| `profiles.baseline.verify` | local / gemma / UD-IQ4_XS / v3 | keep | `verify@v3` is the current prompt and matches models.yaml. | `packages/pipeline/fmd/verify/prompts/verify/v3.md` |
| `profiles.baseline.nlp` | gemini / gemini-2.5-flash / served-alias / none | keep | Matches the registry default; no versioned prompt exists. | `config/models.yaml`, `fmd/eval/ablation.py` |
| `profiles.baseline.embed` | sentence_transformers / BAAI/bge-m3 / main / none | keep | `main` is unpinned because the exact hub commit cannot be resolved offline and the model is not cached on this host; the real ablation must record whatever revision the deployment loaded. Pinning an invented hash would be worse. | `fmd/llm/embeddings.py` |
| `profiles.mock.*` | mock/replay/committed-fixtures, extract prompt_version → current refs | **prompt_version → all current family refs**; rest keep | Same reason as baseline; both sides must carry the same label or the documented `--base baseline --candidate mock` example trips the confound check. A successful replay implies its fixtures match the current prompt hashes, so the label is accurate when the run succeeds. | `fmd/eval/ablation.py:287-290` |

## Out-of-scope findings (recorded, not fixed)

1. **NAAC grade truncation (code bug).** `_GRADE` in
   `fmd/extract/validate.py:456` is `\b(O|A\+\+|A\+|A|...)\b`; the trailing `\b`
   makes `A++`/`A+`/`B++`/`B+` fail and the shorter alternative wins, so `A+`
   is stored as `A`, `A++` as `A`, `B+` as `B`. The `naac_grade` transform then
   scores the wrong band (e.g. A+ 90 → A 80). Fix: anchor the grade at the end
   without requiring a word boundary after `+` (e.g. `(?:O|A\+\+|A\+|A|...)(?!\w)`).
2. **weights.yaml thresholds** (`min_claims_for_score: 1`,
   `min_claims_for_confidence: 5`, `single_claim_interval_half_width: 25`,
   evidence tiers) are out of scope; they are the "predicates thresholds" the
   task named. They are coherent with the interval-widening code
   (`fmd/score/sub_scores.py:493-545`) but need their own decision pass.
3. **Endpoint semaphore is sized once.** `_ENDPOINT_SLOTS` keeps the first
   capacity seen for a URL (`fmd/llm/providers.py:194-208`), so a mid-run
   `-np` change by the size-aware scheduler is not reflected in the client
   limiter (it stays at the boot value: safe, but not exactly aligned).
4. **ER adjudication chain.** `config/er.yaml` `fallback_purposes: [adjudicate]`
   is a sequential fallback outside this scope; it only triggers on
   `ProfileUnresolved`, not on a provider error, so the fallback is mostly
   inert (`fmd/er/decide.py:205-235`).
5. **`VLMAdjudicator` defaults to the retired `ocr_vlm` purpose**
   (`fmd/extract/pdf.py:208-225`), so `adjudicate=True` would raise
   `ProfileUnresolved` unless a purpose is injected.

## Verification

* `uv run ruff check .` and `ruff format --check` on the changed files.
* `.venv/bin/python -m pytest -q` (offline, `--mock`, no network).
* `DATABASE_URL=postgresql://fmd:fmd@127.0.0.1:5433/fmd .venv/bin/python -m pytest -q`
  (DB-backed tests).
