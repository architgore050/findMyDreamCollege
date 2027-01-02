# Gaps & Full-Solution Backlog

Everything v1 deliberately does **not** do, ordered by how much it blocks the original vision. Future agents: pick from here, do not silently expand v1.

**Legend:** `P0` needed before the tool is useful to a stranger · `P1` needed for the full original brief · `P2` scale/polish · `BLOCKED` needs data/access we do not have.

---

## 1. Geography

| ID | Gap | Why it matters | Pri | Notes |
|---|---|---|---|---|
| G1.1 | v1 is India-only | Original brief wants global scoring | P1 | Architecture already country-scoped; add adapters, not forks |
| G1.2 | Tier B country adapters | Cheap value plays: Philippines, Malaysia, UAE/Saudi, South Africa | P1 | Each needs: regulator, programme inventory, licensure gate, CoL city basket |
| G1.3 | Tier C: AU/CA/UK/IE/NZ/US | High-outcome destinations inside the ₹15–35L band | P1 | Best public data exists here: QILT, HESA Graduate Outcomes, College Scorecard |
| G1.4 | Tier D: DE/NL/Nordics | Low tuition but language-gated for MLT | P2 | Filter by medium-of-instruction, not country |
| G1.5 | Country welcome / visa reality scoring | Original brief requirement; not implemented | P1 | Needs: visa grant rates for Indian students, post-study work rules, PR pathways, MLT shortage-list status |
| G1.6 | Country onboarding checklist | Adding a country is more than YAML | P2 | Write `docs/adding-a-country.md` before G1.2 starts |

## 2. Outcomes data

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G2.1 | No verified salary microdata | P25 salary is `modelled`, not measured | BLOCKED | Best proxies: EPFO establishment records, NIRF DCS public mirrors, RTI |
| G2.2 | No registration-conversion data | The strongest honest outcome metric | BLOCKED | Depends on state registers going live + public (NCAHP 2026 rollout) |
| G2.3 | Internship stipend compliance unknown | Materially changes net cost | P1 | Needs per-college policy extraction; frequently unpublished |
| G2.4 | Employer-verified placement | Defeats gaming best | P2 | Requires partnerships; long-term moat |
| G2.5 | Multi-year trend mining | Single-year snapshots hide manipulation | P1 | Crawl historical placement PDFs; compute YoY deltas |
| G2.6 | Hospital tie-up mapping | Best proxy for clinical training quality | P1 | NABH/NABL proximity is a weak proxy; distance + bed count + pathology staffing is better |

## 3. Admissions & exams

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G3.1 | Exam calendars are partial | Only state counselling cycles covered in v1 | P1 | Need: university-level tests, CUET, per-state paramedical notifications |
| G3.2 | No live registration-status verification | TTL-based staleness only | P1 | Requires per-exam adapters; some portals are JS + captcha → `unknown` by design |
| G3.3 | No past-paper linkage | Original brief requirement | P1 | Curate public repositories; never mirror copyrighted papers — link only |
| G3.4 | Qualitative self-assessment unused | Most Indian MLT admissions ignore extracurriculars | P2 | Keep the input; show "not applicable here" rather than faking a score |
| G3.5 | No cutoff-history model | `admission_realism` needs real cutoff distributions | P1 | Mine 3 years of state counselling cutoff PDFs |
| G3.6 | No "chance of admission" calibration | Would be the most requested feature, easiest to get wrong | P2 | Needs labelled outcomes; ship dominance instead until then |

## 4. Cost & financing

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G4.1 | Overseas loan products unscored | PM-Vidyalaxmi excludes foreign universities; NBFC terms differ structurally | P1 | Separate `financing_scope` axis: domestic vs overseas |
| G4.2 | No lender sanction-rate data | Published terms ≠ access | BLOCKED | Would need lender partnerships or FOI |
| G4.3 | CSIS eligibility for BSc MLT unresolved | Materially changes DSR for low-income families | P1 | Track per-lender checklists; mark `conditional` |
| G4.4 | Fee-regulator coverage is partial | Tuition sometimes `modelled` | P1 | Only MH/RJ/KL/TN/MP have usable orders; other states = estimate |
| G4.5 | Equipment/consumable costs unpublished | Under-reported line item | P1 | Mine college prospectuses + student mentions; label `modelled` |
| G4.6 | Scholarship inventory shallow | NSP + state schemes + institutional waivers | P1 | Needs per-state NSP scrapers |
| G4.7 | No FX hedging guidance | FX bands exist, advice does not | P2 | Product decision, not pipeline |

## 5. Data platform & operations

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G5.1 | No deployment | v1 is local docker only | P1 | Target: VM for pipeline/GPU, managed Postgres, object storage for snapshots, Next.js on Vercel |
| G5.2 | No public read-only DB/API | User wants a world-readable DB | P1 | Ship dumps + read replica + rate limits before opening it |
| G5.3 | No public data dump / versioning | Reproducibility + trust | P1 | Nightly Parquet export + immutable release tags |
| G5.4 | No auth or tenancy | Public tool, but review console must be protected | P1 | Minimal: single admin token for write paths |
| G5.5 | No scheduled crawling | v1 is manual `make crawl` | P1 | Cron + per-source cadence from the registry |
| G5.6 | No observability | Crawl yield, block rates, cost per claim | P2 | Metrics into Postgres first; dashboards later |
| G5.7 | No backup/restore rehearsal | Snapshots are the crown jewels | P1 | Test restore before any public launch |
| G5.8 | No legal review of scraping posture | robots-compliant, but still a risk | P1 | Document policy; honour takedowns; publish exclusion list |

## 6. ML/NLP quality

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G6.1 | No hierarchical model | v1 uses heuristics + shrinkage | P2 | Replace shrinkage without schema change, per doc 02 research |
| G6.2 | No learned ranker | No labels yet | BLOCKED | Requires multi-year outcomes + human panel |
| G6.3 | Devanagari OCR is shaky | Docling silently drops rows on merged-cell tables | P1 | RapidOCR Devanagari rec is wired and the per-script confidence floor is configurable (`min_box_confidence_devanagari`, default = global). The floor sweep is DONE (2026-12-13, runbook §3.8.1): 0.7 KEPT — lower floors recovered no verbatim multi-character box and chrF++ never improved. Remaining: the PP-OCRv5-vs-PaddleOCR-VL-1.8 engine choice; mandatory VLM audit pass on 1% sample; row-count reconciliation |
| G6.4 | Review corpus is thin | Few MLT-specific reviews exist | P1 | Widen sources: Reddit, Quora, YouTube transcripts, Telegram (public), LinkedIn posts |
| G6.5 | No astroturfing model beyond heuristics | Duplicate/burst detection only | P2 | Needs labelled spam set |
| G6.6 | No multilingual corpus | Hindi/Marathi/Tamil mentions ignored | P2 | bge-m3 covers embeddings; extraction needs prompt variants |
| G6.7 | Insight selection is greedy | Good enough, not optimal | P2 | Submodular maximisation would be a strict improvement |
| G6.8 | No causal claims | Correctly avoided in v1 | — | Do not add without experiment design |

## 7. Product surface

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G7.1 | No saved comparisons / shareable links | Core UX for family decisions | P1 | Stateless URL encoding, no accounts needed |
| G7.2 | No PDF/print dossier | Families share documents | P1 | Server-rendered report with provenance appendix |
| G7.3 | No alerts | Deadlines move | P1 | Email/Telegram on registration-window changes for saved programmes |
| G7.4 | No mobile layout | Most Indian users are mobile-first | P1 | Responsive first; native later |
| G7.5 | No Hindi/regional UI | Access barrier | P2 | i18n scaffolding early, translations later |
| G7.6 | No explainer content | Users do not know what DSR₂₅ or P25 means | P1 | Glossary + inline tooltips, plain language |

## 8. Trust & governance

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G8.1 | No correction/dispute channel | Universities and students must be able to contest | P1 | Public issue template + claim-level dispute flag |
| G8.2 | No data-source takedown log | Legal hygiene | P1 | Append-only exclusion registry |
| G8.3 | No versioned public methodology page | Trust depends on it | P1 | Generate from `config/weights.yaml` + scorer version |
| G8.4 | No privacy policy / DPDP posture | Profile data is personal | P1 | v1 stores nothing server-side; keep it that way until needed |
| G8.5 | No audit of prior-agent claims | Docs contain estimates | P2 | Golden set is the mitigation; cite it in methodology |

---

## Explicitly rejected (do not build)

- Scraping login-walled NIRF DCS, job portals, or paywalled review sites.
- CAPTCHA solving or proxy rotation to defeat protections.
- LLM-generated final scores.
- Single-number "best university" rankings without intervals.
- Imputing placement data for programmes that publish nothing.
- Treating internships as placements.
- Hardcoding any applicant's country, budget, intake year, or exam list.

## 10. Pipeline orchestration platform (v1/pipeline-platform, 2026-11-30)

Implemented: `fmd pipeline run|insights`, `config/pipeline.yaml`, NDJSON event
log + manifest + raw child logs, stdlib live view, offline insights and a thin
`scripts/pipeline_insights.py` wrapper. Full design in doc 21. These are the
deliberate deviations/limits, recorded here per AGENTS.md:

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D21.1 | Named `e2e` chain is `crawl,ingest,plan,acquire,extract,gapfill,verify,score`; the old driver's `programmes`, `coverage`, `golden`, `failures`, `metrics` stages are in `e2e-full` | Keeps the short chain honest about what produces a shortlist; gates remain separately runnable. `ingest` runs after `crawl` (the inventory documents it reads are fetched there) so a fresh database gets entities/aliases/domains before `plan` links against them, exactly like the worker loop | Both chains are registry data, not code |
| D21.2 | Only `acquire` emits per-document progress lines today | Our other stage CLIs print a single summary JSON at completion | Their live view legitimately shows `awaiting first progress event`; counts are still real, never fabricated |
| D21.3 | Restart count comes from repeated stage ids in the run chain, not a dedicated `stage.restart` event | A repeat is unambiguous in the plan and needs no extra event | `LiveView` accepts `stage.restart` if a future emitter adds it |
| D21.4 | Resource idle is defined as utilisation < 5 % over samples that carry a value | Keeps UNKNOWN out of the fraction; absent GPU tools record null | Uses `fmd.obs.metrics` probes, no nvidia-smi code in the orchestrator |
| D21.5 | The old driver's `queue-targets` step (an external `/tmp` script) is not registered | It was a user-machine path, not a repo stage | Add a registry stage only if a committed equivalent exists |
| D21.6 | No Makefile target was added for the new commands | The platform is opt-in and its commands are documented in doc 21; `make test`/`make lint` already cover code | AGENTS.md common commands updated with the two `fmd pipeline` forms only |
| D21.7 | Adapter progress is opt-in and counters-only: only adapters declaring `progress_sink` emit it (first: `institution_site`) | Streaming raw page content would leak untrusted URLs, anchor text, headers or ladder errors into the event log; every request still goes through the same polite ladder | Emits integer `adapter.*` counters as `adapter_progress`; `crawl_ref` stays the ledger stream and the final summary still wins (doc 21 §4) |

## 11. Logs manager quality stats (2026-12-03)

Implemented: `fmd.orchestrate.logs_manager` computes + persists per-run aggregate
quality stats (not-cached count + exact reason, T3 count + anomaly reasons,
value-level UNKNOWN count, structured abstain flags by reason, per-tier counts,
pages, pages/s, VRAM peak, phase-1 crawl insights, and an incident-artifact
index). Durable stores: a JSONL report
under `<run_dir>/logs/quality-stats.json` + `incidents/<incident_id>.json` (always)
and an optional `pipeline_run_quality` row (migration 0014) when a database is
reachable. `fmd pipeline insights` reads and renders the block (and `--fail-on`
accepts `not-cached`/`t3`/`unknown`). The pipeline writes it best-effort just
before `run.end`. These are the deliberate limits, recorded per AGENTS.md:

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D22.1 | Not-caching is recorded + counted as a quality-signal failure, not a hard run-fail | A T0/T2b/empty parse legitimately does not cache; failing the whole run would be wrong, but silently dropping the reason is the defect this fixes | `acquire` copies `store_refusal`/`not_cacheable_tier`/`tier`/`fallback_from`/`ocr_anomaly`/`needs_review`/`is_empty` into the outcome + a `not_cached:<reason>` counter |
| D22.2 | VRAM peak comes from `resource.sample` events, not compute-metrics JSONL | The run dir's own event log is the durable, self-contained source; compute-metrics is keyed by a separate per-process run_id | Peak `vram_used_mib` across samples; UNKNOWN (null) when no sample carried a value |
| D22.3 | Incident snapshot bytes are referenced, not copied | The store may be offline/elsewhere at analysis time; copying bytes would duplicate the object store | `artifact_refs.snapshot_bytes_path` resolved from `FMD_SNAPSHOT_DIR` when present, else an explicit `snapshot_bytes_reason` (never a silent null) |
| D22.4 | T3 was previously mislabeled `skipped`/`already_extracted` | The skipped branch predated the T3 review path; `result.needs_review`/`result.review` were unread | `extract` now records `outcome: t3` + `t3_reason:<anomaly>` and emits no claims |
| D22.5 | Quality stats are written best-effort and never mask the run verdict | Observability must not fail a healthy run (cleanup/metrics are best-effort) | A store failure emits a `quality.stats status=error` event; the run result is unchanged |

## 12. Document-kind scope, recognition scope and aggregate discipline (2026-12-09)

Measured on a real run: ~200 of 250 UNKNOWN field values came from documents
assigned a programme-scoped family they cannot satisfy (NIRF/IQAC/annual
reports, multi-programme prospectuses); 12/12 verifier rejections were correct
but 5 quoted true institution-level NAAC/UGC facts with no institution-scoped
predicate; and two institution-wide numbers were accepted into programme slots.
The fix is content-based, not source/URL-based:

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G12.1 | A discovery family hint could put an institution report into a programme family | A hint is a reference, not a declaration; the document's cover identity is stronger evidence | P0 | `fmd.plan.rules.document_scope` + `DocumentPlanner._scope_gate`: institution reports admit only `ScopeRules.institution_families`; a registry-declared family is still never reconsidered |
| G12.2 | A multi-programme fee table could not attribute its amounts to one programme | `fee_structure` has no programme-identifying field, so per-programme amounts collapsed onto the institution | P0 | `programme_table_rows` counts programme-labelled numeric rows; `>= multi_programme_min_rows` on a non-attributable family abstains (`multi_programme_document`). Institution-wide fee sets (no programme-labelled rows) still extract |
| G12.3 | Recognition status was programme-scoped while NAAC/UGC documents are institution-level | The verifier was right to reject a programme claim built from an institution certificate, but the fact was then lost | P0 | New `accreditation.institution_recognition_status` (+ `accreditation@v3`); `body`/`valid_until` descriptions now state their scope follows the record. Follow-up: the programme field declares NAAC/UGC/2(f)/12(B) as `reject_patterns`, so the model cannot accept institution wording there; the institution field accepts it. **Closed (2026-12-17):** programme materialisation consumes institution recognition too — `accreditation.institution_recognition_status` (normalised by `fmd.recognition`) and `accreditation.naac_grade` are inherited into `programmes.recognition_status` for every programme of the institution, the proving claim id stays in `field_sources`, and the score's mandatory recognition insight reads the institution predicate. Absent/unreadable evidence stays UNKNOWN (never 0/50) |
| G12.4 | `seats.total` was scored as `admission_realism` | An aggregate across programmes/institutions is not a programme's admission signal; it inflated a specific programme's sub-score | P0 | `component: null` + `aggregate: true`; verifier requires aggregate wording for a supported aggregate verdict. `seats.intake` still scores. Follow-up: `seats.total` is a PROGRAMME total only — an institution-wide Total row ("Total 195" while MLT is 20) is rejected as a different scope, and `seat_matrix@v7` stops emitting it |
| G12.5 | A batch strength could be accepted as `placement.eligible_count` | Batch strength is the whole class, not the placement-eligible cohort, and inflates the rate denominator | P0 | Registry `reject_patterns` (config data) are enforced by the verifier even when the model says supported. Follow-up: `scope_terms: eligible` requires the source (or its row/column label) to call the count eligible, so a bare "538 Postgraduate" class count is rejected |
| G12.6 | Verifier repair re-judged the same claim blindly | 11/12 measured repairs upheld the first verdict: the second call repeated the broad field question and could not learn anything new | P0 | Repair now carries a NARROWER QUESTION derived from the registry description + scope metadata; when the deterministic scope guard already decides the claim, repair is skipped entirely (bounded, one call at most) |
| G12.7 | A legislative establishment clause, a passed Bill, a curriculum authority or a class count could reach the verifier as accreditation body/status or as the eligible denominator | All 7 measured rejections on the scale-50 run were correct verifier verdicts over wrong extractions: the extractor produced quotes that resolve but are not the field's evidence, spending 4 repair calls | P0 | `accreditation@v6` names the measured shapes and requires a recognition field to quote a record (body or status wording), never a mention; `placement_report@v6` requires the eligible denominator to be the count the source calls eligible and to abstain when an aggregate table is ambiguous. Schema backstops: `FieldSpec.quote_requires`/`quote_rejects` reject the same shapes at extraction (`quote_rejects:accreditation.*`, `quote_requires:placement.eligible_count`), and `body_without_a_record` rejects a body whose attempted grade/status/validity record all failed. Verifier untouched; its six testable shapes are pinned in `verification_rejections_v1`, all seven in `fixtures/extract/verification_rejections.json` |
## 12. Structured abstain flags (extract, 2026-12-09)

A null field used to be one undifferentiated UNKNOWN. It now carries a
structured `abstain` flag with a closed reason vocabulary, so a run can separate
**source** faults (`not_in_source`), **conversion/window** faults
(`not_visible`), **out-of-scope documents** (`not_requested`) and **prompt/model**
faults (`extraction_failed`). The flag is metadata: it never becomes a value, a
unit or a claim, and UNKNOWN stays a first-class value (the field is still
counted in `unknown`). Flags are persisted in `extractions.structure_json`
(`flags`, `flags_by_reason`), counted into the run summary
(`abstain_reason:<code>`, `abstain_unflagged`), and aggregated by the logs
manager into `abstain_flags.by_reason` + one `abstain_flag` incident per field
carrying the input quote, pages examined, chunk window and model output.
`fmd pipeline insights` renders the split. Limits, recorded per AGENTS.md:

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D12.1 | `abstain` is a field of `ExtractedField`, not a separate document-level list | `FamilyDocument.validate_schema` requires `SPECS` to mirror the model fields exactly; a sidecar list would be a second contract to keep in sync | The flag is optional, so old prompts/payloads stay valid; new prompt versions teach it |
| D12.2 | `reason_code` is required inside a flag; `field` is always overwritten by the pipeline | The model knows the reason, not the authoritative outer key; trusting a repeated name could mis-attribute a flag | `AbstainFlag(extra="forbid")`; unknown reason codes fail validation |
| D12.3 | A flag is read only for a null field | A quote is evidence; a contradictory flag must never suppress or replace it | The contradiction is logged and the quote claim proceeds |
| D12.4 | Silent nulls remain countable as `abstain_unflagged` | If a prompt stops emitting flags, the aggregate must show it instead of looking clean | UNKNOWN is unchanged; flags refine it, never replace it |
| D12.5 | No snapshot bytes are copied into flag incidents | Same reason as D22.3: the store may be offline at analysis time | Incidents embed the input quote, pages examined and model output; `artifact_refs.extraction_structure_ref` points at the persisted flags |
| D12.6 | All seven families got a new prompt version (old files kept) | The abstain contract is in the system prompt; bumping is what makes resume re-extract under the new contract | Prompt history stays contiguous v1..vN; the recorded replay fixtures were re-keyed under the new prompt hashes (their responses stay valid: `abstain` is optional) |
### Context size vs extraction failures (2026-12-09)

`quality-stats.json` schema 2 adds a `context_failures` block: one record per
document (document/snapshot id, content type, pages, context tokens with an
explicit `token_source: measured|estimated`, windows, UNKNOWN values, rejected
claims by reason, abstain and T3 flags by reason, verified/unverified/
verification-rejected, and failures/claims per 1k tokens) plus an aggregate per
context-size bucket (`<8k`, `8-32k`, `32-64k`, `64-128k`, `128k+`, `unknown`).
It is written to `<run_dir>/logs/quality-stats.json` and
`<run_dir>/logs/context-failures.jsonl`, mirrored in `pipeline_run_quality`, and
rendered by `fmd pipeline insights`. Why: a document count ("94% of docs fit
64k") is not a value count; annual-report-sized documents may hold most of the
extraction value and most of the failures.

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D22.6 | `token_source` is `measured` only when the served GGUF tokenizer is available on CPU (`FMD_TOKENIZER_GGUF`/`FMD_VLLM_MODEL` + `llama_cpp`); otherwise `estimated` (chars/4) or UNKNOWN | Token-accurate counting must not fabricate precision, and counting tokens must never start a GPU job | `context_source` records where the footprint came from (`run_dir.input_chars`, `document_context.text`, `document_context.context_tokens`, `unavailable:<reason>`) |

## 8. Parse-cache scope (wave v1-w3, 2026-11-21)

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G8.1 | T2 parse cache covers in-process RapidOCR only | qwen3vl/paddleocr engine versions are only knowable by asking the service; caching under an unpinned identity would alias a service-side model swap | P1 | Cache key pins {engine, engine_version, model_ids}; device excluded. To cache HTTP engines, `/extract` must report model identity first (backend change). Refusals recorded as `t2_engine_fingerprint_unavailable`. |

## 9. Container GPU access (2026-12-02)

Deviation from the pipeline image's earlier CPU-only design (brief §15): the
`fmd` CLI runs acquisition in-process, so `acquire --device auto` needs the card
inside the container, not just on the host.

| ID | Gap | Why | Pri | Notes |
|---|---|---|---|---|
| G9.1 | Pipeline image is now CUDA-based | Docling (`torch`) and RapidOCR (`onnxruntime-gpu`) both need a GPU; invariant 11 forbids a silent CPU downgrade, so a host-only GPU would make in-container acquire fail hard | P0 | `infra/Dockerfile.pipeline` builds on `nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04`; `uv export` no longer filters `nvidia-*`/CUDA wheels and torch is the CUDA build. `api` and `worker` reserve the GPU via `deploy.resources.reservations.devices`. |
| G9.2 | Host prerequisite is out of repo | The NVIDIA container toolkit cannot be installed by the repo build | P0 | One-time host step: install `nvidia-container-toolkit`, run `nvidia-ctk runtime configure --runtime=docker`, restart Docker. Until then compose fails with `could not select device driver ""`. |
| G9.3 | In-container phased server control is not wired | The stop/start controller calls `scripts/serve_local.sh` for the host LLM server | P2 | Run in-container acquisition with the LLM server already stopped and `FMD_SERVER_CONTROL` unset/off, or delegate phased runs to the host CLI. Not changed here. |
| G9.4 | Host venv cuDNN is not on the dynamic loader path | torch's `nvidia-cudnn-cu13` wheel ships only `libcudnn.so.9`; ONNX Runtime's CUDA provider `dlopen("libcudnn.so")` at the first Conv node, so a session can be *created* and still fail at inference | P0 | Fixed 2026-12-02: `fmd/orchestrate/cuda_env.py` creates the unversioned symlink and the phased parent passes an `LD_LIBRARY_PATH` containing that directory to the `acquire --no-phased` child. Validated on doc 1147 (182 pages, 90.8 s CUDA, rc=0). Extended 2026-12-14: Phase B converts in the parent process, where `LD_LIBRARY_PATH` cannot apply (the loader reads it at process start), so `cuda_env.ensure_cudnn_loaded` preloads the library with `ctypes` at the single in-process RapidOCR session-construction site (`build_rapidocr_runner`): ORT's `dlopen("libcudnn.so.9")` then resolves the loaded SONAME. A preload failure is `ocr_runner_failed` with its cause, never a CPU run. Extended 2026-12-16: the batched Phase-B bridge now converts in the same short-lived acquire child as the cycles (its CUDA context dies before the text-model restart, which is what failed drained13g at 14.98/15.00 GiB); the fused extract still converts in-process, so the ctypes preload remains. |
| G9.5 | Phased child ignored parent acquisition scope | `--snapshot-ids`/`--pages` were applied to the parent plan but not forwarded to the `--no-phased` child, which re-queried its own queue | P0 | Fixed 2026-12-02: `Orchestrator._child_scope_args` forwards both; pinned by `test_child_argv_forwards_snapshot_scope_and_page_budget`. |


## 12. Extraction resume key, supersession and CUDA-window gating (2026-12-08)

Implemented: `SnapshotsRepo.list_extractable` filters on the same
`(tool_version, prompt_version, model)` resume key the extractor's
`_already_extracted` applies; `--force` drops the key but orders
never-extracted snapshots first; a re-extraction links the snapshot's older
active claims for the same `(entity, predicate)` to the new extraction's claims
via `superseded_by`; and a batched cycle stops/restarts the LLM server window
only when a cache-missing document may need a CUDA tier (decided by a T0 probe
before the window opens). These are the deliberate limits, recorded per
AGENTS.md:

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D23.1 | The window decision probes each cache-missing PDF with T0 before the cycle | The tier that needs CUDA is only knowable after a T0 parse; a probe that cannot decide opens the window (conservative, invariant 11) | T0 parses are cached since §15, so the probe's parse is reused by the conversion instead of read twice; a T0-only batch pays no server stop/restart (measured ~14 s + ~18 s) for 0.143 s of conversion |
| D23.2 | Supersession covers predicates present in the new extraction only | Invariant 8 is append-only: a predicate the new extraction no longer emits leaves the old claim as the only evidence | A predicate-level retraction would be a separate, explicit operation |
| D23.3 | The model is part of the resume key only when every extracting tier resolves to one model | Before the parse the tier is unknown; guessing a per-tier model would silently skip or redo work | `resume_model_for` returns `None` when tiers route to different models; tool + prompt still resume |
## 12. Bounded retries instead of permanent parks (2026-12-10)

Implemented: `retry_state` (migration 0015) is a durable retry ledger for the
three failure classes that used to end in a human-only park: acquisition
failures (`document`/`acquire`), failed or uncovered chunk windows
(`snapshot`/`extract`) and planner abstentions (`document`/`plan`). Failures
record `attempts`, an exponential `next_retry_at` and a `max_attempts` bound;
success deletes the row; queues skip a subject that is backing off or
exhausted. `fmd plan --retry-abstained` (registered as the `plan` pipeline
stage) drives the abstention retry path. Legacy
`acquisition_deferred_large_scan` parks are requeued by the migration when no
human has reviewed them.

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D23.1 | Attempts are per subject+stage, not reset on partial progress | A retry that fixes one window but leaves another failing is still not done; resetting on any progress would let a slow document retry forever | The budget is per tool version; a config change (e.g. higher window cap) is the operator's lever, and `--force` is the explicit unplanned override |
| D23.2 | A capped chunk plan is retried like a failed window | `chunk_budget_exhausted` leaves text uncovered; retrying is only useful if the cap changed, but the backoff gives an operator time to change it and the bound stops the loop | After `max_attempts` the document is parked `extract_retry_exhausted:<reason>` |
| D23.3 | Pre-existing `acquisition_failed:*` parks are not auto-requeued by the migration | They were parked by the old permanent-park code and may be genuine host limits; un-parking them silently would replay known-bad work | Only the 4 producer-less `acquisition_deferred_large_scan` rows are requeued; a human can link the others and the retry ledger starts fresh |
| D23.4 | Human review clears the ledger but is never overwritten | `review_link_entity`/`review_mark_not_applicable` delete the document's and its snapshots' retry rows; later machine failures re-park only when the budget is spent and `review_audit` has no document decision | The audit trail is the override authority, checked by `DocumentsRepo.has_human_review` |

Follow-up (2026-12-15, cycle idempotency): the ledger is now honoured by every
planning-pass candidate, not only the `--retry-abstained` set. A row in backoff
is counted `skipped_backoff` and not read; an exhausted row is parked
`needs_review` with its last reason (`parked_exhausted`); a non-terminal
phase-B outcome (abstained, needs_review, awaiting text) records an attempt
while `linked` / `not_applicable` settle it. Inventory ingest is idempotent per
(document, extractor version, snapshot sha) through `document_ingests`
(migration 0024): a re-run reports `skipped_already_ingested` instead of
re-parsing the same payload, and a new snapshot or extractor version
re-ingests.

Follow-up (2026-12-15, retry is for host conditions only): a terminal content
verdict is settled instead of retried. `not_mlt_relevant`, `no_mlt_programme`,
a resolved `no_plausible_family` (the signals were read; a text-probe error is
still an attempt), `ambiguous_family` and any already-parked reason
(`needs_review`, `t3_needs_review:*`) keep their recorded
`documents.plan_state` / `plan_reason`; only host conditions (missing text,
acquisition failure, budget, OOM, failed chunk window) buy a backoff slot.

Follow-up (2026-12-16, settled verdicts stay settled): clearing the attempt row
on a terminal verdict re-armed it, because the retry queue reads "no row" as
"never retried = due now" (drained13f: `plan.settled_terminal` 119–147 per
cycle, ~808 total). `retry_state.terminal` (migration 0025) now keeps the row:
`settle_retry` upserts it idempotently (no attempt increment), the
`--retry-abstained` queue excludes terminal rows, `retry_gate` returns
`terminal` before `exhausted`, and the hold is counted as
`plan.skipped_terminal` (distinct from `plan.skipped_backoff`). `--force` is the
only way back; a new recorded failure re-arms the row (`terminal = false`) and a
human review action still deletes it. HTTP 404/410 documents are terminal too:
the plan queues exclude them, and the planning pass records them rejected
(`not_applicable` + `http_<status>`, unless a human decided) and settles their
document and snapshot retry rows.

## 12. Extract-phase VRAM: window-only conversion and per-slot context (2026-12-12)

Implemented: after a phased CUDA window restarts the 26B server, the extraction of that
cycle is cache-only (`allow_convert=False`): a parse the cache did not keep (T3/
`needs_review`, a stale policy digest, a store refusal) is recorded as
`missing_parse_cache` + `abstained`, never re-converted inline beside the resident model
(the measured `acquisition_failed:cuda_unavailable_vram`, 0.29–0.39 GiB free against a
2 GiB floor).
The chunker now budgets ONE llama.cpp slot: `FMD_MAX_MODEL_LEN` (`-c`) is divided by the
local provider's slot count (`FMD_PARALLEL_SLOTS`, `-np`), because `-np` splits the total
context. The stage env did not carry those values unless the operator exported them, so
the chunker fell back to the 65536 profile ceiling while the server served 32768 per
slot and two documents were rejected as `context_exceeded` instead of chunked;
`config/pipeline.yaml:env.set` now always exports both (`${NAME:-default}` expanded
from the parent env), and the chunker splits the declared ceiling by the slot count
when no served `-c` is known. `FMD_TOKENIZER_MODEL` and `FMD_LLAMA_CPP_LIB` joined the
pipeline child env allowlist so exact token counting is available inside stages.
`classify_failure` now reads the child's recorded summary reason first (a VRAM reason
maps to `vram_oom`) and keeps the stderr tail as the secondary signal.

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D24.1 | The kept-server (T0-only) route still converts during extraction | The T0 probe proved every document in that batch converts on CPU and extraction needs the text; conversion is allowed so a non-cacheable T0 parse (review/anomaly) is recorded rather than silently dropped. Since §15 a cacheable T0 parse is stored by the probe, so this "conversion" is a cache hit, not a second read. No CUDA tier can run there without its own recorded failure: the resident 26B leaves under 1 GiB, so an unexpected escalation aborts visibly instead of silently succeeding | A cache-only extraction on that route would make a T3/needs-review T0 batch yield zero recorded documents; the CUDA window route (the measured bug) is strictly cache-only |
| D24.2 | The per-slot budget divides only the served `FMD_MAX_MODEL_LEN`, not the profile/block ceiling | The slot split is a llama.cpp serving fact stated by the served `-c`; the profile ceiling is a per-request declaration and is not assumed to be a total | With no served value the chunker splits the smallest declared ceiling by the slot count instead of keeping it whole: a ceiling must fit the server total, so the split never exceeds one slot |

## 13. Accreditation source capture (2026-12-12)

Implemented (config-driven, offline + DB tested; no GPU job):

| Item | What changed | Where |
|---|---|---|
| NAAC results can actually be fetched | The server sends only its leaf; the public Sectigo DV R36 intermediate is committed and applied per host (`ca_bundles`), additive to system roots, never `verify=False` | `config/certs/`, `config/acquire.yaml`, `fmd.net.policy.FetchPolicy.verify_for`, `HttpxFetcher` per-trust client pool |
| NAAC listing is ranked and bounded | Preferred anchors first (Health Sciences/cycles/CGPA), newest Standing Committee number first, Teacher-Education lists excluded, then a bounded backfill (`max_documents: 40`) | `fmd.adapters.naac`, `config/sources.yaml` |
| Certificate/recognition evidence | New evidence types `naac_certificate` (50) and `ugc_recognition` (45), family `accreditation`, mirrored in the site registry; they outrank annual-report mirrors | `fmd.adapters.institution_site`, `config/sources.yaml` |
| UGC 2(f)/12(B) was dropped | The inventory status is now a sourced claim (`accreditation.institution_recognition_status`, method `extracted`, exact JSON span, deterministically verified) instead of an unpersisted field | `fmd.orchestrate.ingest.InventoryStage._put_recognition_claim` |
| Duplicate UGC rows left 2-3 *current* recognition claims per entity | Inventory claims are reconciled per entity after ingest: the strongest status wins (order derived from the UGC Act and documented in the module: `Section-III & 12B` > `2(f) & 12B`/`12B` > `Section-III` > `2(f)`; 12(B) implies 2(f)), losing rows are superseded (`superseded_by`, spans and provenance kept, never deleted), and rows that disagree on institution name/state are flagged for human review (`verified_by=recognition_reconcile`) instead of being merged. Counts: `recognition_claims_reconciled/superseded/needs_review` | `fmd.ingest.recognition`, `InventoryStage._reconcile_recognition_claims`, `ClaimsRepo.duplicate_entity_ids` |
| Recrawl | `institution_domains.last_crawled_at` + `caps_version`; a planned domain is due again on cadence or when the cap fingerprint changes | migration 0016, `InstitutionDomainsRepo.list_candidates`, `config/sources.yaml:institution_sites` |
| Document kind at planning time | File-name shape (`naac_grade_sheet`, `ugc_recognition`, ...) is persisted as `documents.kind` and handed to extraction as metadata so an out-of-kind field abstains `not_requested`, not `not_in_source` | `fmd.plan.roles.document_kind_from_structure`, `fmd.extract.prompts.user_message` |
| NAAC validity | Standing Committee date + 5 years becomes `accreditation.valid_until` with `method: derived`, quoting the printed SC line (a printed validity always wins) | `fmd.extract.derive` |
| AISHE join key (entity side) | `entities.aishe_code` persisted from the UGC inventory (`AIshe_code`); the AISHE code is now a real join key on the entity side | migration 0016, `fmd.ingest.inventory`, `fmd.orchestrate.ingest` |
| AISHE join key (NAAC side) | The accreditation schema extracts `accreditation.aishe_code` from the code printed on the NAAC results PDF (`accreditation@v7`; v6 and earlier stay replayable). An exact join pass maps the printed code to `entities.aishe_code` and re-attributes that extraction's claims to the matched entity, recording snapshot/document/span provenance in `extractions.structure_json.aishe_join` and on each claim's `qualifier_json.aishe_join` | `fmd.extract.schemas.Accreditation`, `fmd.identifiers`, `fmd.extract.join`, `EntitiesRepo.find_by_aishe_code`, `fmd.extract.pipeline` |
| NAAC directory workbook | The accreditation-status directory (XLS/XLSX/CSV: University, State, CGPA, Grade, Accreditation valid up to, AISHE) is parsed deterministically into records, rendered as one canonical `Label: value` line per row, joined to entities by exact AISHE code else exact normalised name, and persisted as `accreditation.naac_grade` / `accreditation.valid_until` / `accreditation.institution_recognition_status` claims with row spans and `body: NAAC`. The `naac_directory` document kind now also applies to structured payload shapes (an XLS inventory is a document shape, a nav page still is not) | `fmd.ingest.naac_directory`, `fmd.orchestrate.ingest.InventoryStage._ingest_naac_directory`, `fmd.plan.roles.document_kind_from_structure`, `config/sources.yaml:naac_results.params.naac_directory` |
| Regulator recognition never reached programmes | `materialisation_claims` refused every claim from a `role='inventory'` document, including UGC/NAAC directory rows that the regulator inventory itself writes as sourced, verified recognition claims (`method='extracted'`, exact span). 1294 supported recognition claims existed but 1260 sat on inventory documents, so 23 of 24 programmes stayed `UNKNOWN`. Institution-scoped recognition predicates (`programme_mapping.institution_recognition_predicates`) are now exempt from the evidence-role rule for `inventory` documents only: the directory is the authority on the institution's recognition and the span still resolves there. Every other filter (supported, unsuperseded, non-modelled, institution entity) and the navigation refusal are unchanged | `fmd.db.repositories.ProgrammesRepo.materialisation_claims`, `fmd.ingest.programmes._eligible`, `fmd.ingest.materialise.materialise_programmes` |

Remaining gap (recorded at 016a088, now closed): the NAAC results PDF side of the
AISHE join is now implemented. The accreditation schema extracts
`accreditation.aishe_code` (`accreditation@v7`) and the join pass maps it to the
entity-side key, so a NAAC grade can be linked to the entity it accredits end to end.

The join is exact-only by design (invariant 12): an unmatched code stays UNKNOWN
(nothing is re-attributed, the record says `unmatched`), and a code carried by
two entity rows is `ambiguous` with both candidates recorded and no entity
chosen. The join never compares institution names, so it cannot override an
exact identifier with a similar name. Residual risk: a document that prints
several institutions' codes (a multi-institution Standing Committee list) is
`ambiguous` unless the extractor's one-record quote isolates exactly one code;
the claims keep their planned entity in that case rather than being guessed.

NAAC directory notes (2026-12-13): columns are matched by header name, never by
position; a sheet without a university header is rejected. A row with no
university is dropped with a reason. A row whose AISHE code matches no entity is
`unmatched_aishe` and is **not** retried by name (a printed code that does not
match is UNKNOWN, not a hint to fall back); only a row with no printed code uses
the exact ER-normalised name. Unmatched/ambiguous rows are listed in
`extractions.structure_json.unaligned` and produce no claim, so a directory
grade can never be misattributed to a similarly named institution. A re-ingest
of an unchanged workbook is idempotent; a changed grade appends a new claim and
supersedes the old directory claim only (certificate/UGC claims are untouched).
Residual risk / separate issue: the live NAAC directory URL is unreachable from
the dev host (the NAAC host has an incomplete certificate chain, handled per
host in `config/acquire.yaml`), so the parser is verified against committed
CSV/XLSX/XLS fixtures, not a live fetch; the legacy `.xls` reader covers BIFF8
cells (SST/LABEL/NUMBER/RK/MULRK and cached numeric FORMULA results) and would
need the STRING record if NAAC publishes string-valued formulas carrying the
directory values.

## 14. Discovery targeting (2026-12-13)

The seed universe was university-level while MLT is run by affiliated colleges:
a month of frontier showed 75 domains / 211 institution URLs and 0 MLT URLs,
`institution_domains` only ever came from structured UGC payloads, and targeting
had no "this institution runs MLT" weight.

| Item | What changed | Where |
|---|---|---|
| Affiliated-college lists are inventory | A health university's college-list page (option labels and off-host links) becomes entities and `institution_domains` rows, deduped by domain; a college with no published link gets an entity and no guessed seed | `fmd.ingest.colleges`, `InventoryStage._ingest_college_list` |
| MLT-running institutions are crawled first | `params.targeting.programme_bonus` is added when the domain's entity has an in-scope programme or a live verified seat-matrix claim (`programme_predicates`) | `fmd.ingest.targeting`, `config/sources.yaml:institution_sites`, `ProgrammesRepo.in_scope_institution_ids`, `ClaimsRepo.entity_ids_for_predicates` |
| Institution work is not starved in a bounded run | The planner already ordered the institution source first when it had queued domains (296c709); the drain now reserves `drain_reserve_share` of `--limit` for it so a flooded regulator frontier cannot bury it | `fmd.orchestrate.crawl.Crawler.drain`, `CrawlFrontierRepo.list_due(source_ids=...)` |
| A ref's declared role is honoured | `document_role` persists on the frontier (migration 0017) and `role_for` returns it before family/URL heuristics: a college list stays inventory even when its URL looks like an exam notification | migration 0017, `fmd.plan.roles.role_for`, `fmd.orchestrate.crawl.Crawler._role` |
| Health-sciences domains are actually admitted first (2026-12-15) | The ranked targeting score is now **persisted** into `institution_domains.priority` - the column `promote`/`list_for_cycle` order admission on - so a name-aware score is no longer discarded when the batch is marked queued. The whole backlog is ranked (`list_candidates(limit=None)`) instead of the first 1000 rows in the old type-only order, a re-ingest can only raise a stored priority (`GREATEST`), and the domain label participates in the name haystack like a canonical name or alias | `fmd.ingest.targeting.rank_targets`, `InventoryStage._select_targets`, `InstitutionDomainsRepo` |
| MLT pages are reached without an arbitrary cap | New `mlt_programme` evidence type (MLT/BMLT/DMLT/MLS, medical laboratory, laboratory technology, paramedical, allied health) boosts classification and BFS order, and registry `url_priority` orders MLT/paramedical/admission/course/department URLs in the frontier. The per-domain document cap (and its programme reserve) was removed 2026-12-18: keeping every document and ordering it is the one mechanism; `caps_version` was bumped so planned domains are recrawled under the new policy | `fmd.adapters.institution_site`, `config/sources.yaml:institution_sites` + `url_priority` |
| Crawl targeting metrics | `domains_queued.band.*` (ingest selection), `institution_domains.admitted.band.*` (queue admission) and `url_priority.discovered.*` (enqueued) alongside the existing fetched `url_priority.*`; the band labels come from the targeting reason prefixes | `fmd.orchestrate.ingest`, `fmd.orchestrate.orchestrator._InstitutionAdmission`, `fmd.orchestrate.crawl.Crawler._accept_ref` |
| Ingest is not starved by dedupe aliases (2026-12-17) | The ingest budget was spent on every non-already-ingested document, including the simhash aliases the crawler dropped: an alias owns no snapshot, so it was re-skipped every cycle and refilled the 50-document budget, burying NABH behind 40 aliases + 10 declared non-inventory NCAHP rows. An inventory document with no snapshot of its own that points at a canonical document now gets a terminal `dedupe_alias` marker (extractor `fmd.ingest.dedupe_alias`) against the canonical snapshot and spends no budget; `--limit` counts only documents that actually ingested, and `skipped_dedupe_alias` / `skipped_no_snapshot` say why the rest did not. A document that later gains its own snapshot is ingested normally | `fmd.orchestrate.ingest.InventoryStage`, `document_ingests` (migration 0024) |

Remaining gap (recorded, not implemented): NIRF and SearXNG still produce no
documents in a host run. `https://www.nirfindia.org/` answers HTTP 403 to the
crawler user agent (reachable, refusing us; no CAPTCHA/auth bypass is allowed),
and the registry's SearXNG `base_url` `http://searxng:8080` is a compose-network
hostname that does not resolve outside `docker compose`. Both are source
reachability, not pipeline defects; closing them needs a permitted mirror or a
self-hosted instance.

## 15. Backlog finish: T0 cache, expired revival, verify caps, scaled timeouts (2026-12-13)

Four bounded limits were closed, config-driven and tested offline / against Postgres
(no GPU job):

| ID | Decision | Why | Notes |
|---|---|---|---|
| D25.1 | T0 parses are cached (`CACHED_TIERS = T0, T1, T2`) | T0 (pdftext) is a complete, deterministic CPU read of the text layer; without a cache the window-decision probe, the conversion right after it and a VRAM retry each re-read the same bytes | Same store/table as T1/T2, tier-scoped key: the T0 projection covers the parse-shaping policy plus the `backends.T0` identity, so a parser or policy change misses instead of aliasing (the installed pdftext version is payload provenance, the same documented gap as T1's Docling version). The probe stores its final T0 parse, so the cycle conversion is a cache hit |
| D25.2 | T3 stays uncached (and T2b stays uncached through `fallback_from`) | T3 is the human queue: every T3 parse is `needs_review`, so a stored payload could never be replayed as a complete parse; a T2b result is a fallback parse, not the pinned engine's output | `cacheable()` is the single gate; `tier_uncached` in the not-cached record keeps the exact reason |
| D25.3 | 404/410-expired frontier rows are revived after their re-check cooldown | `expire` parked a row as `done` + a future `next_allowed_at`; `revive_due` only woke `failed` rows, so a URL that came back was never retried | migration 0018 adds `expired_at` (set on expire, cleared on revive); failed and expired rows share the registry's `revive_max_per_run` cap, oldest stamp first |
| D25.4 | Verify caps: 10,000 claims per run; the USD cap bounds paid providers only | Verification is cheap local work and a 500-claim cap silently left most claims `budget_exhausted`; a free local provider has no spend for a USD cap to bound | `models.yaml:profiles.verify.max_claims_per_run`; `VerifyPolicy.usd_cap` is 0 for `provider: local`, `max_usd_per_run` still applies to a hosted verifier; standalone `fmd verify --limit` defaults to `None` so intake is derived from that policy cap (`fmd.verify.runner.resolve_queue_limit`) and the summary reports `remaining` from `ClaimsRepo.count_unverified`, never a silent 500 truncation |
| D25.5 | Stage timeout scales with the queue: `timeout_s + timeout_per_item_s * limit`, clamped by `timeout_max_s` | A flat cap sized for a small run killed a large run mid-work; the scaled value tracks the work while the watchdog still kills a true hang | `config/pipeline.yaml:defaults` + per stage (`crawl 60`, `plan 10`, `acquire 300`, `extract 180`, `verify 2`, `score 1`, `coverage 1` s/item), `fmd.orchestrate.pipeline_config.StageSpec.timeout_for` |

Residual risk: a T0 payload keeps full per-glyph boxes, so the object store
grows by one payload per distinct T0 PDF; entries are content-addressed and
shared across documents with identical bytes, and a `PARSE_SCHEMA_VERSION` bump
invalidates them wholesale. The expired-row index is partial, so a frontier
with no expired rows pays nothing.

## 16. Rejection forensics: incidents, table-row resolution and scope re-routing (2026-12-13)

The fresh run had 0 `ambiguous_span` / 0 `unparseable_unit` / 0 `missing_period`
left in the summary but still dropped claims, and a dropped claim could not be
traced to source-or-pipeline because the reason string was all that survived.
Each ranked cause got a deterministic fix (no provenance weakening, no GPU run):

| ID | Cause | Fix | Where |
|---|---|---|---|
| D26.1 | A rejected claim left only a warning + a reason string; the logs manager built incidents from abstain flags only | Every rejection now travels in the run summary (field, predicate, reason, detail, attempted quote, guard, model output: quote/disambiguation/scope/repaired/window) and becomes a `rejected_claim` incident with an `extractions/<id>/structure_json.rejections` artifact ref; `fmd pipeline insights` prints the by-reason/by-field aggregate | `fmd.orchestrate.extract._rejection_records`, `fmd.orchestrate.logs_manager._aggregate_rejections` / `_build_incidents` |
| D26.2 | A label+value quote the table prints in separate cells ("Hostel Fee" / "8500.00") never matched contiguously, so it was unresolved before `locate_row` could run | A new `table_row` rung composes the quote from exactly one row (ordered token subsequence) and publishes only the row's verbatim value cell, recording the row anchor; a failure keeps the precise reason. Never publishes a non-verbatim quote | `fmd.extract.validate._compose_row_span`, `_row_prints_quote`, `_value_cell_for` |
| D26.3 | A bare money cell failed even when its row's column header carried the currency: money was excluded from value-cell parsing and the header was only read from acquisition cell links | Money parses from the value cell when it carries a currency or the quote carries none; the column header falls back to the header row's cell at the value column when no per-cell link exists; inline currency words keep supplying the sibling currency | `fmd.extract.validate._value_span_text`, `_header_cell_for`, `_column_header_for` |
| D26.4 | A bare rate under a `%` column header was rejected as "no percent sign" | The percent unit may come from the column header (printed declaration), still with the number from the span | `fmd.extract.validate._derive` |
| D26.5 | `accreditation.body` accepted any nearby organisation (NIRF, Parliament, Ministry) | Orphan-body guard: the body is kept only when a grade/status/recognition/validity record resolved beside it or its own quote carries issuing wording | `fmd.extract.validate._cross_guards`, `_ISSUING_WORDING` |
| D26.6 | Institution-level NAAC/UGC facts quoted in `recognition_status` were lost to the verifier's `reject_patterns` | When the owning institution field has no value, the quote is re-attributed to `accreditation.institution_recognition_status` and `rerouted_from` is recorded on the claim; the registry patterns stay as the duplicate backstop | `fmd.extract.validate._reroute_entries`, `FieldSpec.reroute_to`, `fmd.extract.schemas.accreditation` |
| D26.7 | `seats.total` received a programme row value when `seats.intake` was null | seat_matrix v9 states that an empty `intake` never promotes a row value to an aggregate | `prompts/seat_matrix/v9.md` |
| D26.8 | A printed negative accreditation answer ("Does your institute have a valid NAAC Accreditation? NO") became UNKNOWN | The answer is quoted as a value; the claim qualifier records `recognition_polarity` (positive/negative). No score vocabulary has `not_accredited`, so it is recorded on the qualifier, not invented as a value; accreditation v8 tells the model to quote it | `fmd.extract.validate._derive`, `DerivedValue.polarity`, `prompts/accreditation/v8.md` |
| D26.9 | Claim 259 (`accreditation.institution_name` = "The Apollo University", page 91 of Apollo University's own annual report) was rejected `wrong_field` by the verifier after repair | Investigated: the name is the document entity's own name printed as a host institution in an award table; the verifier judged the row's topic. The predicate description now states that any verbatim occurrence of the name is evidence and a row about another topic is not a wrong field. Code unchanged: the verdict is model-driven | `config/predicates.yaml:accreditation.institution_name` |

Residual risk: the verifier is an LLM, so D26.9 is a description fix, not a
deterministic guarantee; the claim stays in the review queue when the model
still disagrees. Table composition depends on acquisition's row geometry (the
row must be locatable verbatim), and a composed quote is recorded with
`mode=normalised`, so it carries the standard rewrite confidence penalty.

## 17. Gap-fill request lifecycle, live-mode drain and convert-then-abstain (2026-12-13)

Live gap-fill run #3 (after the targeting/PDF fixes worked) exposed three
defects in the loop that is supposed to close itself:

| ID | Cause | Fix | Where |
|---|---|---|---|
| D27.1 | `gapfill_requests` is one row per (snapshot, field) with `ON CONFLICT DO NOTHING`; a second gap-fill run got the already-consumed row back and the stage still reported `reextract_requests: 1` with a request id. No pending work existed | Migration 0022 adds the durable `attempts` count. `create` re-queues a consumed/failed row in place while `attempts < max_attempts_per_field` (gapfill.yaml), resets its settled columns and returns `queued_now`; a pending or exhausted row returns unchanged with `queued_now=False`. The stage counts `reextract_requests` only when queued and reports `reextract_not_queued` otherwise (the outcome keeps request id/status/attempts for traceability) | `db/migrations/0022_gapfill_request_attempts.sql`, `GapfillRequestsRepo.create`, `GapfillStage._apply`, `GapfillSummary` |
| D27.2 | `fmd extract --batched` without `--keep-server` stopped the text server and never drained pending gap-fill requests: `_drain_gapfill_requests` was gated on `keep_server`. One command could not close the loop | The live cycle route drains on every non-interrupted, non-failed run. The drain starts the server when the last cycle stopped it (`start` is a no-op on a healthy server, `wait_ready` before the LLM call) and the run-final stop tears it down; the cache-only route still leaves the server as the operator left it | `BatchedRunner._run_cycles`, `_drain_gapfill_requests(controller=...)` |
| D27.3 | Convert-then-abstain: 3/5 documents converted (2 HTML/T0, 1 T3 needs_review, 83 pages) and the cache-only extraction then abstained `missing_parse_cache`. `acquire_document` skipped caching for every non-PDF, and a refused parse was still handed to the extractor | The T0 cache is consulted/stored for every content type (a text/HTML decode is a complete T0 parse), so converted T0 work is replayable. After a window, only acquired documents whose parse the cache holds are extracted; the rest are reported as `not_extractable:<reason>` plus `pages_not_extractable` with their exact cache refusal, never a misleading missing-cache abstain | `acquire_document`, `BatchedRunner._extractable_after_acquire` |

Residual risk: the T0 key is byte-scoped, so the same bytes served with two
different non-PDF content types share one entry (the difference is only the
HTML vs plain decode). T3 is only knowable *after* the parse, so its conversion
cannot be skipped up front: the pages are now reported instead of silently
lost. The attempt bound is per (snapshot, field); a re-extraction that produces
a new extraction id still reuses the same row, which is the intended one-row
lifecycle.

## 18. Gap-fill run #4: off-domain stop, capped drain and 2-slot VRAM headroom (2026-12-13)

Live gap-fill run #4 (5 gaps, 2 slots, 64k) exposed three more defects:

| ID | Cause | Fix | Where |
|---|---|---|---|
| D28.1 | An off-domain URL proposed by the planner ended the gap (`out_of_domain`) right after one search, even though the search returned ten results. The domain policy was a stop, not feedback | An off-domain fetch/candidate is now a recorded observation: the URL and the one allowed domain enter the planner state as a hard negative (`<url> is OFF-DOMAIN - stay on <domain>`), it does not consume a step, and the gap continues on its remaining budgets. Repeated off-domain proposals share the consecutive-rejection cap (`planner_stalled`), so a planner that ignores the feedback cannot burn the observation budget | `GapFillAgent._rejected_reason`/`_off_domain_reason`, `GapState.off_domain_urls`/`allowed_domain`, `render_state` |
| D28.2 | The extract drain called `list_pending(--limit)`, so with more pending gap-fill requests than the document limit only `limit` were re-extracted | `list_pending()` takes no limit by default and the extract drain asks for the whole queue; `--limit` now bounds document extraction only | `GapfillRequestsRepo.list_pending`, `Extractor._consume_gapfill_requests` |
| D28.3 | The idle 2-slot server used 15,246 MiB: 1,057 MiB by `memory.total - memory.used` but only 595 MiB allocatable (the driver reserves ~462 MiB), below the documented ≥1 GiB headroom. The rule had been stated for `-np 1` while the default is 2 slots | `-ub` 2048 → 1024: the measured 2-slot row is 14,838 MiB used (1,465 MiB total-used; ~1,003 MiB allocatable during generation, more when idle) and faster aggregate (83.4–83.6 vs 82.2–83.1 tok/s). Context (64k) and slots (2) stay: `-np 1` frees only ~96 MiB and loses the measured +25% aggregate; 32k halves per-slot context for no gain. The prefill cost (−6% at `-np 1`) only applies to oversized documents | `scripts/serve_local.sh`, runbook §2.8.3, `config-decisions-serving.md` |

Residual risk: the `-ub 1024` idle footprint is derived from its loaded measurement
and the 2-slot activation delta (this branch runs no GPU jobs), so the next GPU run
should record the idle number. The off-domain cap means a planner that keeps
proposing off-domain URLs still ends `planner_stalled` after the configured
consecutive rejections; that is the intended bound, not a silent stop.

## 19. Durable, resumable crawl enumeration (2026-12-14)

The fresh-DB drained e2e run `20261214T082314Z-be620bb3` lost 90 minutes of
work: cycle 2's crawl enumerated institution sites until the per-stage safety
timeout (`timeout at stage 'crawl' after 5400s`, rc=124), and the frontier
persisted nothing new (49 done + 2 queued rows from cycle 1). The adapter was
still fetching (1515 -> 1542 pages in the last 30 s, 67 domains, 19,123 refs,
68 honestly logged failures), but `Crawler.plan` collected every ref from the
adapter before enqueuing any of them: enumeration was all-or-nothing per source.

| ID | Decision | Why | Where |
|---|---|---|---|
| D29.1 | Refs are enqueued as the adapter streams them, not after it is exhausted | A timeout/kill now loses at most the page in flight; the frontier upsert is idempotent by URL, so a re-walk adds no duplicate rows | `fmd.orchestrate.crawl.Crawler._consume_streams`/`_pump`, `fmd.orchestrate.adapters.call_fetch` (returns a lazy `AdapterStream`) |
| D29.2 | A per-(source, seed) BFS cursor is persisted after every walked page and resumed next cycle | The walk's priority queue, visited pages, documents and page count are durable, so a later cycle does not re-fetch the same listing pages; a done cursor is never resumed (a recrawl starts fresh) | migration 0023 `crawl_enumeration`, `CrawlEnumerationRepo`, `fmd.orchestrate.enumeration.InMemoryEnumerationStore`, `InstitutionSiteAdapter._crawl_stream` |
| D29.3 | One `fetch()` call is bounded by `pages_per_cycle` (200), a registry param | The crawl stage finishes well inside its timeout; the 5400 s stage timeout stays a safety net, not the normal stop. The page budget counts attempts, so a slow host cannot stretch a cycle with timeouts. Admission is demand-driven from this same budget: the next queued domain starts only while pages remain (2026-12-18, drained13aa: 4 domains used 83 of 200 pages) | `config/sources.yaml:institution_sites.params`, `DEFAULT_PAGES_PER_CYCLE` |
| D29.4 | `--until-drained` counts incomplete enumeration cursors as pending work | The loop must not stop between two bounded crawl cycles while a sweep is still partial; `institution_domains` alone would miss a cursor whose queue row was moved | `fmd.orchestrate.pipeline.PendingWork.enumeration`, `probe_pending_work` |

Source fairness moved to claim time (2026-12-15): since discovery is durable
and no longer truncated to `--limit`, every offered ref is enqueued and the
frontier rotates one source per turn when claiming (`list_due`, `min_share` =
`config/sources.yaml:crawl.claim_min_share`). That rotation is the same
max-min fair allocation computed online over due rows: a source that runs out
releases its turns to the others, so a bulk source cannot monopolise attempts
by enqueuing first. Refs are written as they are pulled instead of at the end.
(Superseded 2027-01-02 by depth-first domain exhaustion with a total domain
cap; see "RATIFIED DECISION — depth-first exhaustive-domain crawl bar" below.)

Residual risk: a cursor that is left incomplete for a domain no longer in the
queue (manual DB surgery, a disabled source) keeps `--until-drained` cycling
until `--max-cycles`. The page in flight at a kill is re-walked next cycle (its
refs re-enqueue idempotently). A navigation page that failed is retried at the
start of the next call from the cursor's retry queue, bounded by the per-domain
page cap, so a permanently dead URL costs one attempt per cycle until the cap.

## 20. Drain criterion: pending gap-fill requests and the max-cycles cap (2026-12-14)

The drained e2e run still had 20 `gapfill_requests` pending when the chain
stopped: `PendingWork` watched extractable snapshots, the crawl frontier,
institution domains and enumeration cursors, but a re-extraction request
targets a snapshot that was already extracted, so it never appears in the
extractable queue. A `--max-cycles` stop was also silent: rc=0 with work left
looked exactly like a drained run.

| ID | Decision | Why | Where |
|---|---|---|---|
| D30.1 | `--until-drained` counts pending gap-fill requests as pending work | A request is real work the extract drain can do now and it is invisible to every other queue; without it a chain with nothing new stops and leaves the request pending forever | `GapfillRequestsRepo.has_pending`, `fmd.orchestrate.pipeline.PendingWork.gapfill_requests`, `probe_pending_work` |
| D30.2 | A `--max-cycles` stop with pending work warns and records `manifest.json:drain`; rc keeps the last cycle's exit code | The cap is an operator-set bound, not a stage failure, so it must not turn a successful run non-zero; but it must never look like a drained run | `fmd.cli._cmd_pipeline_run`, `fmd.orchestrate.pipeline.record_drain_stop` |

## 21. Institution-domain queue throughput (2026-12-14)

The drained e2e run (`--until-drained --max-cycles 6`, fresh DB) ended with
`institution_domains` pending: 200 queued and 1002 pending, only 4 ever marked
planned, while the crawl frontier itself was fully drained. The queue handed
the adapter every queued domain, but the max-min fair share over ~30 sources
let the institution stream pull only a handful of refs per cycle; no domain
finished, nothing rotated, and no pending domain was promoted after the first
ingest. Six cycles therefore advanced almost nothing and the drain loop spun on
a backlog no stage consumed.

| ID | Decision | Why | Where |
|---|---|---|---|
| D31.1 | Domains are admitted on demand while the cycle's shared page budget has room, ordered by resumable cursor, priority then least recently admitted | A fixed domain count (`domains_per_cycle: 4`) left most of the page budget unused: drained13aa admitted 4 domains and walked 83 of 200 pages while 1,003 domains waited ~250 cycles. The per-domain `max_pages_per_domain` bound still stops one site from monopolising the call | `InstitutionDomainsRepo.list_for_cycle`, `Orchestrator._InstitutionAdmission`, `InstitutionSiteAdapter.fetch(domain_provider=...)` |
| D31.2 | `pending -> queued` promotion is demand-driven: it runs only when the queued set is exhausted and the walk still has budget | The backlog is processed at the page-budget rate instead of being frozen behind the same rows; standalone `fmd crawl` advances it too, not only the ingest stage | `InstitutionDomainsRepo.promote`, `Orchestrator._InstitutionAdmission` |
| D31.3 | Every admitted domain gets an outcome: `planned` (walk finished), `queued` (partial but resumable, rotated), `skipped` (zero pages read, failed), or untouched/deferred (adapter never reached it) | "Handed to the adapter" was being conflated with "crawled": a domain could sit at the queue head forever. The outcome is read from the durable cursor the checkpoint writes, not guessed from ref counts | `Crawler.cycle_attempts`, `Orchestrator._mark_domain_outcomes` |
| D31.4 | The institution queue stream is pumped first with the whole remaining `--limit` as its quota; the discovery sources then split what it did not use | The 1-ref floor per source reserved ~1/30 of a bounded budget for the richest source. The adapter's own caps (`pages_per_cycle`, per-domain caps) still bound the call, and robots/rate limits are untouched | `Crawler._consume_streams` |
| D31.5 | `--until-drained` keeps draining while any queue has work; with promotion the institution backlog is real work, not a spin. A `--max-cycles` stop reports what remains (already recorded in `manifest.json:drain`) | Chosen semantics: the loop runs until the backlog is done or the operator's cap; it never silently treats a full queue as drained | `InstitutionDomainsRepo.has_pending`, `fmd.orchestrate.pipeline.PendingWork` |
| D31.6 | Name/alias weights in targeting are registry data: `targeting.name_weights` maps a regex to a bonus, and a health/medical/paramedical name or alias moves its domain ahead | The population that can actually run an MLT programme is health-sciences colleges; this is evidence from ingest records already in the DB, never user data | `fmd/ingest/targeting.py:TargetWeights.name_weights`, `config/sources.yaml:institution_sites.params.targeting.name_weights` |

Residual risk: `skipped` is terminal for this queue (no recheck stamp), so a
domain that failed transiently with zero pages needs an operator or a future
recrawl policy to return. A drain over the whole backlog is long by design;
`--max-cycles` remains the operator bound and the manifest names the remaining
queues.

## 22. GPU/host RAM residency: window guard, streaming render, RSS stats (2026-12-15)

Implemented: a crash on the 16 GB RTX 5080 Laptop (kernel `NV_ERR_NO_MEMORY`, a
python process OOM-killed at 14.3 GB RSS) traced to two questions that had no
single answer: "is the text model actually stopped before in-process CUDA
work?" and "what bounds one document's host RAM?".

* **Window guard.** `ResourcePhaseManager.acquire_phase` now marks its body as
  the only place in-process CUDA may run (`cuda_window`), and the real CUDA
  context builders (`t1_extract` Docling, `build_rapidocr_runner` RapidOCR)
  refuse outside it while the managed text-model server process is alive
  (`require_cuda_window`, stable reason `cuda_tier_outside_window`). Conversion
  children inherit the parent's window through `FMD_CUDA_WINDOW`. The check is
  the server's actual pid file, not a bookkeeping flag.
* **Strict post-stop verdict.** A window no longer opens on an unprobeable
  card: `nvidia-smi` returning nothing after the stop is
  `gpu_memory_unmeasurable` (was: proceed on faith). The free-VRAM floor check
  was already measured after the stop.
* **Fused extract.** `orchestrator.extract` accepts a controller and runs
  Phase B inside the same stop → convert → restart window the batched route
  uses; the CLI resolves it only when the host has a GPU and the run may
  convert. Inline conversions during the fused extraction remain guarded
  (deterministic refusal instead of a blind CUDA context).
* **Host-RAM bound.** RapidOCR's PDF renderer is a generator (`_render_pdf`
  yields one page, the OCR loop drops it before the next) instead of returning
  every page's ndarray; before each raster it checks the projected peak against
  the measured available memory (`MemAvailable` ∩ cgroup headroom) and refuses
  with `host_memory_exhausted` (part of the resource-short reasons the batched
  cycle shrinks on) rather than being OOM-killed. The prefetch buffer is capped
  in bytes (`batch.prefetch_max_mib`, default 512) and releases stale
  documents; drops are counted.
* **Attribution.** Quality stats (schema 3) record `rss_peak_mib` and
  `rss_peak_mib_by_stage` from `resource.sample` events, so an OOM is
  attributable to a stage from the durable report.

| ID | Deviation / limit | Why | Notes |
|---|---|---|---|
| D32.1 | The fused `extract` still converts inline during extraction (outside Phase B), now refused if the server is resident | Wrapping each inline conversion in a window would stop the server under other in-flight LLM calls (extract concurrency 2); the batched phased route is the conversion path. The refusal is recorded per document, never an OOM | `require_cuda_window`, `fmd/orchestrate/orchestrator.py:extract` |
| D32.2 | The host-memory preflight uses a conservative 9 B/px peak estimate and half of available memory as the page budget | The transient RGB PIL image, the BGR array and its contiguous copy coexist; refusing a page early is recoverable, an OOM kill is not. Exact allocator peaks are not portable | `RENDER_PEAK_BYTES_PER_PIXEL`, `RENDER_MEMORY_SHARE` |
| D32.3 | RSS peaks come from the 5 s sampler (and its final sample), not the kernel's exact `maxrss` | Per-child `maxrss` is not available from a parent; the sampler is the honest per-stage source. A sub-interval spike can be missed - the reason string and VRAM samples still locate the stage | `ResourceSampler.summary`, `logs_manager._rss_peak` |

Residual risk: the guard trusts `$FMD_RUN_DIR/llama-server.pid`; a server
started by hand outside `serve_local.sh` has no pid file and is caught only by
the device VRAM preflight. The fused route's inline conversion therefore fails
deterministically instead of converting; use `--batched` for GPU conversion.

## 23. Extraction repeats: queue dedupe, gap-fill row reuse, retry ledger (2026-12-16)

Deep analysis of the drained13e run found `extractions` holding 46 rows for 24
distinct snapshots (22 redundant). In the analyzed run: 19 rows for 5 snapshots
- snapshot 453 (doc 1010) x5, 477 x4, 427 x4, 439 x3, 329 x3 - all with the same
`page_range` and identical text (one md5), two of them 5 s apart. `retry_state`
held a single extract row while the repeats had none, and 32 claims created in
the run were superseded by the repeats.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D33.1 | The extract queue was not deduped by snapshot: one snapshot could reach the pool twice (a stale queue entry, a partial resume plus a gap-fill request), so the second pass appended another extraction and superseded the first pass's claims | `run_batch` sorts then merges targets by snapshot (`last_batch_deduped`, `ExtractResult.batch_deduped`); the orchestrator dedupes the pending queue and drops snapshots a gap-fill drain already handled (`queue_deduplicated`) | `fmd/extract/pipeline.py:run_batch`, `fmd/orchestrate/extract.py:_dedupe_by_snapshot` |
| D33.2 | Every gap-fill request re-ran the whole document, so N gaps on one snapshot cost N full extractions/rows and the same text was re-read up to five times | Requests are grouped by snapshot and merged into one focus (`ExtractFocus.merge`); a field the held extraction already answered (resolved or terminal `not_in_source`/`not_requested`) is settled without a call; otherwise the latest matching row is reused (`reuse_extraction`), the read is limited to the hinted window/page, and known claims are filtered (no duplicate claim, no self-supersede) | `ExtractFocus.merge`, `focus_already_answered`, `ExtractPipeline.run`/`_run_chunked`, `_windows_for_focus`, `_known_claim_keys`, `ClaimsRepo.list_for_extraction` |
| D33.3 | Partial resumes and gap-fill repeats ran with no `retry_state` entry, so the bounded retry budget never saw them | A repeat reserves one attempt first (`chunk_resume`, `gapfill_focus:<fields>`): an exhausted row parks the document with `extract_retry_exhausted:`, a row in backoff defers, and the post-run settlement never counts the same attempt twice | `Extractor._reserve_extract_attempt`, `_settle_extract_retry(recorded=True)` |

Residual risk: a reused row keeps its original `structure_json` outcomes - the
focused pass is recorded in the run summary and the gap-fill request, never
rewritten into the append-only row. The retry budget is per snapshot and a
successful repeat clears it, so only failing repeats accumulate toward the
bound. Hint narrowing trusts the gap-fill hint text (`window N` / `page N`); a
hint without a locatable range keeps the full window plan.

## 24. Score version integrity: partial composite point and row identity (2026-12-16)

Deep analysis of the drained13f run found `scores` rows that cannot be
interpreted together with their versions: entity 431 held 22 rows with the SAME
`claims_hash`, `scorer_version 0.3.0` and `weights_version 2026-11-18.1` where
half had `composite NULL` and half `composite 100`; entity 1192 moved 50 → 70
with an unchanged hash. A recognition-normalisation change had altered scoring
behaviour without a version bump. Separately, scores 36/37 (IGTMSU) published
`composite=100` from `academic_quality` alone (weight 10/100) with six
components `insufficient`, and 37 rows covered only 2 distinct
`(entity_id, claims_hash)` pairs.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D34.1 | Scoring behaviour changed without a version bump, so rows with identical identity could disagree | `scorer_version` 0.3.0 → 0.4.0; rule documented in the registry: **any scoring behaviour change bumps `scorer_version`**, even when no config value changes (`weights_version` tracks `weights.yaml` content only) | `config/weights.yaml` |
| D34.2 | `min_components_for_composite` was enforced only in the no-unknown branch; the partial branch published the weighted mean of whatever was known | The partial branch withholds the point (`None`) when fewer than the minimum components are known; `lo`/`hi` still carry the full unknown mass, `bound` stays `partial_wide`. A 10%-weight component can no longer display as 100 | `fmd/score/aggregate.py:composite` |
| D34.3 | `config/pipeline.yaml` passed `score --force`, bypassing the claims_hash + version idempotency, and the loop is programme-keyed while scores are entity-keyed: 2 programmes of one institution appended 2 identical rows per cycle | The pipeline registry no longer passes `--force`; the writer skips a second programme of the same entity for the same `(claims_hash, scorer_version, weights_version)` in one run, and reuses the latest non-stale row across runs | `config/pipeline.yaml`, `fmd/orchestrate/score.py:score_programmes` |

Identity choice: scores are **entity-keyed**, not programme-keyed -
`scores.entity_id` references `entities(id)` and evidence is loaded per
institution entity, so several programmes of one institution share one score.
No DB unique constraint is added: the table already contains duplicates written
by forced reruns, so a unique index would require deleting audit rows (and
cascading insight sets); the writer enforces the identity instead. `--force`
remains a CLI debugging escape hatch, never a pipeline default.

Residual risk: identity is enforced by the writer, not the database, so two
concurrent `fmd score` processes could still insert the same identity. The old
0.3.0 rows stay contradictory forever (append-only); they are distinguishable
from 0.4.0 rows by version, and a rescore at 0.4.0 writes one new row per
entity.

## 25. Phase B entity resolution: hint seeding and bounded entity retries (2026-12-16)

Deep analysis of drained13f found Phase B resolving families but no entities:
cycle 6 reported `plan.phase_b.plausible=26`, `resolved_family=26`,
`resolved_entity=0`, `pages_extractable=0`, `still_abstained=26` (partial
reasons `mlt_relevance_ambiguous`, `entity_ambiguous`, `not_mlt_relevant`), and
`resolved_entity` fell 7 → 4 → 2 → 2 → 0 → 0 across the run. Documents carry an
`entity_hint` from `institution_domains` (28 hints, 15 accepted in cycle 1), but
the remaining unresolved rows were re-read every cycle with no new information.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D35.1 | A `needs_review` entity ambiguity was treated as terminal: its retry row was cleared, so `--retry-abstained` selected the same bytes on every cycle forever | Entity outcomes (`entity_ambiguous`, `entity_unresolved`) now consume the bounded `retry_state` ledger like any other unresolved hint; at `retry.max_attempts` the document stays parked `needs_review` with its specific reason and the exhausted row keeps it out of the queue | `fmd/orchestrate/plan.py:ENTITY_ATTEMPT_REASONS`, `PlanStage.run`, `PlanningPass.run` |
| D35.2 | `resolved_family` without `resolved_entity` was reported as if it were progress (26 families, 0 entities looked like a partial win) | The stage counts `plan.phase_b.family_without_entity` and `plan.phase_b.blocked.<reason>`, and stores `blocking_reasons` in the run metadata | `PlanStage._record` |

The hint itself was already a candidate seed, not a link: `DocumentPlanner`
matches the document host against `institution_domains`, passes the entity to ER
blocking (`seed_entity_ids`) plus its state/city context, records
`entity_hint_source` / `entity_hint_accepted`, never forces a pair, and an
explicit `documents.entity_id` always wins (`ae2c843`). This change adds stage
level regression tests for that contract and closes the retry loop.

Residual risk: an entity that stays ambiguous is retried up to
`retry.max_attempts` cycles (bounded, not free); a `--force` run still widens the
queue by planner version and can re-read it deliberately. The hint is re-derived
from the host when ER fails, because a failed plan does not keep an
unvalidated entity id in `documents.entity_id` (that column is authoritative
once set).

## 26. Phase B entity provenance: the domain hint is reference identity (2026-12-16)

Deep analysis of drained13g showed Phase B still resolving families without
entities: cycle 1 reported `plan.phase_b.plausible=26`, `resolved_family=26`,
`family_without_entity=26`, `resolved_entity=0`, `pages_acquired=174`,
`pages_extractable=0`, `blocked.entity_ambiguous=9`. `institution_domains`
already held entity hints for the hosts involved (`amruhp.ac.in -> 73`,
`www.saveetha.com -> 950`, `www.ruhsraj.org -> 866`,
`svimstpt.ap.nic.in -> 1062`), yet `plan.entity_hint.institution_domains=8`
with 0 accepted during extract: the hint only seeded ER blocking, and ER stays
ambiguous when a document mentions many colleges, so 174 pages were converted
before an entity verdict that could not change.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D36.1 | A unique `institution_domains` mapping was treated as a soft ER seed, not as the identity the host already proves | A host that maps to exactly one institution is reference provenance: the plan links it with `entity_source=institution_domains` (the same way crawl stamps `entity_id` on a discovered ref from the seed domain), records `entity_hint_source`/`entity_hint_id`/`entity_hint_accepted`, and skips ER. A tie (`entity_for_host -> None`) keeps the old ER behavior; an explicit `documents.entity_id` stays authoritative and the hint is not consulted | `fmd/plan/planner.py:DocumentPlanner.plan` |
| D36.2 | Phase B converted pages before asking whether the entity could ever be resolved, so a document with ambiguous mentions bought OCR that could not produce an extraction | After the family gate, the entity is checked before conversion: an explicit link or unique domain hint settles it; otherwise ER reads the already-free born-digital text and the conversion is skipped with ER's reason (`entity_ambiguous` / `entity_unresolved`) when mentions cannot be pinned. The deferred plan is kept and the attempt goes through the bounded `retry_state` ledger (D35.1) | `fmd/orchestrate/plan.py:PlanStage._entity_precheck`, `DocumentPlanner.entity_verdict` |

Skipped conversions are counted as `plan.phase_b.skipped_unresolved_entity.<reason>`
and recorded with their signals in the run metadata (`phase_b.skipped`), so the
pages are never silently dropped. `entity_undetected` still converts: no
institution is named at all, so the family/relevance decision on the real text
keeps its value and the entity question keeps its own reason. A scan with no
readable born-digital text also still converts - there is no free evidence to
judge, and the entity may resolve from the acquired text.

Residual risk: for born-digital documents whose free text names several
institutions, Phase B no longer tries the converted text; the document waits for
the institution graph (or a human link) and is parked `needs_review` at
`retry.max_attempts`. Scanned documents without a text layer are not bounded by
this gate. The planner version is not bumped: the change affects new plans,
while stored decisions keep their stamp and are re-decided only by `--force`.

## 27. Pre-OCR legacy-font probe: park before converting thousands of pages (2026-12-17)

Deep analysis of drained13h: `legacy_font_undecodable` T3 documents burned their
whole page count before being parked (doc 2349: 181 pages, 66.6 s of T2, then
`needs_review`). The reason is only knowable after OCR today: the text layer is
legacy-font Indic mojibake, so the tiers route it to OCR (the only reader of
rendered legacy glyphs), and when the OCR transcript still carries the
fingerprint the document is parked - after every page was converted.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D37.1 | A legacy-font-only text layer was only recognised after full OCR conversion | A cheap pre-OCR probe reads the text layer's fonts with pdfium (`FPDFText_GetFontInfo` per sampled char, font program `cmap`/`OS/2` per font) and decides the same verdict from the source bytes. `legacy_font_only` parks immediately with `legacy_font_undecodable` (same reason, same park path, document never dropped); `mixed`/`unicode_text_layer` convert and record the verdict in a note. Conservative by construction: it needs fingerprint >= `legacy_font_probe_min_score` (12, double the routing floor), legacy-font share >= 0.5, Unicode-font share < 0.05, no Devanagari, and a font with positive encoding evidence. A missing cmap (subset fonts strip it), a Mac Roman encoding or a failed probe never parks | `fmd/acquire/legacy_font_probe.py`, `fmd/acquire/tiers.py:_legacy_probe_before_t2` |
| D37.2 | No metric said how much conversion the legacy-font path burned | The acquire summary counts `legacy_font_probe:<verdict>` and `legacy_font_probe_pages_saved` (pages of a document parked by the probe), and the outcome carries the probe dict in the review record | `fmd/orchestrate/acquire.py` |
| D37.3 | The known-legacy family list and the probe floors were code-shaped | `legacy_font_probe`, `legacy_font_probe_min_score`, `..._min_legacy_share`, `..._min_unicode_share` and `legacy_font_families` live in `config/acquire.yaml:tiers`, validated at registry load (`min_score >= legacy_indic_min_score`, shares in [0, 1], non-empty family list) | `config/acquire.yaml`, `fmd/config/models.py`, `fmd/config/loader.py` |
| D37.4 | The probe judges fonts only, so a legacy-font-mojibake text layer rendered in ordinary Unicode fonts passed it and burned the full conversion (drained13aa: 9 documents / 1,502 pages, all `legacy_font_probe:unicode_text_layer` or `mixed`, parked `legacy_font_undecodable` after OCR). A text-only threshold cannot decide this: over the stored parse corpus, documents whose OCR decoded carry pre-OCR fingerprints as strong as the parked ones (score 6-31, glued punctuation up to 1,603, e.g. 7179ce7f score 31 decoded 35,147 Devanagari chars) | A measured pre-OCR decode sample, not a guessed threshold: `_legacy_sample_before_t2` OCRs `legacy_font_sample_pages` (default 3) evenly spread over the text-bearing pages and feeds the slice through the SAME `_record_legacy_font` refusal the post-OCR path uses. Only a sample that still carries the fingerprint with no Devanagari parks; an empty, anomalous, unavailable or decoded sample never does. The incident carries the check (`legacy_font_sample`), the sampled pages and the numbers (score, glued punctuation, ligatures, Devanagari), and the acquire summary counts `legacy_font_sample:<verdict>`, `legacy_font_sample_pages` and net `legacy_font_sample_pages_saved` | `fmd/acquire/legacy_font_probe.py` (`select_sample_pages`, `slice_pdf_pages`), `fmd/acquire/tiers.py:_legacy_sample_before_t2`, `fmd/orchestrate/acquire.py`, `config/acquire.yaml` |

Measured on the local snapshot corpus (offline, no OCR): the Kruti-Dev annual
reports (55/56 pages) and the Nudi Kannada report (247 pages) are
`legacy_font_only`; the mixed Hindi report (Kokila/Mangal + Kruti Dev) is
`mixed`; the English self-study report that was T3'd as legacy-font is
`unicode_text_layer` (its fonts are Times/Helvetica). Probe cost is 0.1-0.5 s
for typical documents, ~3 s for a 247-page scan, ~6 s for a 1,331-page one.

Residual risk: the probe judges the *source* text layer, so it cannot see a
document whose fonts are ordinary but whose text fingerprint is a false
positive - those still convert (the sample above now decides them) and are still
parked after OCR by `_record_legacy_font`. The detector's false-positive rate on
English prose (glued punctuation, accidental `.k`/`dq` clusters) is the next
defect to fix, not something this probe masks. A legacy font that declares a
full Unicode repertoire in its `cmap` and `OS/2` is classified Unicode and
converts (safe: never wrongly parked, but no pages saved).

The font probe's own premise is not supported by the stored corpus either:
re-running it offline over the source PDFs of 44 stored parses, 3 documents it
classifies `legacy_font_only` were all decoded by OCR into real Devanagari
(20,235-35,147 chars: true Kruti Dev / Chanakya pages). A legacy-font-only text
layer is therefore a *candidate* for OCR, not proof that OCR will fail; the
sample would decide those too, but they are parked by the probe today. The
sample's own residual risk is sample noise: 3 spread pages may miss a decodable
section of a large document, so the rule requires the whole sample to stay
mojibake and any Devanagari to veto the park - raise
`legacy_font_sample_pages` to shrink that risk.

## 28. Programme credential scope: a Master's MLT was ranked as a bachelor's (2026-12-17)

Deep analysis of drained13i: programme 312 (`Master of Medical Laboratory
Science - Medical Biochemistry`) materialised `in_scope=true` with
`scope_tier=rule` (`rule_include:medical\s+lab(oratory)?\s+(technolog|science)`)
and review reasons `credential_level_defaulted`,
`attribute_programme_ambiguous`, `possible_duplicate_programme_name`. The 9
in-scope rows covered 5 institutions / 7 names, 7 of 9 were `needs_review`, only
programmes 4 and 290 were review-clean - and all 9 were scored. The include
pattern only asked "does the name say laboratory science?", and a Master's does.
`config/sources.yaml` had no postgraduate credential term, so
`credential_default: degree` invented a bachelor's for it;
`config/programmes.yaml` had no postgraduate exclude; and the score loop only
gated on `in_scope`, never on `needs_review`.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D38.1 | The credential default was `degree`, so a Master's with no matching term was stored as a bachelor's | `credential_default: unknown` and a `postgraduate` rule matched FIRST (`master`, `m sc`, `msc`, `post graduate`, `postgraduate`, `m phil`, `mphil`, `ph d`, `phd`; "Post Graduate Diploma" is both, so postgraduate wins). A name with no credential word is `unknown` + `credential_level_defaulted`, never a guessed degree | `config/sources.yaml:programme_mapping`, `fmd/ingest/programmes.py` |
| D38.2 | The IN taxonomy matched only the field words, never the credential, so a postgraduate MLT name was admitted by the include | Exclude patterns `\bmaster\b`, `\bm\s?sc\b`, `post\s?graduate`, `\bm\s?phil\b`, `\bph\s?d\b` (normalisation folds punctuation, so M.Sc. is `m sc` and Ph.D. is `ph d`). Exclude beats include | `config/programmes.yaml:countries.IN.exclude_patterns` |
| D38.3 | `needs_review` was a display flag only: the score loop ranked the row like any other | The loop holds review rows out before loading claims or scoring, counts them (`needs_review`), and emits one `[needs-review]` line per held row; the row and its claims stay for the review queue. The coverage diagnostic applies the same gate | `fmd/orchestrate/score.py:score_programmes`, `fmd/cli.py:_cmd_coverage_report` |
| D38.4 | The `programmes.credential_level` CHECK and the Pydantic boundary only knew the four bachelor's-relevant values, so honest postgraduate/unknown rows could not be stored | Migration 0026 widens the CHECK to `postgraduate` and `unknown` (forward-only; existing rows untouched); `ProgrammeCreate` and the web enum accept the same vocabulary | `db/migrations/0026_programme_credential_levels.sql`, `fmd/db/repositories.py`, `apps/web/lib/types.ts` |

Residual risk: a postgraduate name without one of the matched tokens (e.g.
`Doctor of Philosophy in Medical Laboratory Science`) is not rule-excluded; it
goes to the semantic tier and, if unresolved, stays `needs_review` -> unscored
(never ranked). Existing rows keep their stored `credential_level` until the
next materialise/requalify. Holding review rows out of scoring intentionally
shrinks the ranked set until the review queue is drained.

## 29. Enumeration cursors: terminal domains and a page cap that never resumed (2026-12-17)

Deep analysis of drained13i: `crawl_enumeration` held 97 `done` and 50
`in_progress` rows. 30 of the in_progress rows had `pages=0`, and at least 16 of
those belonged to an `institution_domains` row already marked `skipped` (25
robots_disallow, 4 unreachable, 1 http_500): the domain was dead but its cursor
still counted as pending work. Separately, done cursors still held 1728 queue
entries (148 more in in_progress): the adapter declared a walk done when
`pages >= max_pages_per_domain` even with a non-empty priority queue, after
which the recrawl policy parked the half-walked domain for 90 days.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D39.1 | A skipped domain's cursor stayed `in_progress`, so `has_incomplete` kept `--until-drained` alive on a domain nothing would walk | When a domain is marked skipped, its cursor is saved `done` with `done=true` and `terminal_reason` (the same `adapter_no_progress:<reason>` the queue records); the cursor keeps its page count and first error | `fmd/orchestrate/orchestrator.py:_mark_domain_outcomes`, `_finalise_skipped_cursors` |
| D39.2 | `done` was set when the page cap was reached, leaving a done cursor with a non-empty queue | `done = yield_stopped or not queue`: a cap or cycle-budget stop stays `in_progress` and the domain stays `queued` (partial) | `fmd/adapters/institution_site.py:_crawl_stream` |
| D39.3 | The page window was cumulative, so a resumed cap stop would pop nothing and stay in_progress forever | `max_pages_per_domain` bounds one call (`walked` counter) while `pages` stays cumulative in the cursor for the record. The loader already sizes the queue as "one cycle must serve every admitted domain's full per-domain cap", so the cap is a per-call window and a cap stop actually resumes | `fmd/adapters/institution_site.py:_crawl_stream`, `fmd/config/loader.py` |
| D39.4 | `has_incomplete` counted every `state <> 'done'`, including cursors of terminal domains | The probe excludes cursors whose host matches a `planned`/`skipped` institution domain; a requeued domain counts again | `fmd/db/repositories.py:CrawlEnumerationRepo.has_incomplete` |

Residual risk: the domain match in `has_incomplete` is textual (host only,
scheme/path/case aside), so a domain whose stored `seed_url` host changed after
the cursor was written can still count once. The cap is now per call, so a
pathological domain can walk up to `max_pages_per_domain` every cycle until its
BFS queue empties (each cycle is still bounded by `pages_per_cycle` and the
per-domain politeness limits). A yield stop still leaves its queue in a done
cursor: that is intentional (the rule declares the domain not worth more
budget) and a done cursor is never resumed.

## 30. Missing parse for a queue document: defer to acquire, never fail the run (2026-12-17)

Deep analysis of drained13m: cycle 2 aborted the whole chain
(`child_nonzero at stage 'extract' (exit 1)`) while the same cycle's `acquire`
reported `selected 0, parsed 0` (`phase_reason: no_work`). The extract summary
held `abstained 13`, `missing_parse_cache 13`, `extracted 0`, `llm_calls 0`: the
gap-fill drain re-asked 17 pending requests over 13 already-extracted snapshots
whose parse the cache no longer held, and the stage's "nothing extracted"
exit rule turned those deferrals into a failed stage. A second disagreement was
in the queue itself: acquire selected with `tool_version` alone while extract
selects with the full resume key `(tool_version, prompt_version, model)`, so a
snapshot extracted under an older prompt/model stayed in extract's queue but
left acquire's - acquire never made its parse.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D40.1 | A missing parse was counted `abstained`, so the all-deferred run tripped the "nothing extracted" failure rule | It is a deferral: one bounded `retry_state` row (stage `extract`, reason `missing_parse_cache`) per attempt, `missing_parse_cache` + `deferred` counters, an outcome with `outcome: deferred`, and a `needs_review` park with `extract_retry_exhausted:missing_parse_cache` at the bound. Deferrals never feed the failure rule | `fmd/orchestrate/extract.py:defer_missing_parse`, `Extractor._handle_outcome`, `BatchedRunner._run_cache_only` |
| D40.2 | The gap-fill drain settled every request whose re-ask found no parse as `failed`, losing the request | With `missing_parse_cache` the requests stay pending (`gapfill_requests_deferred`) for the next acquire; the snapshot's bounded retry row bounds the repeats, and at the bound the document parks and its requests settle against the park | `fmd/orchestrate/extract.py:_consume_gapfill_requests` |
| D40.3 | After a CUDA window, a document with no acquisition row was handed to the cache-only extractor even when the cache held no parse, producing a misleading abstain | `_extractable_after_acquire` keeps a rowless document only when the cache actually holds its parse; the rest are deferred with the same retry row | `fmd/orchestrate/batched.py:_extractable_after_acquire` |
| D40.4 | Acquire and extract could disagree on the ready set (different resume-key fields) | The acquisition stage forwards the extractor's resume key (`prompt_versions` + `model`) to `list_extractable`, so acquire never skips a snapshot extract selects | `fmd/orchestrate/acquire.py:AcquisitionStage.plan`, `fmd/orchestrate/orchestrator.py:acquire`, `_extract_resume_model`, `fmd/orchestrate/batched.py:_acquisition_stage` |

Residual risk: a genuinely broken child conversion still fails the run
(tested): only a missing parse is a deferral. If a parse is lost while its
extraction survives (cache policy change, object-store loss), acquire only
re-makes it when the extract resume key re-admits the snapshot; the gap-fill
path parks the document at the retry bound for a human instead of looping.

Update 2026-12-18: the retry is now owned by acquire (D41.1), which is the
stage that can convert the document; the extract-stage row and
`extract_retry_exhausted:missing_parse_cache` park reason above are superseded
by the acquire row and `acquisition_failed:missing_parse_cache`.

## 31. State-health college lists: type/state left UNKNOWN on every entity (2026-12-17)

Deep analysis of drained13i: 569 entities created from state health-university
college lists carried no website, `institution_type` or state, and the run
created zero new institution domains - so every one of them was an entity with
no attribute and no crawl seed. The payload is not silent: the RUHS list prints
"GOVERNMENT DENTAL COLLEGE", "COLLEGE OF NURSING", "PHARMACY COLLEGE", ... and
each publishing university is in one state. NABH stays UNKNOWN: its payload
genuinely prints only a name (documented at `config/sources.yaml:nabh_hospitals`).

| ID | Cause | Fix | Where |
|---|---|---|---|
| D41.1 | The college-list ingester read only the college name and an off-host link; the type word in the name and the university's state were never derived | `college_list.type_patterns` (ordered explicit tokens, including the source's own printed spellings) maps a printed name to a type; `per_domain.<host>.state` is stamped as the source's own state context. No match stays UNKNOWN (never a default). A website still comes only from a link the page prints | `fmd/ingest/colleges.py:college_records_from_html`, `college_type`, `per_domain_state`; `config/sources.yaml:state_health_universities` |
| D41.2 | No metric said what a source supplied field by field, so 569 empty entities looked like a successful parse | The `college_list` outcome carries `fields` (`institution_type`/`state`/`website` counts), aggregated per source in the run metadata | `fmd/orchestrate/ingest.py:_ingest_college_list`, `_source_metrics` |

On the stored RUHS document (573 colleges): 550 typed (296 pharmacy, 179
nursing, 39 medical, 15 physiotherapy, 8 dental, 7 public health, 6
paramedical), 23 genuinely untyped (e.g. "MAHATMA GANDHI ENGINEERING COLLEGE"),
573 stated Rajasthan, 0 websites (the page links no college site).
`INVENTORY_EXTRACTOR_VERSION` is bumped to 1.2.0 so already-marked documents
re-ingest under the new parser.

Residual risk: the type is a word match on the printed name, so a college that
names its type only in its course list stays UNKNOWN; first-match-wins means a
"College of Nursing" attached to a medical institute is nursing (the specific
type wins by design). The state is the university's own state - an affiliated
college outside it would be mis-stated, but affiliation is state-scoped and no
state is ever parsed from a college name. Existing entities are filled through
`EntitiesRepo.update_details` (COALESCE), so a re-ingest never clears a value.

## 32. Programme review dead end: ambiguous attributes and MLT/MLS synonym duplicates (2026-12-18)

Deep analysis of drained13t: 24 programmes, 8 in scope (all MLT/MLS names), but
6 of the 8 in-scope rows were `needs_review` in three synonym pairs at the same
institution (31/32, 194/195, 311/332), all carrying
`attribute_programme_ambiguous` (added whenever one entity had several
programme-name claims), some also `possible_duplicate_programme_name` and
`recognition_value_ambiguous`. `review_audit` had 0 rows and the e2e chain has
no adjudication stage, so the queue was a dead end: `score` skips
`needs_review`, and only 2 of 8 in-scope programmes were ranked.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D42.1 | `attribute_programme_ambiguous` was raised for every institution with more than one programme name, even when each claim was attributable | A claim qualified with a programme name proves only that programme; an entity-level claim (no qualifier) is resolved from the best claim per field and its claim id stays in `field_sources`. Claims qualified to a different programme are never used | `fmd/ingest/programmes.py:_best_claim`, `_draft_for_name` |
| D42.2 | MLT/MLS synonym names at one institution were only flagged, never adjudicated, so they could never leave review | `programme_mapping.synonym_groups` declares canonical-name groups as registry data; members at one institution fold into the best-backed draft (gaps filled from the folded member, claim ids kept) and the folded name is recorded in the run summary. Undeclared similar names still stay in review | `config/sources.yaml`, `fmd/ingest/programmes.py:_adjudicate_synonyms` |
| D42.3 | A duplicate row materialised before the synonym group existed stayed `needs_review` forever | The materialise write path folds it into its survivor with `merge_into` (cost items moved, row deleted, claims untouched) and records the merge audit entry; a dry run plans only | `fmd/ingest/materialise.py:_fold_existing_duplicates` |
| D42.4 | The declared synonym group never matched a printed spelling (`merged: 0` in every cycle): alias resolution was exact-only, so the singular "Bachelor of Medical Laboratory Science" and forms like "… (B.MLS)" produced keys the group does not contain | Alias lookup indexes the singular fold of every declared spelling and resolves a parenthetical credential abbreviation, trusted only when the surrounding name does not assert a different credential (a Master's is never relabelled a bachelor's by `(B.MLS)`); `B.Sc. MLS` is declared. The fold audit entry now also names the synonym group | `fmd/ingest/programmes.py:normalise_programme_name`, `_alias_index`, `config/sources.yaml` |
| D42.5 | `names_are_similar` flagged any pair sharing three tokens, so a PG diploma in Analytical Chemistry "duplicated" one in Geriatric Medicine and a Master's "duplicated" a bachelor's | Credential level is compared first: two different known levels are never duplicates. Within one level only shared *subject* tokens count (credential vocabulary comes from `credential_rules`); with no shared subject only a near-identical spelling is flagged. UNKNOWN against a known level still flags | `fmd/ingest/programmes.py:names_are_similar` |

Residual risk: a synonym group is a registry assertion; if an institution really
runs both a B.Sc. MLT and a BMLS programme the fold keeps one row. The group is
deliberately narrow (`bsc mlt`/`bsc mls`), and a different qualification (DMLT,
M.Sc.) never joins it. Recognition values that do not parse remain
`recognition_value_ambiguous` in review - the value is UNKNOWN, never a guess.

## 32. Retry ownership: a missing parse is acquire's clock, and gap-fill deferrals name their due time (2026-12-18)

Deep analysis of drained13t: 22 snapshots carried
`retry_state(stage=extract, last_reason=missing_parse_cache)` at attempts 2-3/5
with the next retry hours away, and gap-fill requests 336-339 were pending with
parses and extractions present but deferred every cycle because their targets
sat in that extract backoff (next retry 19:55; the run ended 19:46). Both
queues select through `SnapshotsRepo.list_extractable`, so the extract row
blocked acquire - the only stage that could convert the document. Deferrals
were counted but carried no due time, so nothing said when the work would run
again.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D41.1 | `missing_parse_cache` was recorded as an extract retry on the snapshot, blocking acquire too | It is recorded on the document's acquire row; a snapshot extract row reserved for the attempt (or written for the same condition by the old code) is cleared, while a chunk-window row still bounds extraction. At the bound the document parks `acquisition_failed:missing_parse_cache`. Migration 0029 deletes the pre-routing extract rows (their attempts were spent on a stage that never did the work; acquire starts from its own budget) | `fmd/orchestrate/extract.py:defer_missing_parse`, `db/migrations/0029_retry_missing_parse_acquire.sql` |
| D41.2 | A gap-fill request deferred by a retry backoff was a bare counter: no due time, and the drain could end minutes before the retry was runnable | The deferral appends an outcome naming the request ids, the reason and the `due_at` from the owning retry row; the extract drain waits for a retry due within `gapfill.budgets.retry_wait_s` (900 s, measured from the 9-minute case) before starting the server, and leaves a later one pending for the next run | `fmd/orchestrate/extract.py:_record_gapfill_deferral`, `fmd/orchestrate/batched.py:BatchedRunner._wait_for_gapfill_retries`, `config/gapfill.yaml:budgets.retry_wait_s` |
| D41.3 | The drain probe only excluded extract backoff, so an acquire-backed request would keep `--until-drained` spinning | `GapfillRequestsRepo.has_pending` applies both gates exactly like `list_extractable` (snapshot extract row and document acquire row) | `fmd/db/repositories.py:GapfillRequestsRepo.has_pending` |

Residual risk: the wait is bounded by `retry_wait_s`, not by the run's own
timeout; a retry due inside the horizon delays the drain by at most the
horizon. A target whose retry row is exhausted still leaves its request pending
until a human or `--force` settles it (unchanged).

## 33. Recognition shadowing: an unreadable newest claim hid a proven UGC status (2026-12-18)

Deep analysis of drained13aa: entity 714 (Meenakshi) held claim 724
"Section-III & 12B" (parses to recognised), claim 1773 "recognised", and the
newest claim 1790 "DEEMED TO BE UNIVERSITY U/S 3 OF UGC ACT, 1956". Selection
was latest-wins and only the chosen claim was normalised, so claim 1790 - whose
wording the parser did not know - shadowed both readable claims:
programmes 194/195 materialised `recognition_status = unknown` with
`recognition_value_ambiguous` and were blocked from scoring. Overall 1,263 of
1,298 recognition claims were parseable (1,100 UGC 2(f), 96 Section-III,
67 12B, 5 NAAC); 29 were not.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D43.1 | One unreadable newer wording shadowed every older readable recognition claim | Recognition walks claims in the existing preference order (confidence, then id) and takes the first that normalises to a KNOWN status; the proving claim id stays in `field_sources`. When none is readable the best claim is kept so UNKNOWN is still recorded with its reason | `fmd/ingest/programmes.py:_best_recognition_claim`, `_draft_for_name` |
| D43.2 | `parse_recognition_value` did not know the statutory names "deemed to be university" (s.3 UGC Act) or "Section 12 B" | The component patterns read "deemed (to be) university" as section3 and "12 B"/"12(B)"/"12B" as 12b. Unknown wording is still UNKNOWN, never guessed | `fmd/recognition.py:_COMPONENT_PATTERNS` |

Residual risk: the claim walk only covers programme materialisation; the score
insight still reads `index.latest(...)` and may quote the unreadable claim while
the programme row carries the resolved status. A wording outside the component
vocabulary ("institution of national importance", a bare "Accredited") stays
UNKNOWN with its review reason.

## 34. Fee claims: complete tuples only and refund policies out of the fee family (2026-12-18)

Deep analysis of drained13aa: the corpus held 62 `fee_structure`-family
documents (39 without entity) and fee claims (`fee.tuition`, `exam.fee`,
`fee.period`, `fee.currency`, `fee.academic_year`), yet `cost_items` and
`financing_options` were empty. The fee extraction outcomes were dominated by
refusals that each carried a real reason: `unparseable_unit` (the parsed value
cell was a bare number while the same row printed "rupees"), `missing_period`
(a document-level period sibling that stated no period), `ambiguous` (one quote
printed twice, or a row context that did not match), and `unresolved` (the quote
was not found after normalisation). Separately, documents titled "Fee Refund
Policy" / "Refund of Fees" were planned as `fee_structure` because the family
vocabulary matched the word "fee" - a source fault, not a fee table.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D44.1 | Verified fee claims had no write path to `cost_items`: the repository could only read the table, so a complete extracted fee was invisible to the API and the TCOA model | `fmd/ingest/cost_items.py` materialises a cost row only from a complete sourced tuple (amount + currency + period, + academic year in `basis` when printed). The `fmd programmes materialise` stage runs it beside the exam windows, replaces a claim's old rows atomically, and removes a row whose claim lost its support | `fmd/ingest/cost_items.py`, `fmd/db/repositories.py:CostItemsRepo`, `fmd/cli.py:_cmd_programmes_materialise` |
| D44.2 | A refund policy inherited the fee family from its title and was acquired as fee-structure evidence | Refund wording is a negative for the fee family in every channel (URL, anchor, text phrases only - a refundable deposit line is still a fee structure), in filename family hints, and in the institution-site fee evidence type (default and `config/sources.yaml`) | `fmd/plan/rules.py`, `fmd/plan/roles.py`, `fmd/adapters/institution_site.py`, `config/sources.yaml` |
| D44.3 | A table row printed "rupees" once but the parsed value cell held a bare number, so the claim was rejected as `unparseable_unit` even though its own row declared the currency; a document-level "rupees"/academic year printed twice was also rejected as ambiguous | When the span and value cell carry none, the resolved row quote is borrowed only if it names exactly one currency (`currency_source=row`); two currencies stay ambiguous and reject. `fee.currency` and `fee.academic_year` are `value_neutral` (currency is now an eligible non-numeric kind), so repeated occurrences that parse alike resolve through the scope ladder and record `disambiguation=value_neutral`; two different years still reject | `fmd/extract/validate.py:_money_derived`, `_VALUE_NEUTRAL_KINDS`, `fmd/extract/schemas/fee_structure.py` |
| D44.4 | `cost_items 0` was unexplained: partial tuples, totals, exam fees and rejected claims left no trace in the stage counts | Every examined fee claim lands in exactly one bucket - a cost item, a context claim, or `cost_item_skipped.<reason>` (claim rejection reason, missing currency/period, non-representable period, aggregate total, no/ambiguous programme, wrong document role). Pre-claim extraction refusals (a bare number, a missing period, a repeated quote) are counted separately as `fee_extraction_skipped.<reason>` from the latest extraction of each snapshot, excluding any field a window resolved. Rows are refused, never defaulted or annualised | `fmd/ingest/cost_items.py:plan_cost_items`, `skip_counts`, `extraction_skip_counts`, `fmd/db/repositories.py:CostItemsRepo.extraction_outcome_counts` |

Residual risk: a semester fee is a printed period the `cost_items` CHECK does
not have (`one_time | per_year | per_month`), so it is refused with
`period_not_representable.per_semester` rather than annualised; a fee document
from an institution with several programmes is `ambiguous_programme` until the
family can attribute a programme name; and extraction-level refusals that never
became claims are still counted by the logs manager, not by cost
materialisation. Image-only fee tables remain covered by the existing gap-fill
collector (an unreadable table is `unresolved`/`not_visible`, a read document
that does not print the fee is `not_in_source`), pinned in
`tests/test_gapfill_collect.py`.

## 35. Programme rows outlive their keys: reconcile stale rows into the current row (2026-12-19)

Deep analysis of drained13ac: the last materialise entry list had 81 rows
(`programmes: 81`) while the `programmes` table held 85. The four rows absent
from the plan were in-scope, clean rename/alias leftovers (institutions 36, 36,
431, 1192) and all inherited their institution's score through
`fmd/api.py:get_programme` (`latest_for_entity(programme.institution_id)`) -
they were not orphaned, just permanently duplicated. `merge_into` existed but
was only called for synonym-fold duplicates; `merged` was 0 in every cycle
because the write path only upserts: a key that disappears from the plan is
never reconciled, so its row blocks scoring as `needs_review` forever.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D45.1 | Materialisation never reconciled rows whose normalised name left the plan (rename, alias or normalisation change), so the table grew a permanent duplicate per drift while the stage count only reported the current keys | After materialising, per institution, every stored key outside the plan's current set is folded into the most similar current entry with `merge_into`; the audit entry (ids, names, merge status, repo stats) is part of the result and the run summary, and the fold counts as `merged`. A current row is never a source, a second pass finds nothing, and a stale row with no current row at its institution is kept and reported (`no_target_row`) rather than deleted. `merge_into` now inherits `field_sources` the survivor lacks (survivor wins on a shared predicate), re-points `cost_items`, refuses a self-merge or a missing target, and returns the counts | `fmd/ingest/materialise.py:_reconcile_stale_rows`, `fmd/db/repositories.py:ProgrammesRepo.merge_into` |

Residual risk: the canonical row is chosen by name similarity - `field_sources`
overlap cannot discriminate because entity-level claims are shared by every
programme of an institution. A later forced upsert replaces the survivor's
`field_sources` with the current plan's map, so an inherited entry survives only
until the next `--force` rewrite (the claim itself is never deleted; only the
row's provenance map entry is dropped). Institutions with no current row are
left untouched by design.

## 35. Score read paths: a gated programme never inherits its entity's score (2026-12-19)

Deep analysis of drained13ac: scores are entity-keyed, but the programme detail read path served
`ScoresRepo.latest_for_entity(programme.institution_id)` without checking the programme's own
gate. 22 programmes sat at scored institutions and 9 of them were `needs_review` or out of scope
yet carried a score they were explicitly gated from - e.g. programme 1661 "M.SC MEDICAL LABORATORY
TECHNOLOGY" (postgraduate, needs_review), 312 "Master of Medical Laboratory Science - Medical
Biochemistry", 194/195 at institution 714, and institution 1107's composite 69.28 served for its
M.Sc MLT. The scoring stage refuses these rows (scope guard), but the read API served the entity
score anyway.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D45.1 | The detail read path joined the entity score to every programme without applying the programme's own gate | `_latest_score(database, programme)` returns `None` unless `is_scoreable(programme)` (in scope, not needs_review) and only then reads `latest_for_entity`; the detail and admin rerun paths both use it | `fmd/api.py:_latest_score`, `get_programme`, `scoring_rerun` |
| D45.2 | Rankings and compare already gated, but nothing proved the detail path did | DB test seeds one institution with a clean, a needs_review and an out-of-scope programme plus one stored score: detail serves it only for the clean row, the filters payload carries no score, compare answers 422 and rankings exclude both gated rows | `tests/test_api.py:test_gated_programme_detail_never_serves_the_entity_score` |

Residual risk: the score is still entity-keyed and shared by every scoreable programme of an
institution; a gated programme's page now shows no score, while its claims/evidence panels still
show entity evidence (that is evidence, not a score). No other read surface joins a stored score
to a programme.

## 36. Plan limbo: settled verdicts were counted as unplanned backlog forever (2026-12-19)

Deep analysis of drained13ad: `corpus_unplanned` grew every cycle while the corpus grew -
`{duplicate: 48, missing_family: 470, needs_review: 362, unresolved_entity: 53}` (cycle 1) ->
`{53, 516, 400, 72}` (cycle 6), 1,041 documents - and only 34 documents were selected for
extraction in 148 minutes (7, 9, 0, 10, 7, 1), 24 refused, 307 extractions for 3,088 documents
(9.9%). Of the 1,284 documents with both `extraction_family` and `entity_id`, only 263 were
`plan_state='linked'`; the rest were abstained 540, needs_review 395, not_applicable 86. The
planning pass itself reported `plan.skipped_terminal` 905 -> 1,095: the settled verdicts were
being held out of every queue correctly, but the corpus tally still counted them as unplanned -
one permanent backlog row per document the planner had already finished with. `needs_review`
had no outcome accounting at all: a row either left review when a re-read linked it, or stayed
there forever with no counter saying which happened.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D46.1 | `count_unplanned` bucketed by family/entity/state only, so a document settled `terminal` (or with a spent retry row) stayed in `missing_family`/`needs_review` for the life of the corpus and the tally grew with the corpus instead of with the work | The count joins `retry_state` (`stage='plan'`) and partitions: actionable `missing_family` / `needs_review` / `unresolved_entity` only while a later planning run can still change them; `settled` for a terminal/spent row; `parked` for a `needs_review` row in the human queue. `Extractor._count_unplanned` reports `corpus_settled` / `corpus_parked` separately, so `corpus_unplanned` measures work left | `fmd/db/repositories.py:DocumentsRepo.count_unplanned`, `fmd/orchestrate/extract.py:_count_unplanned` |
| D46.2 | A `needs_review` row had no recorded outcome: the retry queue re-read it, but nothing counted whether the read cleared it or parked it, so the queue could grow silently | Every re-decided review row is counted: `plan.review_cleared` when it leaves review (a link or a terminal answer), `plan.review_parked` when it stays. `summary.metadata['plan_outcomes']` records `newly_linked`, `newly_settled`, `review_cleared`, `review_parked` per cycle | `fmd/orchestrate/plan.py:PlanningPass.run` |
| D46.3 | The bounded `family_undetected_text -> family_undetected_exhausted` settlement existed only in the planning pass; the extract-time `PlanStage` (where most documents are read) kept buying backoff slots for the same digest and planner version | `bound_family_undetected` is one shared helper; both stages settle the terminal reason after `retry.family_undetected_max_attempts`, and a changed text digest or planner version still starts a fresh series | `fmd/orchestrate/plan.py:bound_family_undetected`, `PlanStage.run`, `PlanningPass.run` |
| D46.4 | A document that reached its retry bound was parked but its ledger row stayed non-terminal: no queue selects it and the terminal re-open scan never sees it, so a later entity hint or planner version could not bring it back | Parking at the bound also settles the row (`settle_terminal`) with the settlement fingerprint (planner version, entity hint), so it is a terminal verdict that the existing re-open rule can re-decide when an input changes | `fmd/orchestrate/plan.py:_park_if_exhausted`, `PlanningPass.run` (`RETRY_EXHAUSTED`), `PlanStage._settle_failure` |

Residual risk: `needs_review` is the human queue and still grows with the corpus until a person
works it - a moved planner version or a newly learned entity hint re-opens a settled row, but
there is no automatic adjudicator for "ambiguous family" or "ambiguous entity" beyond the
planner's own rules. The settled/parked split is a partition of `retry_state`: a row parked
before this change without a terminal record is counted by the spent-attempt test (or stays
`needs_review` until its next bounded read settles it). `--force` still re-reads settled rows
on request; that is the explicit override, not a fallback.

## 36. Recognition fall-through in the scorer: a grade claim shadowed a readable status (2026-12-19)

Deep analysis of drained13ad: the recognition walk added to programme materialisation (§33,
D43.1) was never mirrored in scoring. Entity 279's latest
`accreditation.institution_recognition_status` claim is 2234 ("A++",
`qualifier.recognition_kind='naac_grade'`) while an older "Section-III & 12B" claim under the
same predicate was never tried: the academic-quality collector read only the latest claim, so
claim 2234 was recorded as `value cannot be scored under the configured method` and no
component was produced. 15 entities in the run had a latest status claim that is not scorable
as recognition (bare A, A+, A++, B, Five Star...), including scored entities 279, 714, 778
and 834. This closes the residual risk recorded under §33 for the score insight as well.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D46.1 | Scoring took only the newest recognition claim, so an unreadable or grade-valued newest claim hid older readable status claims under the same predicate | The recognition walk (`choose_recognition_claim`) lives in `fmd/recognition.py` and both materialisation and scoring call it: a real status outranks a NAAC grade whatever the recency, an unreadable claim never ends the walk, and the fallback stays the best claim so UNKNOWN keeps a real claim id. `recognition_rank` is the one classifier (status 0, grade 1, unreadable None) | `fmd/recognition.py:choose_recognition_claim`, `recognition_rank`; `fmd/ingest/programmes.py:_best_recognition_claim`; `fmd/score/sub_scores.py:_recognition_claim_for_rule` |
| D46.2 | A bare grade in a recognition slot had no transform: the parser needs a context word, so "A++" read as UNKNOWN while `recognition_grade` already knew it | `_component_score` routes grade-valued recognition wording to the `naac_grade` transform; it is never scored as a status (a grade is quality evidence, not recognition) | `fmd/score/sub_scores.py:_component_score` |
| D46.3 | Every unusable claim of the predicate was collapsed into one rejection (the latest only) | Each claim the registry refuses, or that reads as no configured value, keeps its own `rejected` entry with predicate, claim id and reason; the entity's academic quality is built from the best readable claim | `fmd/score/sub_scores.py:_recognition_claim_for_rule` |
| D46.4 | The mandatory recognition insight still used `index.latest(...)` per predicate and could cite the shadowing claim | The insight uses the same walk over the predicate pools (programme scope first, then institution scope) | `fmd/score/__init__.py:score_programme`, `fmd/score/sub_scores.py:best_recognition_claim` |

Residual risk: a readable grade that loses to a readable status is not recorded as rejected -
it is valid evidence, not rejected - so its own grade transform is not applied when a status
exists (the same best-only principle as materialisation, no double counting). A
`accreditation.naac_grade` claim whose value is wordy prose is still not parsed by the grade
transform (unchanged). A wording outside the parser's component vocabulary stays UNKNOWN with
its per-claim rejection reason.

## 37. Drain crawl budget: the frontier sizes the cycle, not `--limit` (2026-12-19)

Deep analysis of drained13ad (`--until-drained --max-cycles 6 --limit 50`): the drain
probe is honest (`deferred 25049 ≈ queued 25050 - admitted`), so the loop was effectively
`--max-cycles`, and the frontier grew 21034 -> 25050 (+4016) in 2.5 h. Each crawl cycle
enqueued 1438-2605 refs (discovery is deliberately not attempt-bounded) but attempted only
50, because the global `--limit 50` was handed to crawl as its attempt budget. Crawl was
88% of the run and the queue still grew: the budget starved the drain instead of bounding it.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D47.1 | A drain sized crawl from the operator's global `--limit`, so attempts could never match discovery and the frontier grew every cycle | In `--until-drained` mode the crawl attempt budget is derived from the due frontier backlog (`drain_crawl_budget(probe.crawl_due)`), so a cycle consumes the queue; `--limit` keeps bounding every other stage and an explicit `--stage-limit crawl=N` still wins | `fmd/cli.py:_cmd_pipeline_run`, `fmd/orchestrate/pipeline.py:drain_crawl_budget`, `probe_drain` |
| D47.2 | The derivation was invisible in the run record | `metadata.drain` records `budget`, `queued_at_start`, `due_at_start`, `attempted`, `done_at_start`, `done_after` and the per-source attempted/deferred maps | `fmd/orchestrate/crawl.py:Crawler.drain` |
| D47.3 | The aggregate real-work gate compared crawl attempts to the registry's small bounded-run limit (140), so a correctly budgeted drain would have failed as "unbounded" | The gate accepts a per-stage limit override; the drain passes the largest crawl budget it planned, while a bounded run keeps the registry bound | `fmd/orchestrate/pipeline_gates.py:check_stage_record`, `check_real_work_records`, `fmd/orchestrate/pipeline.py:real_work_gate_failures` |

Residual risk: a drain now spends the whole backlog per cycle, so one cycle over a 25k frontier
is long by design (the stage timeout scales with the budget up to `timeout_max_s`); `--max-cycles`
stays the operator bound and the manifest names what remains. The budget bounds attempts, not
the per-domain rate: robots and the per-domain politeness limits are unchanged.

## 37. Gap-fill request spin: an attempt with no output was re-planned just to retry it (2026-12-19)

Deep analysis of drained13ad: the same gap ids were planned twice by gap-fill
(requests 459-462, then 463-465; `request_attempts` 1 -> 2, status `pending`)
while every one of those cycles showed `queries=0, fetches=0, observations=0,
frontier_appended=0`. Extract then settled them `failed:field_exhausted` (121
of the 179 request rows in the DB). The first focused re-read had produced no
value and left the row `consumed` with one bounded attempt left; the only
requeue path was gap-fill planning the same gap again, so running the retry
cost a whole extra agent loop per gap.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D47.1 | A no-value consume below the attempt bound left the pair collectable, so gap-fill re-planned the same gap every cycle - a planner call per gap just to requeue the retry. | The extractor records the no-output attempt in the existing `gapfill_gap_cooldowns` ledger (`last_reason=reextract_no_output`, the registry's stalled backoff and bound): the pair is excluded from collection until the backoff elapses, so the retry waits instead of spinning. Counted as `gapfill_retry_cooled`. The request stays `consumed`; at the attempt bound consume settles it `failed`/`field_exhausted` (terminal, never re-collected). | `fmd/orchestrate/extract.py:_cool_gapfill_retry`, `GapfillCooldownsRepo`, `DbGapContext.list_gaps` |
| D47.2 | A pending request whose target's acquire retry was spent stayed `pending` forever: the document is parked and the drain probe reports no work, so no later cycle could settle it. | In the same drain that parks the document at the acquire bound, its pending requests are settled `failed` with the park reason (`acquisition_failed:missing_parse_cache`) instead of being deferred again - an exhausted field is never phantom queued work. | `fmd/orchestrate/extract.py:_consume_gapfill_requests` |

Residual risk: the retry still runs only when gap-fill re-plans the pair after its
cooldown (there is no other requeue path), so a run shorter than the backoff leaves the
request `consumed` until the next run - by design, and the census shows it. The default
bounds (3 cooldown attempts vs 2 request attempts) mean at most one cooldown per pair
before the request is terminal; a registry with `stalled_max_attempts` below
`max_attempts_per_field` would park the pair before the retry, which the error census
would show as a long-lived `consumed` row.

## 38. Fee fragments pair per document; totals and institution-level fees get an honest home (2026-12-19)

Deep analysis of drained13ad: `cost_items=0` while `fee_claims=51` and
`fee_context_claims=29`. The 22 skipped claims were dominated by verifier
rejections whose reason was a missing printed period ("the window does not
provide a printed period associated with this fee"), even though the same
documents carried 16 resolved `fee.period` claims: the period was printed, but
in another window than the amount, and the verifier only sees the amount's
window. One printed total (`fee.total_first_year`) was the only supported amount
and was refused outright. Two fees from an institution with no programme were
dropped as `no_programme`. Extraction refusals (261) were mostly abstains (201),
but 20 were `rejected.unparseable_unit` (a bare value cell whose row printed
the currency) and 17 ambiguous (one quote printed twice).

| ID | Cause | Fix | Where |
|---|---|---|---|
| D48.1 | An amount claim whose own span omitted the period was refused even when the same document resolved exactly one document-level `fee.period` claim - the fragments were never joined, although the registry declares `fee.period` document-scoped and the only source a fee span may inherit from | `plan_cost_items` joins fragments per extraction (one document) before refusing: an amount borrows the document's single printed period (and currency) and records `period_source=fee.period@document` / `currency_source=fee.currency@document` in `basis`. Two different printed periods stay `ambiguous_period_context`, no period stays `missing_period`; a joined semester is still `period_not_representable.per_semester`. Nothing is defaulted | `fmd/ingest/cost_items.py:_resolve_period`, `_resolve_currency`, `plan_cost_items` |
| D48.2 | The extractor emitted a bare repeated period word (`Annual`, `Semester`) as `fee_period`, which span resolution refused as ambiguous, so the amount was rejected for a missing period the document did print | `fee_structure@v7` requires the full printed period phrase (header/row wording) with `context` naming its table, forbids pairing an amount with another table's period, and forbids quoting a first-year total into a component | `fmd/extract/prompts/fee_structure/v7.md`, `config/ablation.yaml` |
| D48.3 | A printed first-year total was always refused, so the one supported amount of a document produced nothing | A total materialises only when no component prices the same (programme or institution, academic year): it is written as `misc` / "First-year total fee" with `basis` naming `aggregate=total_first_year`, never as tuition. Beside a component it stays `aggregate_total_refused`; two conflicting totals are `aggregate_ambiguous`; a duplicate is `aggregate_duplicate` | `fmd/ingest/cost_items.py:_reconcile_aggregates` |
| D48.4 | A fee from an institution with no programme row had no row shape and was dropped as `no_programme`, even when the document said the fee applies institution-wide | `cost_items.programme_id` is nullable and a new `entity_id` carries the institution scope (exactly one of the two is required). An institution-level row is written only when the printed claim text says the fee is institution-wide (`INSTITUTION_SCOPE`); otherwise `no_programme` stays. Programme rows are unchanged and `list_for_programme` never returns institution rows | `db/migrations/0032_cost_items_institution_scope.sql`, `fmd/db/repositories.py:CostItemsRepo`, `fmd/ingest/cost_items.py:_targets`, `_institution_scoped` |
| D48.5 | Nothing asserted that every fee claim lands in exactly one bucket, so a claim could be counted twice or lost while the stage counts still looked plausible | `plan_cost_items` asserts `claims == context_claims + skipped + claimed` (and `claimed` is emitted as `cost_items_claimed`), so the accounting is an invariant of the planner, not a reading of the log | `fmd/ingest/cost_items.py:plan_cost_items`, `fmd/cli.py:_cmd_programmes_materialise` |

Residual risk: the verifier still does not see a document-scoped period: a
money claim whose period was paired from another window can still be rejected
for "no printed period in the window". The fix here is extraction-side (v7
keeps the period in the amount's window whenever the table prints it) plus the
ingest join for claims that survive; closing the verifier side needs the period
and its source claim quote in the verify payload (a prompt-version change with
its own fixtures). A `per_semester` fee is still refused (the table has no
semester period), and an institution-level row is stored but not yet read by
the programme cost snapshot (`fmd/api.py` reads programme rows only).

## 36. Existing document-title rows were never retired (2026-12-19)

The creation refusal (D45.1, `v1/programme-identity-noise`) stops a
syllabus/curriculum heading from becoming a *new* programme row, but a row
materialised before it stays `in_scope=true, needs_review=false` and is scored
every cycle. Deep analysis of drained13ad: programme 1658 `B.Sc(MLT) Syllabus
2018-2019` (claim 1999) and 1684 `SYLLABUS FOR DMLT COURSE` (claim 2008).

| ID | Cause | Fix | Where |
|---|---|---|---|
| D49.1 | Materialisation reconciliation never revisited existing rows by identity; the creation guard only ran on drafts, so a title row already in the table kept its in-scope state forever | `_retire_document_title_rows` scans stored rows with the same `document_title_token` rule and parks a title row with `in_scope=false`, `scope_reason=document_title_not_programme_name`, `scope_tier=rule`, `needs_review=false`, plus an audit entry carrying reason, claim id and name. The row and its claims stay; it is excluded from the stale-key fold so it is never merged into a real programme. Already-retired rows and manual decisions are skipped (a second pass retires nothing) | `fmd/ingest/materialise.py:_retire_document_title_rows`, `materialise_programmes` |
| D49.2 | `fmd programmes requalify` re-scopes every row, so it could re-admit a retired title (the semantic decision for the name is cached as in-scope) | Title-named rows are never scoping candidates: requalify retires them with the same reason/tier and reports `retired`, or leaves an already-retired row unchanged; a manual decision is not overridden | `fmd/programmes/service.py:requalify_programmes` |

Scoring and ranking need no new gate: `is_scoreable` already refuses
`in_scope=false`, the score queue filters it, and the API read paths
(`_latest_score`, `_rankable`, compare) all go through that gate.

Residual risk: the rule is token-based, so a genuine programme named with a
document word ("... Curriculum ...") would be retired too; a manual decision
(`fmd programmes decide`) is the escape hatch and is never overridden.
Retirement scans through `ProgrammesRepo.list_all`; a duck-typed repo without
it skips the pass (the real repository has it).

## 39. Seatless programmes looked backed; seats gapfill + thin visibility (2026-12-28)

Deep analysis of drained13ad: seats filled on 1/85 programmes, medium 0,
affiliation 0; 12 of 23 in-scope programmes had no seats. Programme rows
were evidence shells (`seats` NULL, no `seats.intake` in `field_sources`)
but looked identical to backed rows in ranking/score surfaces.

| ID | Cause | Fix | Where |
|---|---|---|---|
| D50.1 | Nothing distinguished "no seats claim" from "seats backed" outside the raw column | Explicit thin reason `thin_no_seats_claim` everywhere absence matters: mandatory `seats_intake` insight (`kind=seats_thin`, UNKNOWN, never 0/50) in scoring, `seats_status=unknown` + `seats_reason` in API programme views (seated payloads unchanged), `seats_reason` per materialisation entry, and the `programmes_without_seats` stage count. Seatless rows stay scoreable (no `needs_review`): the reason is derived, never a gate | `fmd/score/insights.py:has_seats_evidence/seats_thin_insight`, `fmd/score/__init__.py`, `fmd/api.py:_programme_json`, `fmd/ingest/materialise.py` |
| D50.2 | A programme materialising without seats queued no follow-up: the seat-matrix evidence was never chased for institutions that already had programmes | The programmes stage queues ONE bounded request through the existing `gapfill_requests` queue (anchor = name-claim snapshot; field `intake`, predicate `seats.intake`; question only, never a value). Pending rows dedupe per cycle, the registry attempt bound (`max_attempts_per_field`) caps re-queues, and the existing cooldown ledger is honoured before queueing. Counted as `seats_gapfill_queued` / `seats_gapfill_skipped`; dry runs queue nothing | `fmd/ingest/materialise.py:_queue_seats_gapfill`, `ProgrammesRepo.materialisation_claims` (snapshot/document/family columns) |

Residual risk (source-or-pipeline, recorded not built): seat-matrix
documents for institutions that already have programmes still rely on the
existing global `url_priority` seat/intake tokens (`config/sources.yaml`)
and the planner programme-evidence gate — there is no cheap existing hook
that boosts them *because* the institution already has a seatless programme,
and building one (plumbing programme-known institutions into frontier
enqueue/planning) is new mechanism, deliberately not built here. The
gapfill anchor is the name-claim snapshot, whose extraction family is often
not `seat_matrix`: a focused re-read there can only answer when that
document itself states intake, otherwise it abstains and the bounded
attempts/cooldown settle it. Finding the seat-matrix document itself
(search/frontier) remains the gap-fill agent's existing job, triggered by
extraction gaps — a programme-level trigger for the agent (rather than a
re-extraction request) is the follow-up if seatless counts stay high.

## 40. Medium/affiliation were never extracted; thin visibility + gapfill (2026-12-28)

Deep analysis of drained13ad: `medium_of_instruction` filled on 0/85
programmes and affiliated university on 0/85. Investigation: programme
materialisation already consumed `curriculum.medium` /
`curriculum.affiliated_university` / `accreditation.affiliated_university`
claims (`fmd/ingest/programmes.py` mapping, `config/sources.yaml`), but no
extraction schema declared those fields, `config/predicates.yaml` had no
rows for them (only the bare filter-layer `medium_of_instruction`), and no
prompt asked for them — so the claims were never extracted, a pipeline
fault, not a source fault. The mapping also listed `programme.medium`,
which has no family/schema/predicate at all; removed as dead vocabulary.

Fix: `medium` + `affiliated_university` fields on the curriculum schema
and `affiliated_university` on accreditation (quote-first `ExtractedField`,
text), predicates.yaml rows (registry v2026-12-28.1), curriculum prompt
v6 and accreditation prompt v9 (v5/v8 kept). Materialisation entries now
carry explicit thin reasons `thin_no_medium_claim` /
`thin_no_affiliation_claim` (counted as `programmes_without_medium` /
`programmes_without_affiliation`; a present-but-unresolved affiliation
name keeps `affiliated_university_unresolved` and is not thin), and
DB-backed materialisation queues ONE bounded re-extraction request per
missing field through the existing `gapfill_requests` queue (pending
dedupe, registry attempt bound, cooldown ledger; anchor family must be
able to carry the field). Absent stays UNKNOWN (`NULL`, never `""`/0);
rows stay scoreable (no `needs_review` added).

Residual risk: extraction of the new fields needs a future extract run
(GPU) to produce real claims — offline/DB tests prove the wiring only.
The bare `medium_of_instruction` filter-layer predicate remains for
legacy claim fixtures; the canonical extraction predicate is
`curriculum.medium`, reaching filters via the materialised
`programmes.medium` column.

## 41. Score identity uniqueness and exclusion counting (2026-12-31, audit-fix W1-A patch review)

Two recorded decisions from the W1-A patch review:

1. **Migration 0036 dedupe is a deliberate, bounded exception to
   append-only scores.** Scores are append-only/versioned (invariant 8);
   0036 deletes all but the latest row per score identity
   `(entity_id, claims_hash, scorer_version, weights_version,
   predicate_registry_version, profile_hash)` (the last two coalesced
   from `result_json`, so pre-0034 NULL rows dedupe against each other)
   before adding the unique index. Justification: the deleted rows are
   exact re-persists of one identity (forced/concurrent reruns — the
   scratch DB held groups of 15 and 22 identical rows), indistinguishable
   to every reader (`latest_for_entity` already resolved the newest),
   not distinct evidence. Their insight sets follow via
   `ON DELETE CASCADE`. No other score history is removed, and new
   identities (predicate-registry or profile changes) still append.
2. **`claims_excluded` semantics on the DB path.** The score stage loads
   only publishable claims (`list_publishable_for_entity`: supported,
   non-modelled, live), so index-level exclusion counts alone read `{}`
   and hid verifier rejections from run summaries. Exclusion counting is
   restored SQL-side: `list_excluded_for_entity` returns reason-coded
   summaries in `publishable_exclusion_reason` priority order; the stage
   counts them into `outcome.claims_excluded` (`claim_excluded.*` bumps)
   and carries them into `result.excluded_claims` via
   `repo_excluded_claims`, so the persisted audit trail matches the raw
   path. The API/CLI still load via `list_for_entity` (Wave 2) and rely
   on the ClaimIndex boundary meanwhile.
## 42. Blank pages and image-only pages are conflated; page-number-only pages slip the per-page probe (2026-12-31)

Recorded during the W1-D fix-back review, deliberately not fixed this round
(no per-page raster evidence is available to the T0 probe).

| ID | Cause | Counterexample | Measurement needed |
|---|---|---|---|
| D51.1 | Per-page image-only detection (`probe()`, `fmd/acquire/tiers.py`) counts a page image-only when its text layer carries zero stripped characters. It cannot distinguish a genuinely blank page (section divider, blank verso, trailing blank) from a scanned content page with no text layer: both are stamped `image_only_pages`, the document routes to T2, and OCR spends a conversion on a blank page (or, when OCR is unavailable, the blank page is reported as lost content) | A born-digital report with a blank page 2 between text pages 1–3: page 2 is stamped producer-side page loss and forces the T2 route for the whole document, although nothing was lost | Over the stored snapshot corpus: for pages the probe calls image-only, measure raster ink coverage (pdfium render, no model) and split blank vs ink-bearing. Only ink-bearing pages are genuine page loss; blank pages should be excluded from `image_only_pages` and from the mixed-route trigger |
| D51.2 | The mirror image: a scanned content page whose T0 text layer carries only page furniture (e.g. `Page 7 of 14` / a running footer) has non-zero stripped characters, so the per-page probe counts it text-bearing. The whole-document chars/page floor can still pass on the other pages, so a mixed document is accepted at T0/T1 with that scanned page silently absent — the page-number-only counterexample the chars/page mean was meant to catch at document level but per-page detection misses | A 10-page mixed PDF: 9 born-digital pages plus one scanned fees page whose only text layer is its page number. `probe()` reports no image-only page (every page has some characters), `plan_tiers` accepts T0, and the fees page never reaches OCR or any stamp | Same corpus measurement with a furniture-aware per-page floor: count stripped characters that are not page numbers/footers (registry furniture labels already exist for Docling) per page, and measure how many corpus pages fall below a content floor while carrying raster ink. A per-page content floor (not just zero chars) is the fix candidate, calibrated on that measurement — never guessed |

Both rows are pipeline-side (the probe's evidence is text-layer characters
only), not source-side. Until measured, `image_only_pages` must be read as
"pages with no usable text layer", which overstates loss on blank pages
(D51.1, wasted OCR / false loss stamp) and understates it on
furniture-only pages (D51.2, silent absence with no stamp). The stamp
itself is now threaded through the dispatcher's return paths — the early
`base.ocr_anomaly` return and the T1 `ocr_anomaly`/`needs_review` return
included, each stamping its own probe's loss (unioned where both apply);
what is missing is blank-vs-ink and furniture-vs-content evidence per page.

## 43. Extract integrity: value-in-span, guard scope, prompt injection, dead adjudication, router honesty, resume, conflicts (2026-12-31, audit-fix W2-B)

Branch `v1/auditfix-w2-b` (from `1d21c2a`), counter-C slice C items.
Root-cause rule applied throughout: a rising rejection count is a question,
never a success — each guard below traces the bad data to its producing
stage (source text vs pipeline derivation).

1. **ARCH-10/CR-09 value-in-span.** A row-scoped numeric claim parses its
   value from the row's value cell, which `_value_cell_for` could pick by
   last-numeric fallback while the published span stayed the model's quote
   — a number absent from its own quote (invariant 3). `_build_claim` now
   rejects coded `value_cell_outside_span` unless the cell occurs inside
   `[char_start,char_end]` (normalised containment), and `value_quote` is
   written only under the same rule. A label-only quote over a row whose
   number sits in the next cell is the fixture shape. **Fuzzy decision:
   RESTORED.** The documented ≥0.95 rung (brief §9, doc 10) is back as a
   deterministic unique-window match that publishes the matched DOCUMENT
   substring (mode `fuzzy`), never the model's near-miss string — so
   published spans still resolve exactly while docs and code agree again.
   Derivation version 17 → 18 (also carries the CR-36 guard-scope change).
2. **CR-36 guard scope.** `quote_requires` (extract) and the verifier
   aggregate guard trusted raw model context. Both now trust only resolved
   text: the resolved quote, resolved row label/header cells, and the
   context anchor only when span-resolved (extract additionally accepts a
   context verbatim beside the span within `CONTEXT_WINDOW_CHARS`, the
   printed-label-next-to-bare-value shape). Fixtures assert
   eligible/total wording carried only by unresolved context rejects coded
   in both guards.
3. **CR-37 prompt injection.** `<<<`/`>>>` in document text are escaped in
   every model-visible envelope (extract `user_message`, verifier
   bundle/repair, gapfill `render_state` slices) and each envelope plus
   system prompt states the hierarchy: delimited text is untrusted data,
   never instructions. Prompt files bumped copy-forward with old versions
   kept (extract families +1, verify/verify_repair v11, gapfill v3, verify
   policy v9); recorded replay fixtures re-keyed 1:1 to the new prompt
   hashes (contents unchanged, old files kept). Red-team tests pin:
   hostile delimiter lines cannot break any envelope, a capturing fake
   planner keeps its decision shape, and injected fake quotes still reject
   unresolved at the span gate.
4. **CR-38 dead T3 adjudication — DELETED, gap deferred.** Removed
   `_apply_adjudications` (predicate-wide apply of an LLM
   `corrected_value` with no span check), `_adjudicate`, the
   `adjudicate`/`adjudicator` pipeline parameters, `VLMAdjudicator`
   (whose default purpose `ocr_vlm` is a retired profile that never
   resolves), `sample_for_adjudication`, the `AdjudicationVerdict` schema
   and the adjudicate prompt. Evidence it was dead: no production caller
   passed `adjudicate=True`; 544/545 stored extractions carried an empty
   adjudications list. **Deferred measurement (not silent):** whether a
   VLM audit pass over sampled extractions would catch errors the current
   gates miss is now unmeasured by construction — reintroducing it
   requires a live profile, per-claim keys (`predicate:char_start:char_end`)
   and any correction re-validated through span resolution; never the
   deleted predicate-wide channel. Residual readerless config:
   `tiers.adjudication_sample_rate` in `config/acquire.yaml` (+ loader
   validation) lost its only reader in `fmd/extract` with this deletion;
   removal belongs to the acquire/config owner.
5. **CR-40 NAAC header scoping.** `derived_accreditation_claims` paired a
   grade with the first Standing Committee header anywhere in the
   document. It now picks the nearest preceding header within
   `NAAC_HEADER_MAX_DISTANCE_CHARS` (4000) of the grade span (following
   header only when none precedes; beyond the bound, no derivation), and
   records the gap on the qualifier.
6. **CR-41 router audit honesty.** Guided-JSON degradation was invisible:
   audits recorded the declared profile. `_guided_profile` now returns the
   degraded reason; audit rows record the EFFECTIVE `guided_json` plus
   `guided_json_declared`/`guided_json_degraded`/`_reason` (cache hits
   replay the stored effective state). `GeminiProvider.probe` no longer
   passes a `timeout` kwarg `_probe_get` never accepted (TypeError on any
   live Gemini probe).
7. **Item 10 fallback machinery deleted; CR-43 paid pricing fail-closed.**
   The router's fallback loop, `_fallback_for` and the `allow_fallback`
   read are gone: one provider, one attempt, primary failures surface
   their coded reason (invariant 11). A models config declaring any
   `fallbacks` entries is refused at router construction rather than
   honoured or silently ignored (`config/models.yaml:fallbacks` is already
   `[]`; the `allow_fallback` ProfileConfig field and its two yaml lines
   are now readerless — removing the field belongs to the config owner).
   **Paid-profile choice: fail-closed, profiles kept.** `adjudicate` has a
   production caller (ER adjudication fallback purpose) and `hard_pdf` is
   the T3 tier profile, so deletion was wrong; instead `profile_blockers`
   now blocks any key-requiring (paid) provider whose profile declares no
   `pricing`, so budget accounting can never be inert-zero on a paid call.
   Supersede-by-retirement of stale chunk rows (repositories half of
   ARCH-13) remains W2b.
8. **CR-42 prompt overhead.** `_prompt_overhead_tokens` measured the user
   envelope WITHOUT `document_kind` while both real call sites send it;
   the measured overhead now includes the kind block (identical prompt
   shape), fixing the under-reserved planning headroom.
9. **ARCH-13 (partial) chunk resume.** A window-capped
   (`budget_exhausted`) prior run fails no window, so `has_failures` was
   false and every rerun skipped the snapshot forever with the tail
   unread. `_chunk_resume` now reads `incomplete`/`budget_exhausted`/
   `uncovered_ranges` from the prior summary: `ChunkResume.incomplete` +
   `resumable` (with `has_failures` covering an unfinished prior for the
   orchestrate retry-budget check). Test: cap-2-of-N, then resume at a
   raised cap calls only the missing tail and completes coverage.
10. **ARCH-16/CR-45 materialisation conflicts.** `_draft_for_name`
    resolved differing supported seats/duration/internship/recognition
    values silently by `(confidence, id)`. The chosen pool per attribute
    is now compared: ≥2 distinct usable values appends
    `conflicting_claims:<predicate>:<winner id>:<rival id>` and
    `needs_review`. The deterministic pick still decides the displayed
    value and `field_sources` — flagged, never silent. Agreeing duplicates
    stay clean.

---

## W2b-2 reconciliation and owner-decision deferrals (2026-12-31)

### Config strictness, ER invariants, migrations (CR-57/58, ARCH-20/26)

- **CR-57:** `fmd/config/models.py:ConfigModel` is now `extra="forbid"` with
  every honoured registry key declared (including nested `DiscoveryParams`,
  `AcquireBackend`, `OutlineConfig`, `WebPolitenessConfig`, `ChunkingConfig`,
  `PlanPhaseBConfig`, `ProfileConfig`). Nested models implement `Mapping` so
  existing `.get()`/`isinstance(..., Mapping)` readers keep working without
  silent config loss. `ScoringConfig.from_config` now accepts only a typed
  `WeightsConfig` (one raw loader: `load_registry`); `confidence_penalties`,
  salary priors/widening and verify-policy knobs are typed fields with
  behaviour tests. Dead keys removed: `salary.preferred_statistic`,
  `target_quantile`, `assume_lognormal_when`, `weights.col.*`,
  `weights.peer_groups`, `filter_policy.budget_uses`, `exams.yaml
  window_semantics`, `sources.yaml expect_blocked`, `models.yaml
  thinking/quantization/require_quoted_evidence/allow_fallback`, and the
  `adjudicate` fallback profile. `tiers.adjudication_sample_rate` is a W2-B
  residual that still requires editing forbidden `fmd/acquire/tiers.py:292,313`
  to delete; it remains declared and typed pending that owner.
- **ARCH-20 (ER):** `config/er.yaml:blocking.backend` is pinned to
  `deterministic`; `auto`, `AUTO_BACKEND_PRIORITY` and the dishonest
  `block_splink` (DuckDB pairs relabelled `splink`) are deleted.
  `AdjudicationConfig.fallback_purposes` and the ER fallback-purpose loop are
  deleted: a forced primary failure fails the run with a reason (invariant
  11/12). Embeddings remain CUDA-only (`SentenceTransformersEmbeddings`
  refuses non-CUDA devices).
- **CR-58 (migration collision reconciliation):** Both `0017_aishe_join_index`
  and `0017_frontier_document_role` were applied to live databases under their
  full stems and recorded in `schema_migrations` by stem. Renaming either would
  make preflight report a modified/unknown migration on those databases, which
  is forbidden (forward-only). Therefore discovery/preflight
  (`fmd/db/migrations.py`) now rejects any *new* duplicate numeric prefix
  (keyed on the number, not full stem) and grandfathered exactly that
  historical pair via `LEGACY_NUMERIC_COLLISIONS`. `0019_snapshot_sha_index.sql`
  re-declares `snapshots_sha256_idx` from `0001_init.sql` with
  `IF NOT EXISTS`, so no second index is created and no forward migration is
  needed (dropping the index would break exact-bytes dedupe); applied
  migrations were not edited. A future cleanup must coordinate a DB-side stem
  reconciliation, not rename an applied file.

### Decision required from product owner (do NOT invert silently)

1. **`filter_policy.unknown_blocks_ranking` (`config/weights.yaml`)**: loaded
   into `WeightsConfig`/`FilterContext` but not enforced by any filter;
   exclusion is fail-only. Whether UNKNOWN recognition (and other UNKNOWN
   hard-filter outcomes) should block ranking or render as a "verify" label is
   a product-owner ruling. Config behaviour is left unchanged pending that
   ruling (ARCH-05 / CR-05).
2. **Income band-vs-point contract (ARCH-07 / CR-07)**: the web collects only
   `financing.family_income_band`, while the API/ranking path requires a point
   `annual_family_income` and refuses band→point with UNKNOWN affordability;
   `scripts/acceptance.sh` posts a point the web cannot produce. The owner
   must choose among accepting an optional point field, modelling the band as
   an interval, or formally accepting UNKNOWN affordability for web users.
   No band→point guess is invented here.

---

## Shared acquire/extract queue family priority (2027-01-01)

- **Root cause (measured):** `e2e-small-fresh/analysis2.md`, DB
  `fmd_e2e_verify2027` (2 cycles x crawl200, `--limit 10` per stage):
  `_queue_order` (`fmd/db/repositories.py`) ordered the single shared
  extractability queue purely `ORDER BY s.id` (with `prefer_unprocessed`
  first). The 27 oldest linked snapshots (21 `exam_notification`, 5
  `accreditation`, 1 `placement_report`) consumed all 20 acquire + 20 extract
  slots; 69 linked `curriculum`, 2 `seat_matrix` and 7 later
  `exam_notification` snapshots (`s.id 176..505`) were never acquired →
  0 `curriculum.programme_name` claims → 1,249 `no_programme_name_claim`
  rejections → `programmes=0` → real_work gate FAILED. Snapshot 186
  (`pravara.com/pdf/dmlt_syllabus2.pdf`) is byte-identical to a
  `curriculum.programme_name` producer in healthy DB `fmd_e2e_drained13`;
  prospectuses 197/202 print MLT programme names.
- **Fix (registry-driven, no SQL constant):** `config/plan.yaml →
  extraction_queue_family_priority` (typed required field on
  `PlanConfig`), read by `_queue_order` and bound as SQL parameters in a
  `CASE` over `COALESCE((SELECT d.extraction_family FROM documents d WHERE
  d.id = s.document_id), '')`: `curriculum, seat_matrix, fee_structure,
  accreditation, placement_report, exam_notification`, all other families
  (incl. NULL) last, `s.id` tiebreak, `prefer_unprocessed` still first.
  `plan.yaml version` stays `"6"`: queue ordering does not change planning
  decisions or settlement fingerprints. Both `list_extractable` and
  `list_without_extraction` share this single order (acquire, batched acquire,
  extract).
- **Residuals (medium-scale, NOT in this patch):**
  `config/sources.yaml` `state_health_universities.document_role.page =
  inventory` marks 104/105 TNMGRMU course/curriculum HTML pages
  `role=inventory` / `plan_state=not_applicable`, keeping them out of
  `list_extractable`; and `config/acquire.yaml admission.bound=1000`
  defers 905–969 institution-site frontier refs per cycle (752 still queued,
  1,206 domains unresolved). Both need separate evidence-backed fixes.

## CR-49 politeness rps: requirement test + shared-store bucket (2027-01-02)

- **Root cause of the audit gap:** `config/acquire.yaml:522`
  `web_politeness.default_rps` → `net/policy.py:677,709-711` →
  `fetch/ladder.py:521` was wired, but no test varied the registry value and
  observed request spacing; a regression to hardcoded 1 rps would be invisible.
- **Test (`packages/pipeline/tests/test_politeness_rps.py`):** loads the real
  registry via `load_registry(env={"FMD_DEFAULT_RPS": ...})`, runs the real
  `FetchLadder` on a fake clock + recording tier, and asserts observed gaps:
  `rps=1` → `[1.0, 1.1]s`, `rps=4` → `[0.25, 0.35]s` for all requests including
  `/robots.txt`, plus a direct rps=1 vs rps=4 A/B and a two-origin robots/page
  budget test. Fail-on-old probes: hardcoding `default_rps=1.0` in
  `fetch/ladder.py:521` → 3 failing tests; ignoring `FMD_DEFAULT_RPS` in
  `net/policy.py:677` → 5 failing tests; reverting `politeness.py` →
  1 failing test (the shared-store test).
- **Shared-store half closed:** `PolitenessManager._bucket` now derives a fresh
  token bucket from `state.last_request_at`, so a second manager over the same
  `DomainStateStore` cannot hand out a free token. Politeness semantics are
  unchanged (`UNKNOWN` is not a rate; `Crawl-delay` and `Retry-After` still win).
- **Documented residual (NOT closed here — needs a DB migration + repository
  change, out of scope of a test/politeness-only fix):** `domain_politeness`
  (`db/migrations/0001_init.sql:261-268`), `DomainPolitenessRecord` and
  `PostgresDomainStateStore` do not persist `last_request_at`, so token buckets
  and `_host_backoff` remain per-process across *separate* OS processes.
  `cli.py:2624` `FetchLadder()` in `fmd eval verdict-live` also uses its own
  in-memory store (standalone evaluation, not the crawl/gapfill paths, which
  already share `PostgresDomainStateStore`). Closing this requires a new
  migration adding `last_request_at timestamptz`, repository/store round-trip,
  and a cross-process DB parity test; no politeness semantics change.

## RATIFIED DECISION — depth-first exhaustive-domain crawl bar replaces URL/s gates (2027-01-02)

**Status: ratified by owner ruling (2027-01-02); no open decision.** The owner
ruling: *"on 1 rps per domain is a stupid bar on its own. we should have caught
this way before. try to set a QA bar that may explore less domains but actually
capture all the info there is to capture on a single college, this way we can
actually test if the later stages in the pipeline are able to extract all
relevant info or not. They can't if we don't give them all relevant info of a
website. try to explore one domain completely and exhaustively before moving on
to the next domain and the bar should have a total number of domains cap on
measuring what a medium scale run means. redefine what scale means in the
phase-improvement skill."* Implemented in
`docs/product-development-cycle/requirements.md` §crawl,
`docs/product-development-cycle/contracts/crawl.md` §§2–3, and
`.opencode/skills/phase-improvement-loop.md` ("Scale ladder (ratified
2027-01-02)"). Instrument fixes from the same audit are recorded separately below.

**Decision (depth-first exhaustive-domain bar):**
- For every admitted domain (up to `web_politeness.crawl.max_domains_per_run`,
  env `FMD_CRAWL_MAX_DOMAINS`), 100% of its due relevant URLs are
  attempted/stored/accounted before moving to the next domain, with explicit
  coded reasons for every failure, robots refusal, or cooldown/deferral
  (`web_politeness.crawl.domain_exhaustion`).
- Scale is measured in **exhausted domains + a total domain cap**:
  **small ≤3, medium ≤10, large ≤30** exhausted domains. Derived from the
  observed corpus (~33 docs/domain mean and 308/543/623-row heavy domains):
  10 domains × ~50–150 relevant URLs ≈ 500–1500 documents, ~10–20× small,
  while keeping the domain set small enough for 100% exhaustive accounting.
- **1 rps/domain is politeness (invariant 9), not a throughput target.**
  robots.txt, `Crawl-delay`, per-registrable-domain rps and truthful UA are
  constraints on exhaustive capture, never a bar to optimise against.
- **URL/s, `E[T]`, fetched MB/s and `max_d ΣT_d` are retired as pass/fail
  gates** and retained as diagnostics. The physical floor under 1 rps/domain
  (2244/1860 s vs bars 751/1280 s) confirms the former `0.8×W/E[T]` /
  `1.2×max(Σdur/W, max_task)` derivation was unachievable on this corpus mix;
  it is retired, not relaxed.
- Exhaustive per-domain capture is the new QA objective: it gives
  extract/verify/score ALL relevant information of a single college, so
  downstream extraction completeness can actually be tested. Two consecutive
  clean medium runs are still required before a phase is done.

**Measured evidence that motivated the ruling** (`~/fmd-runs/medium-crawl/analysis.md`,
`~/fmd-runs/medium-crawl/counter-audit.md`; two 300-attempt standalone
`fmd crawl --limit 300` batches on `3599a5a`, 300/300 exact `(url, bytes)` +
monotone-`ts` matches against `data/scrape-failures/completions-202701.jsonl`):

| Quantity | Batch 1 | Batch 2 |
|---|---|---|
| `E[T]` (mean fetch duration) | **24.3366 s** | **27.3277 s** |
| `Σdur` | 7300.967 s | 8198.311 s |
| Wall / 300-completion span | 6457.585 / 6377.091 s | 7206.692 / 7140.777 s |
| Configured `W` (`max_in_flight`) | 8 | 8 |
| Observed `W_eff` (`peak_running` = distinct due domains; 1 in-flight fetch/domain) | **4** | **3** |
| `www.pravara.com` serialized critical path (`max_d ΣT_d`) | **6246.5 s** (85.6% of task-seconds, 83.6% of bytes) | **7044.8 s** (85.9% of task-seconds, 95.6% of bytes) |
| `W=8` bars: `0.8·W/E[T]`; `1.2·max(Σdur/W, max_task)` | 0.2630 URL/s; 1095.15 s | 0.2342 URL/s; 1229.75 s |
| Actual wall URL/s; wall / makespan bar | 0.04646; **5.90× over bar** | 0.04163; **5.86× over bar** |
| Same bars at observed `W_eff` (`0.1315` / `0.0878` URL/s); wall / makespan bar | 2.95× over bar | 2.20× over bar |

**Why the URL/s and makespan gates were retired** (counter-audit CONFIRMED):
with 1 fetch per registrable domain and only 3–4 due domains, `W=8` is
unreachable by construction (`W_eff = 4/3`). More importantly, `max_task` in
`1.2·max(Σdur/W, max_task)` bounds only a single fetch (~877 s), not a domain's
serialized queue: `www.pravara.com` alone accounts for 97.9% / 98.7% of the
completion span. Its critical path `6246.5 / 7044.8 s` exceeds the makespan bar
by `5.70× / 5.73×`. Even if admission diversity raised `W_eff` to 8 and all
other domains ran at `η → 1`, wall `≥ max_d ΣT_d` gives URL/s
`≤ 0.0480 / 0.0426` (`0.182×` of the efficiency bar) and wall `≥ 5.70× / 5.73×`
the makespan bar. These numbers are the justification for keeping `E[T]`,
`W_eff`, `max_d ΣT_d` (`max_d Σ_{t∈d} T_t`) and fetched MB/s as **diagnostics**:
they expose the critical-path and heavy-tail fetch behaviour that made the
throughput/makespan gates meaningless, without turning politeness or host tails
into a pass/fail target. Depth-first exhaustive domain capture with the
small ≤3 / medium ≤10 / large ≤30 domain cap replaces them.

### Instrument gaps closed in this patch + honest residual

Closed: (1) ISO `ts` on `fetch_completed` lines in `fmd/orchestrate/crawl.py` —
standalone `run.log` now supports exact `E[T]`/`Σdur`/makespan without the
external completions-log join; (2) `rss_mib` on every 30 s HEARTBEAT in
`scripts/run_logged.sh` (from `/proc/<pid>/status VmRSS`, `ps rss` fallback,
`UNKNOWN` never 0); (4) plan-candidate saturation wording and explicit
`metadata.saturation_scope = "plan_candidates"` (no behaviour change);
(5) `quarantined` added to `CRAWL_DEFINED_COUNTERS` so an unexercised quarantine
reads an explicit measured 0 rather than UNKNOWN.

**Residual (NOT closed — no CLI surface invented here):** standalone `fmd crawl`
still writes no `summary.json` / `events.ndjson` / `logs/quality-stats.json` to
its run log dir, so `fmd pipeline insights` is NOT APPLICABLE to standalone crawl
runs. Unlike `fmd acquire`/`fmd extract`/`fmd gapfill`, the `crawl` parser has
no `--run-dir` or `--summary-json` argument, and `scripts/run_logged.sh` passes
only the log path (no run-dir handshake); pipeline-managed crawl stages get
`events.ndjson` from the parent logs manager. Closing this requires an owner
choice of CLI flag or env handshake plus `capture_standalone_run` wiring.
