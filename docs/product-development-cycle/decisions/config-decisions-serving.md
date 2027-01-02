# Config decisions — serving, pipeline, acquire, gapfill

Status: decided and applied on `v1/config-decisions-serving` (base `origin/main`
`6d535c4`). Scope: `config/pipeline.yaml`, `config/acquire.yaml`,
`config/gapfill.yaml` and the serving-geometry defaults in
`scripts/serve_local.sh`. Out of scope by instruction: `config/models.yaml`,
`config/predicates.yaml`, `config/sources.yaml`, `config/plan.yaml`,
`config/weights.yaml`.

## Method

Every value was decided, not inherited. For each key:

1. every reader was located in code (`file:line` in the evidence column);
2. the failure modes of too low / too high / absent were written down;
3. the value was derived from the measured facts below, or the current value
   was kept with the measurement that already fixes it;
4. anything that cannot be decided without a GPU measurement this branch may
   not run (no GPU jobs) is recorded as **UNKNOWN** instead of guessed.

Measured facts used (host: one 16 GB GPU, llama.cpp `-c 65536 -np 2`, q8 KV):

| Fact | Number | Source |
|---|---|---|
| 64k q8 KV served | 15,052–15,150 MiB used of 16,303 MiB (`-np 1`) | `scripts/serve_local.sh:14-17`, runbook §2.7 |
| 64k `-np 2` idle, `-ub 2048` | 15,246 MiB used = 1,057 MiB total-used = 595 MiB allocatable | live run 2026-12-13, runbook §2.8.3 |
| 256k q8 KV | does not fit even at `-np 1` | `scripts/serve_local.sh:22-28` |
| `-c` is total, `-np` divides it | 64k / 2 slots = 32k per slot | `packages/pipeline/fmd/extract/chunking.py:319-331` |
| Concurrent generations | 4th crashes (cuBLAS workspace) at only 487 MiB free; 1–3 succeed | `scripts/serve_local.sh:22-25` |
| OCR throughput | 0.62 pages/s on big scans (1.61 s/page) | `config/acquire.yaml:224-227` |
| Server restart | 12–25 s | task brief, `config/acquire.yaml:360-366` |
| Largest parsed document | 434 pages (p99 = 161, median = 8; 189 parses) | `document_parses.pages` in the operator DB, 2026-12-13 |
| Extract throughput | 36 s/document average (50 docs / 1810 s; 50 / 1443 s) | `pipeline_runs` (extract_batched), operator DB |
| Acquire throughput | 0.79–1.69 s/page (1115 pages / 883 s; 398 / 236 s) | `pipeline_runs`, operator DB |
| Gap-fill run | 5 gaps, exactly 40 steps (= 5 × cap 8), 157.7 s, 24 fetches, 9 frontier appends | `pipeline_runs` (gapfill), operator DB |
| Gap supply | every extraction carries ~6 UNKNOWN outcomes (2178 over 361) | `extractions.structure_json`, operator DB |

## 1. Serving geometry (`scripts/serve_local.sh` + `config/pipeline.yaml:env.set`)

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `FMD_MAX_MODEL_LEN` | `scripts/serve_local.sh:103`, `config/pipeline.yaml:117` | 65536 | **KEEP** | The 2026-11-18 sweep at `-np 1` measured 32k = 14,682 MiB, 64k = 15,150 (1,153 MiB free), 96k = 15,684 (619 MiB); 128k failed to allocate. Decode is flat from 32k to 96k and documents are 2k–12k tokens, so a larger context buys nothing and only spends headroom. Larger is a request, not a fit; 256k is measured not to fit. The chunker derives its per-request budget from it, so a larger number would silently over-budget. | `packages/pipeline/fmd/extract/chunking.py:289-331`; `scripts/serve_local.sh:93-104` |
| `FMD_PARALLEL_SLOTS` | `scripts/serve_local.sh:109`, `config/pipeline.yaml:117` | 2 | **KEEP** | `-np` divides the one context: 2 slots = 32k/slot, 3 = 21.8k, 4 = 16k. The 4th concurrent generation OOMs at `-np 4` (487 MiB free). 3 is the measured safe ceiling but halves per-slot context versus 2 and no throughput comparison exists (UNKNOWN); the size-aware scheduler already drops slots per document, so 2 is the safe default, not a cap on concurrency. | `packages/pipeline/fmd/orchestrate/slots.py:52-87`; `scripts/serve_local.sh:87-91` |
| `FMD_KV_TYPE` | `scripts/serve_local.sh:86` | q8_0 | **KEEP** | f16 KV is the diagnostic alternative and does not fit at 64k; q8 is what the measurements were taken with. | `scripts/serve_local.sh:14-17,56` |
| `-b 4096 -ub` | `scripts/serve_local.sh:173` | 4096/2048 → **4096/1024** | The 2026-11-18 sweep chose `-ub 2048` for prefill (4,784 vs 4,508 tok/s, +6%) as the largest ubatch clearing 1 GiB at `-np 1`. At the default `-np 2` the 2026-12-13 live run measured the idle server at 15,246 MiB used: 1,057 MiB by total-used but only 595 MiB allocatable (the driver reserves ~462 MiB), below the ≥1 GiB rule. `-ub 1024` is the measured 2-slot fix: 14,838 MiB used (1,465 MiB total-used, ~1,003 MiB allocatable during generation) and faster aggregate (83.4–83.6 vs 82.2–83.1 tok/s). The prefill cost applies only at `-np 1`, the oversized-document reconfiguration. | `scripts/serve_local.sh:42-48,173-183`; runbook §2.8.3 |
| `-fa on` | `scripts/serve_local.sh:153` | on | **KEEP** | Flash attention is required for the q8 KV cache. | same |
| `-ngl` | `scripts/serve_local.sh:92` | 999 | **KEEP** | Every layer on the GPU (invariant 11); the 26B fits. | same |
| `FMD_SPEC` / drafter | `scripts/serve_local.sh:93-94,171-179` | 0 | **KEEP** | The gemma4 MTP drafter is absent on this host and the only local `mtp-*.gguf` is rejected by llama-server; the parity gate cannot run, so speculative decode stays off (a missing drafter is not a reason to load a wrong one). | same |
| bind / port | `scripts/serve_local.sh:74-75` | 127.0.0.1:8010 | **KEEP** | Must match `models.yaml` `local.base_url`; localhost-only keeps the model off the network. | `models.yaml` local profile |
| stop wait | `scripts/serve_local.sh:230-233` | TERM, 30 s, KILL | **KEEP** | Restart is measured at 12–25 s including start+health, so a stop that takes >30 s is a hung process; KILL then is correct. The pipeline's `server_control.stop_timeout_s: 60` is the outer bound. | `packages/pipeline/fmd/orchestrate/pipeline.py:488` |
| run dir / pid file | `scripts/serve_local.sh:95-98` | `/tmp/opencode/fmd-serve` | **KEEP** | Ephemeral coordination state, outside the repo; `FMD_RUN_DIR` overrides (now forwarded, see §2). | `packages/pipeline/fmd/orchestrate/gpu_phases.py:209` |
| model resolution | `scripts/serve_local.sh:70-71,105-116` | `$FMD_MODEL_DIR`, else `$MODEL_DIR`, else `~/models` | **KEEP** | Host weights are data. The largest non-`mmproj`/non-`mtp` GGUF in the directory is the text model; the vision projector and MTP heads are ballast for this profile. | same |
| probe limits | `scripts/serve_local.sh:255,323` | 64 / 256 tokens, 300 s | **KEEP** | Probe is a smoke test, not a benchmark; 300 s covers a cold model load. | same |

One value in `scripts/serve_local.sh` changed: `-ub` 2048 → 1024, on the
measured 2-slot headroom (see the row above). Slots stay 2: `-np` divides the
context rather than shrinking the KV allocation, so `-np 1` frees only ~96 MiB
and gives up the measured +25% aggregate throughput; 4 slots is the measured
crash point. Slots 2 vs 3 remains UNKNOWN (no throughput comparison).

## 2. Pipeline orchestration (`config/pipeline.yaml`)

### 2.1 Changed

| Value | Current → Decision | Rationale | Code evidence |
|---|---|---|---|
| acquire stage `--device` (argv) | `auto` → **`cuda`** | `auto` resolves by probing *free* VRAM **before** the server is stopped (`gpu_phases.py:771` resolves, `:785` stops). With the 26B resident the card always looks starved, so `auto` can hard-fail exactly the phased run it is meant to enable. `cuda` defers the verdict until after the stop, which is the documented contract ("the stop is exactly what frees it"). `acquire.yaml:batch.device` already says `cuda` for the same reason. | `packages/pipeline/fmd/orchestrate/gpu_phases.py:682-728,770-797`; `config/acquire.yaml:400` |
| extract stage `--batch-pages` (argv) | `"100"` → **removed** | It duplicated `acquire.yaml:batch.pages: 100` in a second file. `fmd extract --batched` already reads `batch.pages` when the flag is absent (`cli.py:1240-1241`), so removing the token makes the registry the single source (invariant 7/12) with identical behaviour today and no drift tomorrow. | `packages/pipeline/fmd/cli.py:122-124,1240-1241`; `config/acquire.yaml:395` |
| acquire `timeout_per_item_s` | 300 → **1800** | The per-document conversion budget (`backends.T2.max_seconds`) is now 1800 s (see §4); a per-item wall budget below the per-document ceiling would let a legitimate large scan be killed by the stage timeout. The base 3600 s still covers startup and the first restart. | `packages/pipeline/fmd/orchestrate/pipeline_config.py:56-68`; `config/acquire.yaml:223` |
| gapfill `timeout_per_item_s` | 120 → **360** | The new per-gap wall budget is 300 s (§5); 360 leaves 60 s for stage startup, DB collection, artifact writes and side effects. | `packages/pipeline/fmd/orchestrate/pipeline_config.py:56-68` |
| extract stage `keep_server` | `false` → **`true`** | The chain continues with two LLM stages (gapfill, verify) that call the local server. With `false`, `fmd extract --batched` stops the server on exit (`batched.py:921-931`), so gapfill fails on its first planner call (`on_unavailable: fail`) and verify silently degrades. Keeping the server lets both run; the chain teardown still stops it once at the end. | `packages/pipeline/fmd/orchestrate/batched.py:921-931`; `packages/pipeline/fmd/orchestrate/pipeline.py:258-263` |
| `server_control.keep_after_chain` | (absent) → **`false`** | The chain-end teardown switch, now separate from the stage flag: `false` always stops the server after the chain (clean machine), `true` is the operator debugging opt-out. | `packages/pipeline/fmd/orchestrate/pipeline.py:459-499`; `pipeline_config.py:372-390` |

### 2.2 Env allowlist

The child environment is an allowlist (`pipeline_config.py:453-508`). A name that is
not on it is silently absent in every stage, even when the code reads it. The
following operator settings are read by stage code or by the server a stage
starts, and were missing:

| Name | Why it must reach the child | Reader |
|---|---|---|
| `FMD_MODEL_DIR` | weights root when not under `$HOME/models` | `scripts/serve_local.sh:78` |
| `FMD_VLLM_MODEL` | explicit GGUF path | `scripts/serve_local.sh:71` |
| `FMD_LLAMA_SERVER` | llama-server binary not on PATH | `scripts/serve_local.sh:121` |
| `FMD_VLLM_PORT` | must match the router's local `base_url` | `scripts/serve_local.sh:81` |
| `FMD_RUN_DIR` | pid/log dir shared with a manually started server | `scripts/serve_local.sh:103`; `gpu_phases.py:209` |
| `FMD_SERVER_MIN_FREE_VRAM_GIB` | `acquire.yaml` interpolates it; without forwarding the default always wins | `config/acquire.yaml:426` |
| `FMD_DOCLING_ARTIFACTS` | offline Docling model cache | `config/acquire.yaml:183` |
| `FMD_T2_BACKEND` | OCR engine selection | `config/acquire.yaml:193` |
| `FMD_T2_URL` | OCR service endpoint (qwen3vl fallback) | `config/acquire.yaml:200` |
| `FMD_OFFLINE` | forbids artifact downloads; stages must agree with the operator | `packages/pipeline/fmd/acquire/tiers.py:115-129` |
| `HF_HUB_OFFLINE` | same switch, honoured as well | `tiers.py:115-129`; `fmd/llm/embeddings.py:341` |
| `FMD_CA_BUNDLE` | additive CA bundle for TLS-verifying fetches (verification stays on) | `config/acquire.yaml:492` |
| `FMD_BROWSER_MCP_ENABLED` | browser tier on/off | `packages/pipeline/fmd/fetch/mcp_browser.py` |
| `FMD_USER_AGENT` | explicit truthful UA override | `packages/pipeline/fmd/settings.py:32`; `crawl.py:269` |

`FMD_BROWSER_MCP_COMMAND`, `FMD_BROWSER_MCP_ARGS`, `PLAYWRIGHT_MCP_HEADLESS`,
`PLAYWRIGHT_MCP_CDP_ENDPOINT`, `PLAYWRIGHT_MCP_EXTENSION` and
`PLAYWRIGHT_MCP_CONFIG` are deliberately **not** forwarded: the hardcoded `npx`
command and pinned, always-headless args (`-y @playwright/mcp@0.0.86 --headless
--isolated`) are fixed in `mcp_browser.py` (`_COMMAND`, `_DEFAULT_ARGS`), so
no executable or env escape can re-enable a headed browser.

Deliberately **not** forwarded (documented, not forgotten): `FMD_DOCLING_DEVICE` /
`FMD_OCR_DEVICE` (the phase window pins the device it resolved; an operator value
must not fight the window), `FMD_KV_TYPE` / `FMD_SPEC` / `FMD_DRAFT` / `FMD_NGL`
(diagnostic/parity-only; a production stage must use the measured serving geometry),
`FMD_ADMIN_TOKEN`, `FMD_CORS_ORIGINS` and API-only settings, and everything matched
by `sanitize_names`/`sanitize_patterns`.

### 2.3 Kept, with the measurement that fixes them

| Value | Current | Why it is already right | Code evidence |
|---|---|---|---|
| `retry.max_attempts` / `backoff_s` / `max_backoff_s` | 5 / 6 h / 7 d | Host-condition failures (OOM, budget abort) clear on their own; 5 attempts with doubling backoff span ~3.75 days, then the document is parked for a human. Lower loses recoverable work; higher keeps a permanently broken document looping. | `packages/pipeline/fmd/orchestrate/retry.py:45-84` |
| `defaults.timeout_s` | 2400 | Every stage overrides it; it only applies to a future stage. | `pipeline_config.py:212` |
| `defaults.timeout_per_item_s` | 0 | No scaling unless a stage declares it; a stage with no per-item number keeps its flat timeout. | `pipeline_config.py:56-68,213-215` |
| `defaults.timeout_max_s` | 86400 | A 24 h watchdog still kills a true hang; a full-corpus acquire at the measured 0.79–1.69 s/page is hours, not days. | `pipeline_config.py:66-68,216-218` |
| `defaults.kill_grace_s` | 10 | TERM then KILL; a stage gets 10 s to flush its ledger/artifacts. The alternative (long grace) only delays a already-timed-out stage. | `packages/pipeline/fmd/orchestrate/pipeline_runner.py:100-115` |
| `defaults.progress_throttle_s` | 0 | Progress lines are per document/ref, not per token; throttling would hide short stages entirely. Volume is bounded by the stage itself. | `pipeline_config.py:222-224` |
| `defaults.resource_interval_s` | 15 | `nvidia-smi` is cheap but 15 s already gives ≥20 samples on a 5-min GPU window; a shorter interval adds noise, a longer one misses short windows (the sampler always takes a final sample). | `packages/pipeline/fmd/obs/metrics.py:237-291` |
| `defaults.idle_threshold_s` | 60 | Analysis-only flag for suspicious silence. Legitimate silences are a server restart (≤25 s) and one long page conversion; 60 s is above both. | `packages/pipeline/fmd/orchestrate/pipeline_insights.py:378-403` |
| `defaults.log_root`, `live`, `work_dir` | `reports/pipeline-runs`, true, `packages/pipeline` | Path/behaviour plumbing, not policy; `work_dir` must contain `pyproject.toml` for `uv run`. | `pipeline_config.py:231-236` |
| `server_control.stop_timeout_s` | 60 | The stop script itself waits 30 s then KILLs; 60 s is the outer bound. | `pipeline.py:488`; `scripts/serve_local.sh:230-233` |
| `env.policy` | allowlist | The only supported policy; anything else is rejected. | `pipeline_config.py:238-241` |
| `env.inherit` | PATH, HOME, LANG, LC_ALL, TMPDIR, PYTHONPATH, UV_PROJECT_ENVIRONMENT | Process basics plus the uv environment; no secret is here. | `pipeline_config.py:468-469` |
| `env.set` FMD_MAX_MODEL_LEN / FMD_PARALLEL_SLOTS | 65536 / 2 | Guaranteed present in every stage so the chunker and the server agree; a drift test keeps them equal to `serve_local.sh`. | `pipeline_config.py:462-484`; `tests/test_pipeline_config.py:265-290` |
| `sanitize_names` / `sanitize_patterns` | provider keys, `*_KEY`, `*TOKEN`, `AWS_*`, `*_PROXY` | Every secret-looking name is removed even if it was never allowlisted; the summary reports names, never values. | `pipeline_config.py:486-508` |
| `crawl.timeout_per_item_s` | 60 | Measured crawl runs: 3.6–97 s/ref, the high end dominated by startup and politeness waits; the 2400 s base covers startup, so 60 s/item only scales the long-tail queue. | `pipeline_runs`, operator DB |
| `plan.timeout_per_item_s` | 10 | Plan is T0 text + DB, no model. | `config/pipeline.yaml:171-179` |
| `extract.timeout_per_item_s` | 180 | Measured 36 s/document average (max observed ~67 s); 180 is ~3–5× the worst observed document. | `pipeline_runs`, operator DB |
| `verify.timeout_per_item_s` | 2 | The verifier bundles several claims per LLM call; the 1800 s base dominates at normal limits. | `packages/pipeline/fmd/verify/runner.py:20-70` |
| `score.timeout_per_item_s` | 1 | Measured 0.5 s/item (4 written in 2 s); no LLM. | `pipeline_runs`, operator DB |
| `coverage.timeout_per_item_s` | 1 | Report-only DB aggregation. | `config/pipeline.yaml:240-246` |
| stage `timeout_s` values | 2400–3600 (GPU), 600–1800 (rest) | 3600 s for acquire/extract covers a full GPU cycle including restarts; gapfill's 1800 s base plus 360 s/gap scales to the 25-gap cap at the new 300 s/gap budget; report stages are minutes. | `pipeline_config.py:292-307` |
| `plan` argv `--retry-abstained 200` | 200 | A per-run retry bound for planner-shaped abstentions; plan is cheap (no model), and the bound keeps one run from replaying the whole abstain backlog. | `config/pipeline.yaml:171-179` |
| `gates.*` | see file | Gate bounds (dry-run limit, pytest ids, real-work min/max) are test harness data, not runtime policy; they bound a real run instead of demanding work the data may not have. | `pipeline_config.py:330-370` |

## 3. Acquisition GPU phases (`config/acquire.yaml: batch`)

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `batch.pages` | 100 | **KEEP** | Break-even for a server restart is ~20–25 pages/cycle (25 s restart vs CUDA 0.166–0.9 s/page); 100 is 4–5× that. A larger batch amortizes the restart further, but the marginal gain is unmeasured while the memory held per cycle and the failure blast radius grow linearly (UNKNOWN, no GPU job here). | `packages/pipeline/fmd/orchestrate/batched.py:126-150`; `config/acquire.yaml:382-395` |
| `batch.device` | cuda | **KEEP** | The runner stops the server first, so CUDA is the measured default; `auto` can refuse before the stop (the same defect fixed in §2.1). | `config/acquire.yaml:400`; `gpu_phases.py:682-728` |
| `batch.poll_timeout_s` | 600 | **CHANGE → 180** | Measured start is 20–25 s. 180 s is ~7× and still covers a cold disk load of the 12.66 GiB GGUF; 600 s only delays the honest failure by 10 minutes per attempt (×3 attempts). The `gpu_phases` constructor default is already 180, which is evidence 600 was never decided. | `packages/pipeline/fmd/orchestrate/gpu_phases.py:457`; `config/acquire.yaml:409` |
| `batch.server_min_free_vram_gib` | 15.0 | **KEEP** | Measured: the 26B at 64k allocates ~12.95 GiB for its CUDA buffer and the served total is 15,052–15,150 MiB. 13.0 loaded weights but OOMed on KV; 15.5 blocked at a real 15.26 GiB free. 15.0 is the measured working floor. | `gpu_phases.py:72-78,655-675,867-877`; `config/acquire.yaml:426` |
| `batch.restart_attempts` | 3 | **KEEP** | Transient VRAM release failures clear within one or two retries; 3 bounds the worst case (3 × (grace + readiness)) and still fails honestly. | `gpu_phases.py:839-909` |
| `batch.restart_grace_s` | 60 | **KEEP** | Docling's CUDA context releases "a few seconds" after the window; 60 s is 10–20× that and is the bound on a card that never frees. | `gpu_phases.py:629-653` |
| `batch.restart_probe_interval_s` | 5 | **KEEP** | 12 probes in the grace; `nvidia-smi` is cheap and 5 s is below the release time scale. | `gpu_phases.py:641-652` |
| `batch.restart_retry_delay_s` | 5 | **KEEP** | One short pause between attempts; no evidence a longer pause helps. | `gpu_phases.py:900-902` |
| `batch.prefetch_documents` | 4 | **KEEP** | Off-thread reads of the next batch's bytes overlap the extraction phase. 4 documents of bytes is modest (tens of MB), more only grows the queue; 0 would serialize disk I/O with the conversion window. | `packages/pipeline/fmd/orchestrate/orchestrator.py:1141` |
| `batch.prefetch_max_mib` | 512 | **NEW** | The document count alone does not bound memory (4 large PDFs can be GiBs, and unconsumed bytes used to stay for the whole run). A byte ceiling keeps the double buffer an optimisation: a document over it is read live instead (counted as an eviction), never buffered. 512 MiB comfortably covers 4 ordinary PDFs while staying far below the host budget shared with conversion and the text model. | `packages/pipeline/fmd/orchestrate/batched.py:PrefetchBuffer`; `config/acquire.yaml` (`batch.prefetch_max_mib`) |
| `batch.phased_acquire` / `phased_extract` / `residency` | true / true / phased | **KEEP** | These select the measured stop→convert→restart schedule (CUDA 2–6× faster than the fused CPU loop); `co_resident` is explicitly not enabled until measured (1.1–1.25 GiB free vs Docling 1.0–1.3 GiB). | `config/acquire.yaml:437-454` |

## 4. OCR budgets and render hygiene (`config/acquire.yaml: backends`)

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `T1.min_free_vram_gib` | 1.0 | **CHANGE → 1.5** | Docling needs ~1.0–1.3 GiB (measured). A 1.0 floor admits a conversion at the bottom of the range and lets it OOM; `gpu_phases.DEFAULT_MIN_FREE_VRAM_GIB` is 1.5 for exactly this reason. 1.5 still sits below the T2 floor (2.0) that governs the shared window. | `packages/pipeline/fmd/orchestrate/gpu_phases.py:67-70`; `config/acquire.yaml:168-170` |
| `T2.min_free_vram_gib` | 2.0 | **KEEP** | onnxruntime CUDA EP needs ~1.5–2 GiB for these graphs; 2.0 is the measured upper bound and invariant 11 prefers a named refusal over an OOM. | `config/acquire.yaml:210` |
| `T2.max_seconds` | 900 | **CHANGE → 1800** | The largest document actually parsed is 434 pages ≈ 700 s at the measured 0.62 pages/s, and the pre-conversion check at 2.0 s/page refuses anything above 450 pages: only 16 pages of margin over an existing document. 1800 s covers up to 900 pages at the estimate (≈1450 s at the measured rate) and is still a hard per-document bound. The stage timeout scales with it (§2.1). | `packages/pipeline/fmd/acquire/rapidocr_backend.py:450-491`; `config/acquire.yaml:223` |
| `T2.seconds_per_page` | 2.0 | **CHANGE → 1.0** (no-history fallback; the estimate is now measured) | The 2.0 was a guess ~8× the observed cost: drained8c converted 662 pages in 172 s and 470 in 97.5 s (0.21–0.26 s/page) while refusing a 1052- and a 1136-page document at 2 s/page (2104/2272 s > 1800). The pre-check now measures p90 seconds/page from recorded acquire conversions per engine/device (`fmd.acquire.page_rate`; 60 rapidocr/cuda conversions of ≥20 pages: p90 0.74, median 0.42, pages-weighted 0.60), and 1.0 is only the fallback when the host has no history (~35% margin over that p90). A refusal is also no longer a stage failure. | `packages/pipeline/fmd/acquire/page_rate.py`; `rapidocr_backend.py` (`extract` pre-check); `config/acquire.yaml:224-241` |
| `T2.dpi` / `T2.max_side_px` | 200 / 2400 | **KEEP** | A4 at 200 dpi is 1654×2339, inside the cap; 200 dpi is the geometry the 0.62 pages/s was measured at. Changing render geometry without an `ocr_validate` accuracy/latency measurement would be a guess (UNKNOWN). | `rapidocr_backend.py:240-241,801-825`; `config/acquire.yaml:230-231` |
| `T2.min_box_confidence` | 0.7 | **KEEP** | 0.7 is the standard floor and every dropped box is counted (`dropped_low_confidence`), never hidden. The trade-off must be decided by `scripts/ocr_validate.py --min-box-confidence` against the real text layer, not by guessing (UNKNOWN). | `rapidocr_backend.py:299-310,600-607`; `config/acquire.yaml:235-241` |
| `T2.min_box_confidence_devanagari` | 0.7 | **KEEP** | Measured 2026-12-13 (runbook §3.8.1 sweep on doc 61's real text layer): Devanagari floors 0.6/0.5/0.4 recovered 6/29/71 boxes but **none** appears verbatim in the reference; CER moved −0.29 points at best and chrF++ never improved, so a lower floor adds garbage without recovering text. The systematic under-confidence of the rec model is handled by `devanagari_fallback`, not a lower bar. | `scripts/ocr_validate.py --min-box-confidence`; `config/acquire.yaml:239-246` |
| `T2.conjunct_risk_score_max` | 0.85 | **KEEP** | A flag threshold, not a filter: a flagged page is recorded, not thrown away. | `rapidocr_backend.py:620-630` |
| `T2.service.dpi` / `max_side_px` / `max_pages` | 200 / 2400 / 0 | **KEEP** | Same render geometry as the in-process path; `max_pages: 0` means every page is processed (compute is for processing), and a positive cap would be visible in the response. | `infra/ocr/server.py:90-140,257-290`; `config/acquire.yaml:300-306` |
| `T2.service.timeout_s` | 120 | **KEEP** | This is the HTTP timeout of one page request to vLLM, not the document budget. One page on an 8B VLM is seconds; 120 s is generous for qwen3vl. (The former paddle-service 300 s row was deleted with the T2b tier; paddleocr is now selectable only as `backends.T2.backend`.) | `infra/ocr/server.py:519`; `config/acquire.yaml:306` |
| `T1.oom_split_max_splits` | 12 | **KEEP** | On OOM the page range halves and retries; 12 splits resolve any range up to 4096 pages to a single page. Too low would fail a large document that a smaller batch could convert; too high only repeats work after 12 honest halvings. | `packages/pipeline/fmd/acquire/tiers.py:99,741-753` |
| `cache.schema_version` | 1 | **KEEP** | Cross-checked against `PARSE_SCHEMA_VERSION`; it is a contract, not a tunable. | `config/acquire.yaml:380`; `packages/pipeline/fmd/config/loader.py:551-560` |

## 5. Gap-fill (`config/gapfill.yaml`)

The measured run used exactly 8 steps on every gap (5 gaps, 40 steps, 157.7 s,
24 fetches, 9 frontier appends): the step cap, not the planner, ended the work.
A productive trajectory needs search → fetch → search → fetch → candidate, and
each refused action still costs a step.

| Value | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|
| `max_steps_per_gap` | 8 | **CHANGE → 40** | One gap's productive actions are bounded by `max_queries_per_gap` (4) + `max_fetches_per_gap` (5) + `max_frontier_appends_per_gap` (3) + one re-extract = 13; 40 leaves ~3× for refused actions, retries and a second search round, while the wall-clock budget (below) is what bounds slow work. | `packages/pipeline/fmd/gapfill/config.py:25-38`; `agent.py:67-134`; `config/gapfill.yaml:13-31` |
| `max_seconds_per_gap` | (absent) | **ADD → 300** | The real cost of a gap is wall time (LLM + search + fetch), not decisions: measured 31.5 s/gap at 8 steps (~4 s/step), so 40 steps ≈ 160 s; 300 s allows slow fetches (a 20 s read timeout, browser tier) without letting one gap hold the stage forever. Enforced before every planner call with an injected clock. | `agent.py:67-134`; `types.py:167-235` |
| `max_gaps_per_run` | 25 | **KEEP** | 25 gaps × 300 s worst case = 7500 s, inside the gapfill stage budget (1800 + 360/item); the DB scan finds far more gaps than 25 (every extraction carries ~6 UNKNOWN outcomes), so the cap bounds the run, not the supply. | `stage.py:128-141`; `config/gapfill.yaml:13-15` |
| `max_queries_per_gap` | 4 | **KEEP** | Each query is a SearXNG round trip returning many URLs; 4 distinct queries is enough to disambiguate one field, and more only repeats near-identical searches. | `agent.py:136-147` |
| `max_fetches_per_gap` | 5 | **KEEP** | The measured run averaged ~5 fetches/gap; fetching is the expensive, politeness-limited action, and a gap that runs out can still append candidates for the crawl stage to pursue. | `agent.py:149-187` |
| `max_text_chars` | 12000 | **KEEP** | ~3.8k tokens at the measured 3.175 chars/token, comfortably inside one 32k slot with output and headroom; it bounds the prompt, not the document (a slice, never the whole page). | `types.py:296-324`; `chunking.py` |
| `max_frontier_appends_per_gap` | 3 | **KEEP** | Measured ~1.8 appends/gap; 3 bounds the frontier growth per gap while allowing several candidates. | `agent.py:189-230` |
| `max_reextract_requests_per_gap` | 1 | **KEEP** | One targeted re-extraction per gap is enough; the `UNIQUE (snapshot_id, field)` queue constraint prevents re-requesting forever anyway. | `stage.py`; migration `0020` |
| `max_extractions_scanned` | 2000 | **KEEP** | Every extraction carries ~6 UNKNOWN outcomes (measured), so 2000 rows yield ~12k candidate outcomes, far more than `max_gaps_per_run`; scanning more would only re-find the same gaps. | `build.py:96-103` |
| `policy.on_unavailable` | fail | **KEEP** | Invariant 11: no silent degradation; `skip` stays available as an explicit opt-out. | `stage.py:150-161` |
| `policy.gap_outcomes` / `skip_reason_codes` / `same_registrable_domain` / `allow_browser_tier` / `search_source_id` / `planner_purpose` / `frontier_priority` | as file | **KEEP** | Behaviour policy, not budgets: `abstained`/`unresolved` are the source-gap outcomes; same-domain is the politeness boundary; the browser tier is recorded policy (the ladder owns order); the source id must name a `sources.yaml` entry; priority 10 is above the default frontier priority. | `build.py:145-192`; `collect.py` |

## 6. Kept heuristic blocks (changed only by measurement)

These are thresholds with a documented derivation and no measured defect on
this branch. Changing them without a corpus measurement would be guessing, so
they are kept and the measurement that would decide them is named.

| Block | Current | Decision / what would decide it |
|---|---|---|
| `tiers` routing (`text_min_chars_per_page` 200, table thresholds, Devanagari floors 5 / 0.01, legacy-font score 6, `t1_table_confidence_min` 0.6, self-check 0.5 / 5 / 2, audit 1%) | as file | **KEEP.** 200 chars/page is page furniture vs real text; the Devanagari floors were set from a 42k-char English report with 39 Devanagari glyphs; the 1% audit is deterministic (sha256-keyed). A routing change needs a labelled document set, not a guess. `config/acquire.yaml:28-71`; `fmd/acquire/tiers.py`. |
| `outline` (heading 120 chars / 14 words, caps ≥2 words, numbered 10 words / 2-sequence, Devanagari 0.5 / 2 words, `max_nodes` 1000) | as file | **KEEP.** Heuristic heading bounds with a safety cap; a wrong heading is a hint, never a claim. `config/acquire.yaml:76-98`. |
| `anomaly` (block 3× median, entropy 0.45, min block 120 chars, page 80 chars, 20 repeats, OCR block/page caps 6000/12000, repeat ratio 0.5, truncation rules) | as file | **KEEP.** These are loop detectors, not filters: a page is quarantined only with the recorded evidence, and the caps are far above a real A4 page (~4k chars). The 25% page-truncation share cap was **REMOVED**: a 134-page document with 38 truncated pages was parked whole, losing 96 readable pages and its OCR cache; the count and share are now recorded in the quality stats instead of cutting the document. `config/acquire.yaml:100-147`. |
| `bbox` (`page_epsilon` 1.0 pt, gate T0/T1 only) | as file | **KEEP.** PDF-point tolerance; OCR block boxes cannot be finer than a block, so gating them would be a false promise. `config/acquire.yaml:337-345`. |
| `web_politeness` (`default_rps` 1, fetch timeouts, retries, recheck windows, outage breaker) | as file | **KEEP.** Politeness beats throughput (invariant 9): 1 rps/domain plus robots `Crawl-delay`/`Retry-After` is the actual pacing mechanism, and the outage breaker spans ≥2 hosts so one slow host cannot abort a run. The per-domain daily page cap (200) was **REMOVED**: a round number inherited from the frontier scaffold, with no documented incident, host complaint, measurement or legal constraint behind it; at 1 rps it is ~3 minutes of pacing, and it blocked 672 queued NABH refs after 200 pages until midnight. | `config/acquire.yaml:512-597`; `fmd/fetch/politeness.py`. |

## UNKNOWNS (recorded, not guessed)

1. **Optimal `batch.pages`.** Break-even is measured (~20–25 pages), the marginal gain above 100 is not. Deciding it needs a GPU run comparing restarts/throughput at 100 vs 200+.
2. **Slots 2 vs 3.** 3 is the measured safe ceiling; the throughput and chunking trade-off at 3 slots is unmeasured.
3. ~~**`-ub 2048` at 2 slots.**~~ **Decided 2026-12-13: `-ub 1024`.** The live idle measurement (595 MiB allocatable) put the old default below the ≥1 GiB rule; the measured `-ub 1024` row restores the margin and is faster at 2 slots.
4. **`min_box_confidence` / Devanagari floor.** Must be swept with `scripts/ocr_validate.py --min-box-confidence` against the real text layer.
5. **`dpi` / `max_side_px`.** No accuracy/latency curve measured; 200 dpi is the throughput measurement geometry.
6. **Per-gap token budget.** The router records exact token usage in the LLM call log and metrics, but does not return it to the caller (`fmd/llm/router.py:156-260`), so a per-gap token budget cannot be enforced exactly without a router API change. The step cap bounds the number of calls and `max_text_chars` bounds each prompt; the wall-clock budget bounds the rest. Deferred rather than faked.

## Changes applied

| File | Value | Old → New |
|---|---|---|
| `config/acquire.yaml` | `backends.T1.min_free_vram_gib` | 1.0 → 1.5 |
| `config/acquire.yaml` | `web_politeness.max_pages_per_domain_per_day` | 200 → removed (no documented problem; robots + 1 rps is the politeness mechanism) |
| `config/acquire.yaml` | `backends.T2.max_seconds` | 900 → 1800 |
| `config/acquire.yaml` | `batch.poll_timeout_s` | 600 → 180 |
| `config/gapfill.yaml` | `budgets.max_steps_per_gap` | 8 → 40 |
| `config/gapfill.yaml` | `budgets.max_seconds_per_gap` | (absent) → 300 |
| `config/pipeline.yaml` | acquire argv `--device` | `auto` → `cuda` |
| `config/pipeline.yaml` | extract argv `--batch-pages` | `"100"` → removed (single source `acquire.yaml`) |
| `config/pipeline.yaml` | `stages.acquire.timeout_per_item_s` | 300 → 1800 |
| `config/pipeline.yaml` | `stages.gapfill.timeout_per_item_s` | 120 → 360 |
| `config/pipeline.yaml` | `stages.extract.keep_server` | false → true |
| `config/pipeline.yaml` | `server_control.keep_after_chain` | (absent) → false |
| `config/pipeline.yaml` | `env.allowlist` | + 17 operator settings (§2.2) |
| `config/gapfill.yaml` + `fmd/gapfill/{config,agent,types}.py` | per-gap wall-clock budget | implemented and enforced before every planner call |

Code defaults aligned with the registry (no behaviour change when the registry is loaded, but no stale second copy either): `fmd/acquire/rapidocr_backend.py` (`max_seconds` 900 → 1800), and the `poll_timeout_s` fallbacks in `fmd/config/models.py`, `fmd/cli.py`, `fmd/orchestrate/{batched,slots,orchestrator}.py` (600 → 180).
