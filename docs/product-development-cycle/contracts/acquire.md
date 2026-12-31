# Contract — stage 02 `acquire`

**Status:** contract v1 (proposed; `contract_version` not yet in code/config — §4).
**Base:** `6979e821154e77931a0be67919e401e78097ae40`. **Chain position:** `plan → acquire → extract`
(`config/pipeline.yaml:303`); plan is `extract`'s input sub-step (see `extract.md` §1).
**Stage argv:** `fmd acquire --phased --device cuda --limit {limit}`, `count_key: parsed`,
`categories: [gpu, ocr]` (`config/pipeline.yaml:203-215`). **Zero LLM calls** (gate-tested).

Recording surfaces: §3 of `crawl.md` applies (RunSummary counts → `summary.json` +
`pipeline_runs.counts_json`; logs-manager `quality-stats.json` + `pipeline_run_quality`).

## 1. INPUT promise (what crawl+plan guarantee acquire)

| Guarantee | Enforced by |
|---|---|
| `snapshots{id,document_id FK,sha256 ~ ^[0-9a-f]{64}$,bytes_path,fetched_at,fetcher_tier,content_type,headers_json,UNIQUE(document_id,sha256)}`; `documents{url UNIQUE,domain,source_id,extraction_family,entity_id,plan_state,plan_confidence,plan_reason,role}` with `plan_state ∈ planned\|linked\|needs_review\|abstained\|not_applicable` | `0001:93-123`, `0003:27-47`, `0004:28-48` |
| Bytes readable+verifiable by `sha256` from the content-addressed store; missing/corrupt ⇒ outcome `abstained`/`snapshot_bytes_missing`, never a guessed empty doc | `fmd/store/snapshot_store.py:138-148`; `fmd/orchestrate/acquire.py:92,499-520` |
| Selection = extract queue: `role='evidence' ∧ extraction_family/entity_id NOT NULL ∧ plan_state<>'needs_review'` ∧ no `duplicate_of:` alias ∧ not retry-terminal/backing-off (`retry_state` for document/acquire+plan, snapshot/extract) | `fmd/db/repositories.py:3430-3491` (`list_extractable`) |
| Per-doc target built before conversion: refusals `needs_review\|missing_family\|unresolved_entity\|unsupported_family:<name>` are outcomes, not crashes | `fmd/extract/pipeline.py:221-253` |
| `pages` is `None` until cached/converted — never guessed | `fmd/orchestrate/acquire.py:99-123,177-179` |

**Volume profile:** bounded by `--limit` documents per cycle; conversion budget is
wall-clock (`max_seconds: 1800`/document, no page cap), batch `pages: 100` at document
boundaries — never truncate/split a document to fit (`config/acquire.yaml:259-285,444-457`).

## 2. OUTPUT promise (what plan/extract may assume)

- **Parse row + payload.** `document_parses{key_digest PK,snapshot_sha256,tier,policy_digest,schema_version≥1,object_sha256,pages≥0,parser,parser_version,created_at}`
  (`0011:35-49`); payload object in the same store, written **object-first, row-second**,
  complete documents only — a failed conversion writes nothing
  (`fmd/acquire/parse_cache.py:41-53,686-716`). Payload: `{schema_version,tier,tool,tool_version,fallback_from,notes,bbox_granularity,two_column,table_confidence,legacy_font_indic,engine_meta,anomalous_pages,anomaly_reasons,guard_trips,pages[{page_no,width,height,bbox}],blocks,pages/tables}`;
  block `{page_no,text,bbox,granularity,block_id,line,outline_label[,char_boxes,char_indexes]}`
  (`parse_cache.py:288-343`). Canonical text rebuilt deterministically (`build_canonical`,
  per-char anchors — this is what claim spans index into; `fmd/acquire/canonical.py:323-437`).
- **Tiers** `TIER_ORDER=(T0,T1,T2,T3)` (`fmd/acquire/tiers.py:86`; policy `config/acquire.yaml:28-397`):
  T0 `pdftext/glyph` — text ≥200 chars/page, no tables/2-col (sole approved CPU tier);
  T1 `docling/span` — `tables_detected\|two_column\|sparse_text_layer`; T2 OCR
  (`rapidocr` default | `qwen3vl` | `paddleocr` — PaddleOCR-VL-1.8 behind the same
  `/extract` service, selected by `backends.T2.backend`/`FMD_T2_BACKEND=paddleocr`;
  no automatic Indic fallback: a failed self-check parks to T3) —
  `devanagari\|legacy_font_indic\|image_only\|low_table_confidence<0.6`;
  **T3 `human_queue` — never a model, never cached.**
  Table header links are computed, not guessed: numeric-cell→header, `table_confidence=None`
  when no numeric cells (never 1.0) (`fmd/acquire/tables.py:49-217`).
- **Cache contract:** key = `sha256(snapshot_sha256, tier, policy_digest, schema_version[, T2 engine_fingerprint])`;
  **device excluded**; `PARSE_SCHEMA_VERSION=1` mirrors `cache.schema_version`
  (`parse_cache.py:12-39,76-86,259-282`). Store gate: tier ∈ {T0,T1,T2}, `fallback_from=None`,
  not `ocr_anomaly/needs_review/is_empty`, T2 fingerprint pinned. Lookup order T1→T2→T0;
  `allow_convert=False` ⇒ `missing_parse_cache` (extract never silently converts).
- **Truncation quarantine:** `page_truncated` (drop-ratio ≥0.5 with boxes, or tail-run ≥3
  near-empty pages after substantial text; `fmd/acquire/guards.py:370-392,477-552`). If
  **all** trips are `page_truncated`: those pages' blocks are dropped, document kept
  (cacheable, `anomalous_pages/guard_trips` retained) unless surviving text <80 chars ⇒ T3.
  Mixed trips ⇒ whole-doc T3. Other OCR guards (`page_length_cap,block_length_cap,
  repetition_loop,entropy_collapse`) refuse whole doc → T3; T0/T1 never refused (diagnostic only).
- **UNKNOWN/error semantics (invariant 11):** `TierUnavailable` never silent-empty;
  `acquisition_failed:*` = host/device failure with **no cheaper-tier fallback**; sole
  refusal code `acquisition_budget_exceeded` (`fmd/acquire/errors.py:12-65`). Refusal ⇒
  retry-ledger record, stage stays ok; infra ⇒ `needs_review`+`failed`+`summary.fail`;
  other exceptions ⇒ `abstained` (`orchestrate/acquire.py:535-613`). T3/refused ⇒
  `park_document(plan_state=needs_review, plan_reason=t3_needs_review:<primary>)` unless
  human-decided (`orchestrate/acquire.py:663-720`, `orchestrate/retry.py:420-446`).
  GPU: Docling/RapidOCR CUDA-only (`cpu/auto` rejected by name), phased window
  stop→VRAM-verdict→convert→restart (`gpu_phases.py:426-452,1000-1095`); OOM ⇒ page-split
  ≤12 ⇒ `acquisition_failed:docling_cuda_oom` — fail, never degrade.
- **Not acquire's outputs:** `document_sections` is written by **extract**
  (`extract/pipeline.py:1514-1549`, wholesale replace); `document_ingests` by **ingest**
  (`orchestrate/ingest.py:8-14`). Acquire's boundary ends at `document_parses` + payload + outcomes.

## 3. Measurable quality gates (4 signals, acquire-specialised)

| Signal | Check | Exact counters/fields | Recorded in |
|---|---|---|---|
| **Accuracy** | Tier/engine truth per document; no mojibake fed downstream; refusal ≠ refusal-code misuse | outcome rows `{tier,device,pages,stored,not_cached,quarantine,parked,park_reason,review}` (`orchestrate/acquire.py:447-457,701-745`); `not_cached{reason,tier,needs_review,ocr_anomaly,fallback_from,is_empty,tier_uncached,store_refusal,engine_unpinned,review_reason,anomaly_reasons}` precedence `engine_unpinned>store_refusal>needs_review>ocr_anomaly>is_empty>fallback_from>tier_uncached>tier` (`:790-845`) | summary outcomes; quality-stats `not_cached{count,by_reason,by_tier,records}`, `t3{count,by_reason,records}`, `page_quarantine{documents,pages,by_guard,share}` (`logs_manager.py:263-426,667-733`) |
| **Coverage** | Every selected snapshot accounted: `parsed+refused+needs_review+failed = selected` (gate `offered_key: selected`) | counts `selected,exhausted_settled,deferred,pages,parsed,cache_hits,cache_misses,converted,cache_stores,cache_store_skipped,to_convert,abstained,refused{,:<code>},failed,needs_review,needs_review_reason:{reason},legacy_font_probe:{verdict},legacy_font_probe_pages_saved,legacy_font_sample:{verdict},legacy_font_sample_pages{,_saved},documents_with_quarantined_pages,pages_quarantined,quarantined_guard:{guard},not_cached:{reason}` (`orchestrate/acquire.py:283-353,628-690`) | `summary.json`; `pipeline_runs.counts_json`; gate `config/pipeline.yaml:360-372` |
| **Scalability** | pages/s + wall vs conversion time; VRAM peak; batch behaviour | quality-stats `pages{pages,pages_converted,pages_per_s,pages_converted_per_s,acquire_duration_s,conversion_s}` (`pages_per_s=None` if unknown — never 0; `logs_manager.py:254-257,745-784`); `tiers{T0,T1,T2,T2b,T3}` dedup by snapshot (`:645-664`); `vram_peak_mib`, `rss_peak_mib[_by_stage]` from `resource.sample` (`:219-251`); concurrency=1 document-at-a-time; `metadata{device_requested,converter_devices,execution_path,pages_budget,zero_llm_calls}` | quality-stats JSON + `pipeline_run_quality.stats_json`; `events.ndjson` resource samples; `fmd pipeline insights` |
| **Logging** | Per-doc started/converted visible; every negative incident carries an artifact | `[acquire] doc=… status=started` pre-conversion line; outcomes above; incidents for failed/T3/not-cached/UNKNOWN/OOM with snapshot/parse bytes | `raw/` logs, `incidents/<id>.json`, `logs/quality-stats.json` (`logs_manager.py:37-41,1332-1549`) |

## 4. Producer stamp

**Required (proposed v1):** `stage:"acquire"`, `contract_version:1`, `code_sha`,
`produced_at`, `run_id`, `acquire.yaml version` (`"1"`, `config/acquire.yaml:26`) +
`policy_digest` (already the cache key), `cache.schema_version`, per-tier
`tool/tool_version/model`, `engine_fingerprint` (T2), `device` actually used.

**Home:** same `config/pipeline.yaml:contracts.acquire` proposal as `crawl.md` §4;
carrier `RunSummary.metadata["producer_stamp"]` + parse payload field; DB row next migration.

**Present today:** row `parser/parser_version/tier/policy_digest/schema_version/created_at`;
payload `tool/tool_version/fallback_from/engine_meta` (RapidOCR `engine_meta` is rich:
`engine_version,onnxruntime_version,model_ids{det,rec,rec_keys,paths},model_sha256,device,execution,…`,
`rapidocr_backend.py:694-709,1292-1336`).
**Gaps:** no `git_sha`/config version on row/payload (only opaque `policy_digest` of a subset);
device absent on T0/T1 rows (run metadata only); **T1 Docling version recorded but NOT in the
cache key — documented gap** (`0011:31-33`, `parse_cache.py:31-39`) so a Docling upgrade
silently reuses old parses; `legacy_font_probe` is transient (excluded from cached payload);
`needs_review/ocr_anomaly` not serialised (refused docs never cache); no URL/`fetched_at` in
payload (join via `snapshot_sha256 → snapshots`).

## 5. Known deviations

- **T3 parks — mechanism VERIFIED, counts UNVERIFIED.** T3 sites: anomaly
  (`tiers.py:1475-1483`), `artifacts_unavailable_offline`, legacy probe/post-OCR
  (`legacy_font_undecodable`), Indic fallback unavailable, `ocr_unavailable_sparse_scan`
  (`tiers.py:86-96,1620-2013`); parked once with `needs_review_reason:{reason}`, then excluded
  by `list_extractable` (test: 2nd run `selected==0`, `test_acquire_legacy_font_probe.py:566-628`).
  Live T3 count must come from quality-stats `t3.by_reason`, not code.
- ⚠️ **“Legacy-font sample saves ~88 of 1502 pages” — REFUTED as stated, live figure UNVERIFIED.**
  Cohort (9 docs / 1,502 pages, drained13aa) is real (`config/acquire.yaml:72-87`). But the
  sample path spends 3 pages/doc (`tiers.py:1787-1872`): if all 9 parked via sample, spent 27,
  **saved 1,475 — not 88**; no `88` exists in code/config. Counters that prove it per run:
  `legacy_font_probe_pages_saved` (whole-doc probe park) vs
  `legacy_font_sample_pages_saved = max(pages − sample_pages, 0)` (`orchestrate/acquire.py:628-639`).
  The “expected” number in the brief does not survive arithmetic; treat as UNVERIFIED until a
  run summary is quoted.
- **Truncated pages quarantined — VERIFIED with caveats** (§2): all-trips-`page_truncated`
  ⇒ per-page quarantine, document kept; mixed trips ⇒ whole-doc T3; <80 surviving chars ⇒ T3
  (`tiers.py:1470-1559`). Counters: `pages_quarantined`, `documents_with_quarantined_pages`,
  `quarantined_guard:{guard}`; quality-stats `page_quarantine.share{mean,max}`.
- Docling-upgrade cache reuse (§4) is a standing accuracy risk until the key changes.

## 6. Frozen-corpus boundary (acquire shadow harness)

Freeze **inputs**: snapshot bytes (`objects/<aa>/<sha256>`, same store as payloads) +
`snapshots` rows (`bytes_path,sha256,fetched_at,content_type`); `documents` plan columns
(selection predicate); `entities` (target join); `retry_state` (0015+0025) snapshot;
`config/acquire.yaml` whole file + `config/pipeline.yaml` acquire block; external pinned
inputs by hash: RapidOCR models (`${FMD_RAPIDOCR_MODELS:-data/rapidocr-models}`,
`acquire.yaml:316-335`), Docling artifacts (`${FMD_DOCLING_ARTIFACTS:-}`, empty+offline ⇒
`artifacts_unavailable_offline`). Freeze **expected outputs**: `document_parses` rows +
payload objects, outcome rows, `retry_state` deltas, `documents.plan_state` parks,
run artifacts (`summary.json, events.ndjson, raw/, logs/quality-stats.json, incidents/`).
Invalidation boundary to assert: `(snapshot_sha256, tier, policy_digest, schema_version
[, engine_fingerprint])` — device and Docling version excluded (known gap, §4).
Run the stage alone with `--force` on uncached snapshots (a cache-hit run is not a test).
