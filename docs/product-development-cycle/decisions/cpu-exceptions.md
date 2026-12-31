# CPU exceptions census (invariant 11)

Status: living census. Code basis: `2fd2fc9` (origin/main, reconciled in
`v1/auditfix-w2b2`). Every `file:line` anchor below resolves to the named
symbol at this basis. Last reviewed: 2026-12-31.

Invariant 11 forbids automatic CPU fallbacks: a model that silently lands on the
CPU is a defect, and when VRAM is short the answer is a smaller batch or a
failure, never another device. What remains allowed is **pure-CPU utility work
that has no GPU implementation**. This document is the census of those approved
exceptions. A CPU path that is not listed here is not an exception; it is a bug.

## Approved pure-CPU paths

| # | Path | Where (file:line) | Why CPU (no GPU implementation) | Improvement note |
|---|---|---|---|---|
| 1 | T0 PDF text layer (pdftext) | `packages/pipeline/fmd/acquire/tiers.py:595` (`t0_extract`), `packages/pipeline/fmd/orchestrate/acquire.py:73` (`CPU_ONLY_TIERS`), `:76` (`converter_device`) | pdftext drives pdfium's text-layer extraction; there is no GPU text-extraction path in our stack, and T0 is pure text parsing with no model compute. | **APPROVED FOR NOW. ROOM FOR IMPROVEMENT:** revisit if a GPU text-extraction path appears; then T0 leaves `CPU_ONLY_TIERS`. Until then a T0 conversion is honestly reported as `device=cpu`. |
| 2 | HTML / plain-text decoding | `packages/pipeline/fmd/extract/pdf.py:143` (`_text_doc`), `:166` (`_html_doc`) | `html.parser` plus UTF-8 decode are stdlib string processing; there is no model compute to accelerate. | None identified; keep it out of any GPU window. |
| 3 | Tokenizer vocabulary load | `packages/pipeline/fmd/orchestrate/logs_manager.py:1425` (`_served_gguf_token_counter`) | llama.cpp loads the GGUF vocabulary only (`vocab_only=True`, `n_gpu_layers=0`): no weights, no model compute, no VRAM. | **ROOM FOR IMPROVEMENT:** use a standalone tokenizer (or the served model's tokenizer endpoint) so counting does not depend on llama.cpp bindings and local weights; the character-estimate fallback stays explicit (`token_source: estimated`). |
| 4 | Device telemetry: nvidia-smi VRAM + utilisation | `packages/pipeline/fmd/obs/metrics.py:123` (`_NVIDIA_SMI`), `:128` (`nvidia_smi_path`), `:138` (`_smi_query`), `:183` (`query_gpu_telemetry`), `:198` (`query_gpu_memory`); `packages/pipeline/fmd/acquire/rapidocr_backend.py:203` (`vram_free_gib`) | Reading driver counters through `nvidia-smi` is device telemetry, not compute. | **ROOM FOR IMPROVEMENT:** use NVML bindings directly if subprocess overhead ever matters; the probe must stay a probe (absent tool means a null metric), never a compute path. |
| 5 | Process metrics (`ps` cpu% / RSS) | `packages/pipeline/fmd/obs/metrics.py:255` (`query_process_usage`) | Reading OS process counters is host telemetry, not compute. | None identified. |
| 6 | DB / JSON / sha256 / file I/O | `packages/pipeline/fmd/store/snapshot_store.py:97` (sha256), `:114` (`put`), `:145`, `:155` (read+verify); `packages/pipeline/fmd/orchestrate/logs_manager.py:2995` (`_atomic_write_json`), `:3003` (`_atomic_write_text`); `packages/pipeline/fmd/orchestrate/ledger.py:371` (`_atomic_write`); `packages/pipeline/fmd/db/repositories.py` (psycopg DB access) | hashlib, json, pathlib and psycopg are host I/O; there is no GPU implementation to use. | None identified; keep model tensors out of these paths. |
| 7 | PDF rasterisation (pypdfium2) | `packages/pipeline/fmd/acquire/rapidocr_backend.py:1117` (`_render_pdf`), `infra/ocr/server.py:255` (`_render_pdf`); also `packages/pipeline/fmd/fetch/dedupe.py:79`, `packages/pipeline/fmd/eval/pdfpage.py:69` | pdfium renders page bitmaps on the host CPU; our stack has no GPU rasteriser, and rendering is not model compute. | **ROOM FOR IMPROVEMENT:** if a GPU-backed renderer is ever adopted, render there and keep the OCR on CUDA; today the CPU raster feeds the CUDA detector. |
| 8 | ONNX Runtime shape-massaging subgraph | `packages/pipeline/fmd/acquire/rapidocr_backend.py:135` (`SHAPE_METADATA_OPS`), `:827` (`cuda_session_report`) | ONNX Runtime deliberately assigns shape related ops (metadata arithmetic over int64 shape tensors) to the CPU EP to improve performance: measured on the pinned rec model, 2 of 346 nodes (`Slice`, `Concat`), with every `Conv`/`MatMul` on CUDA. There is no GPU implementation that avoids the host round-trip for shape values. | **ROOM FOR IMPROVEMENT:** fold the shape subgraph into initializers (ORT `shape_optimizer`) so the session becomes fully CUDA-assigned; until then the nodes are counted per session in `engine_meta` and any op outside `SHAPE_METADATA_OPS` on CPU is a named `cuda_session_cpu_nodes` failure. |
| 9 | OCR engine *selection* (config-only alternative, not a CPU path) | `config/acquire.yaml:229-241` (`backends.T2.backend`, single-engine matrix), `packages/pipeline/fmd/acquire/tiers.py` (`t2_backend`, Indic self-check → T3) | Deciding which CUDA/OCR engine to configure (`rapidocr`, `qwen3vl`, `paddleocr`) is a config decision, not CPU compute. Exactly ONE engine reads a document; a failed Indic self-check parks to T3 instead of switching engines (invariant 12). | **ROOM FOR IMPROVEMENT:** the deferred `scripts/ocr_validate.py --ground-truth` GPU sweep decides whether the provisional `rapidocr` default should change; until measured, no automatic engine switching is allowed. |

All other pure-Python utility work (parsing, validation, regex, scheduling, CLI)
is CPU by nature and has no GPU implementation; it is covered by the same
principle and needs a row only when it touches a device decision.

## Not exceptions: model compute is CUDA-only

Every model that performs compute runs on CUDA. There is no CPU exception for
any of these, and a CPU request is a named failure, never a fallback:

- **Docling** (T1 layout + TableFormer): `packages/pipeline/fmd/acquire/tiers.py:155`
  (`docling_device`), `:185` (`_preflight_cuda`) refuses `cpu` and `auto`.
- **RapidOCR** (T2, PP-OCR det+rec): `packages/pipeline/fmd/acquire/rapidocr_backend.py`
  (`_DEVICES = {"cuda"}`, `CUDAExecutionProvider` only; sessions are built with
  `enable_fallback=False` and record their EP graph assignment, which is
  verified after construction). ONNX Runtime still registers its CPU EP
  implicitly as the default provider; it may carry only the approved
  shape-metadata nodes (row 8), and any other CPU-assigned node is a named
  `acquisition_failed:cuda_session_cpu_nodes`.
- **Embeddings** (bge-m3): `packages/pipeline/fmd/llm/embeddings.py:300`
  (`SentenceTransformersEmbeddings`, CUDA-only constructor at `:321-327`),
  `:470` (`build_embedding_backend`), `:71` (`FORBIDDEN_CPU_PROVIDER`) refuse
  CPU devices/providers by name.
- **LLM** (chat/extraction): served by llama.cpp/vLLM on the GPU over HTTP
  (`packages/pipeline/fmd/llm/providers.py`); the pipeline does no in-process CPU
  inference. Token counting (row 3) is the only CPU part.
- **PaddleOCR-VL** (T2b): `infra/ocr/server.py:580,598` requires CUDA for the
  Paddle layout pipeline and the vLLM VLM; a non-CUDA device raises
  `cuda_required` / `cuda_unavailable`.

## Device-help truth (CR-24/73)

`fmd acquire --device` and `fmd extract --device` accept `cuda` only;
`config/acquire.yaml:batch.device` is pinned to `cuda`; `scripts/batch_extract.sh`
documents no `--device cpu` path. Help strings never promise `cpu` or `auto` where
the code rejects them.

## Updating this census

Add or delete a row in the same change that adds or removes a CPU path. Each row
needs file:line anchors, why no GPU implementation exists, and an improvement
note. A change that adds a CPU path without a census row violates invariant 11.
