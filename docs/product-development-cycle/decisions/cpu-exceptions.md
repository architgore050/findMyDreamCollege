# CPU exceptions census (invariant 11)

Status: living census. Code basis: `v1/fallback-removal-integration` (94144cb)
plus the census branch that added this file. Last reviewed: 2026-12-10.

Invariant 11 forbids automatic CPU fallbacks: a model that silently lands on the
CPU is a defect, and when VRAM is short the answer is a smaller batch or a
failure, never another device. What remains allowed is **pure-CPU utility work
that has no GPU implementation**. This document is the census of those approved
exceptions. A CPU path that is not listed here is not an exception; it is a bug.

## Approved pure-CPU paths

| # | Path | Where (file:line) | Why CPU (no GPU implementation) | Improvement note |
|---|---|---|---|---|
| 1 | T0 PDF text layer (pdftext) | `packages/pipeline/fmd/acquire/tiers.py:413-426` (`t0_extract`), `packages/pipeline/fmd/orchestrate/acquire.py:52-68` (`CPU_ONLY_TIERS`, `converter_device`) | pdftext drives pdfium's text-layer extraction; there is no GPU text-extraction path in our stack, and T0 is pure text parsing with no model compute. | **APPROVED FOR NOW. ROOM FOR IMPROVEMENT:** revisit if a GPU text-extraction path appears; then T0 leaves `CPU_ONLY_TIERS`. Until then a T0 conversion is honestly reported as `device=cpu`. |
| 2 | HTML / plain-text decoding | `packages/pipeline/fmd/extract/pdf.py:96-111` (dispatch), `:149-151` (`_text_doc`), `:172-176` (`_html_doc`) | `html.parser` plus UTF-8 decode are stdlib string processing; there is no model compute to accelerate. | None identified; keep it out of any GPU window. |
| 3 | Tokenizer vocabulary load | `packages/pipeline/fmd/orchestrate/logs_manager.py:504-532` (`_served_gguf_token_counter`; present on `v1/context-failure-metrics`, not in this branch's tree) | llama.cpp loads the GGUF vocabulary only (`vocab_only=True`, `n_gpu_layers=0`): no weights, no model compute, no VRAM. | **ROOM FOR IMPROVEMENT:** use a standalone tokenizer (or the served model's tokenizer endpoint) so counting does not depend on llama.cpp bindings and local weights; the character-estimate fallback stays explicit (`token_source: estimated`). |
| 4 | Device telemetry: nvidia-smi VRAM + utilisation | `packages/pipeline/fmd/obs/metrics.py:122-231` (`nvidia_smi_path`, `_smi_query`, `query_gpu_telemetry`, `query_gpu_memory`), `packages/pipeline/fmd/acquire/rapidocr_backend.py:105-108` (`_NVIDIA_SMI`), `:143-161` (`vram_free_gib`) | Reading driver counters through `nvidia-smi` is device telemetry, not compute. | **ROOM FOR IMPROVEMENT:** use NVML bindings directly if subprocess overhead ever matters; the probe must stay a probe (absent tool means a null metric), never a compute path. |
| 5 | Process metrics (`ps` cpu% / RSS) | `packages/pipeline/fmd/obs/metrics.py:198-221` (`query_process_usage`) | Reading OS process counters is host telemetry, not compute. | None identified. |
| 6 | DB / JSON / sha256 / file I/O | `packages/pipeline/fmd/store/snapshot_store.py:60-61` (sha256), `:70-79` (object path/write), `:98-118` (read+verify); `packages/pipeline/fmd/orchestrate/logs_manager.py:654-662` and `:798-801` (atomic JSON writes); `packages/pipeline/fmd/db/repositories.py` (psycopg DB access) | hashlib, json, pathlib and psycopg are host I/O; there is no GPU implementation to use. | None identified; keep model tensors out of these paths. |
| 7 | PDF rasterisation (pypdfium2) | `packages/pipeline/fmd/acquire/rapidocr_backend.py` (`_render_pdf`), `infra/ocr/server.py:251-275` (`_render_pdf`); also `packages/pipeline/fmd/fetch/dedupe.py:130`, `packages/pipeline/fmd/eval/pdfpage.py:144` | pdfium renders page bitmaps on the host CPU; our stack has no GPU rasteriser, and rendering is not model compute. | **ROOM FOR IMPROVEMENT:** if a GPU-backed renderer is ever adopted, render there and keep the OCR on CUDA; today the CPU raster feeds the CUDA detector. |
| 8 | ONNX Runtime shape-massaging subgraph | `packages/pipeline/fmd/acquire/rapidocr_backend.py` (`SHAPE_METADATA_OPS`, `cuda_session_report`) | ONNX Runtime deliberately assigns shape related ops (metadata arithmetic over int64 shape tensors) to the CPU EP to improve performance: measured on the pinned rec model, 2 of 346 nodes (`Slice`, `Concat`), with every `Conv`/`MatMul` on CUDA. There is no GPU implementation that avoids the host round-trip for shape values. | **ROOM FOR IMPROVEMENT:** fold the shape subgraph into initializers (ORT `shape_optimizer`) so the session becomes fully CUDA-assigned; until then the nodes are counted per session in `engine_meta` and any op outside `SHAPE_METADATA_OPS` on CPU is a named `cuda_session_cpu_nodes` failure. |

All other pure-Python utility work (parsing, validation, regex, scheduling, CLI)
is CPU by nature and has no GPU implementation; it is covered by the same
principle and needs a row only when it touches a device decision.

## Not exceptions: model compute is CUDA-only

Every model that performs compute runs on CUDA. There is no CPU exception for
any of these, and a CPU request is a named failure, never a fallback:

- **Docling** (T1 layout + TableFormer): `packages/pipeline/fmd/acquire/tiers.py:107-150`
  (`docling_device`, `_preflight_cuda`) refuses `cpu` and `auto`.
- **RapidOCR** (T2, PP-OCR det+rec): `packages/pipeline/fmd/acquire/rapidocr_backend.py`
  (`_DEVICES = {"cuda"}`, `CUDAExecutionProvider` only; sessions are built with
  `enable_fallback=False` and record their EP graph assignment, which is
  verified after construction). ONNX Runtime still registers its CPU EP
  implicitly as the default provider; it may carry only the approved
  shape-metadata nodes (row 8), and any other CPU-assigned node is a named
  `acquisition_failed:cuda_session_cpu_nodes`.
- **Embeddings** (bge-m3): `packages/pipeline/fmd/llm/embeddings.py:497-505`
  refuses the `cpu` provider by name.
- **LLM** (chat/extraction): served by llama.cpp/vLLM on the GPU over HTTP
  (`packages/pipeline/fmd/llm/providers.py`); the pipeline does no in-process CPU
  inference. Token counting (row 3) is the only CPU part.
- **PaddleOCR-VL** (T2b): `infra/ocr/server.py:546-614` requires CUDA for the
  Paddle layout pipeline and the vLLM VLM; a non-CUDA device raises
  `cuda_required` / `cuda_unavailable`.

## Updating this census

Add or delete a row in the same change that adds or removes a CPU path. Each row
needs file:line anchors, why no GPU implementation exists, and an improvement
note. A change that adds a CPU path without a census row violates invariant 11.
