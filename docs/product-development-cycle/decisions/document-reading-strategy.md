# Decision: document reading strategy

**Status:** decided · **Date:** 2026-12-09 · **Owner:** pipeline / inference
**Scope:** how much of a document we read per model call, how we size a call, and what we do with the long tail.
**Evidence:** measured token footprint of every snapshot held in the DB (`assets/token_footprint.csv`, `assets/token-footprint-summary.json`) plus the two graphs in `assets/`.

---

## 1. The question

The served model has a finite context (65,536 tokens on this host, `scripts/serve_local.sh`), while documents in the corpus range from one-page letters to 434-page annual reports. Today the pipeline decides with a character heuristic (`config/models.yaml:chunking`, `chars_per_token: 4.0`): a document that fits goes in one call, anything longer is cut into fixed-size overlapping windows (`extract.window.strategy: fixed`).

Two things were never measured:

1. **How big are the documents we actually hold, in the served model's own tokens?**
2. **Is the fixed-size window the right way to read the ones that do not fit?**

This document answers both and records the decision.

---

## 2. How the footprint was measured

### 2.1 Tokenizer

The exact tokenizer of the served model, not a proxy:

* weights: `~/models/gemma-4-26B-A4B-it-UD-IQ4_XS/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf` (13,597,177,568 B) — the same GGUF `scripts/serve_local.sh` serves as `gemma-4-26b-a4b-gguf`;
* GGUF metadata: `tokenizer.ggml.model = gemma4`, 262,144 tokens, 514,906 merges, BPE, `add_space_prefix = false`, BOS 2, EOS 106;
* loaded **vocab-only** (`llama_model_load_from_file` with `vocab_only = true`) through the installed llama.cpp library, CPU only, with CUDA hidden (`CUDA_VISIBLE_DEVICES=""`). No weights are loaded and no GPU work is done;
* text is tokenized with `add_special = false`, `parse_special = false` (a document body is not a chat turn).

This matches the served model by construction: same file, same library, same tokenizer.

### 2.2 Text source per snapshot

Precedence, so that each document is counted once with the most canonical text available:

| Source | Snapshots | Meaning |
|---|---:|---|
| parse cache (`document_parses` → object store) | 78 | canonical text rebuilt from stored parse blocks (36 docling, 42 rapidocr) |
| `extractions.text` | 48 | text actually sent to extraction for this snapshot (longest extraction per snapshot) |
| PDF text layer (`pypdf`) | 137 | no parse/extraction: the PDF's own text layer (scanned pages contribute ~0) |
| raw snapshot bytes | 8 | HTML/JSON bodies decoded as UTF-8 |
| **measured** | **271** | 65.5 % of the 414 snapshots |
| missing bytes | 143 | snapshot object not readable from any local store (94 PDF, 47 JSON, 2 HTML) |
| no snapshot | 34 | documents in the DB with no snapshot row at all |
| **total documents** | **448** | |

### 2.3 Images

* Embedded images are counted per PDF from the PDF object graph (unique image XObjects, recursing into Form XObjects, no decoding): **12,315 images across 202 measured snapshots**, maximum 3,160 in one PDF.
* No vision projector exists on this host. The main GGUF has no vision keys or tensors, and `mmproj-F16.gguf` (1,193,058,784 B, listed in the upstream repo per runbook §2.7 A) is not under `~/models` or anywhere else locally. Image tokens therefore **cannot be produced** here.
* Estimate instead, from the documented Gemma-family vision budget: 896×896 input, 14×14 patches, 4×4 pooling → **256 tokens/image** (central). Range: **256 (pooled) to 4,096 (unpooled 64×64 patch grid / pan-and-scan crops)**. Gemma 4's exact projector config is unverified without the file.
* This is a proxy: embedded image count is not page count, and the projector would see rendered pages, not embedded logos.

### 2.4 Limits (read the numbers with these)

* 35 % of snapshots are unmeasured because their bytes are no longer reachable (`/data/snapshots/...` container paths, `/tmp/opencode/fmd-snapshots`, and a legacy store owned by another uid). The missing set is 94 PDFs, 47 JSON, 2 HTML, so JSON is under-represented (5 of 52 measured).
* For 137 PDFs the text is the PDF text layer, not the docling canonical text the extractor consumes. Token counts are close for born-digital PDFs, but scanned pages read as ~0 text.
* Image tokens are an estimate range, not a measurement.
* Figures are one point in time (2026-12-09) over the current DB.

---

## 3. The measured distribution

`n = 271` measured documents (text tokens; total = text + central image estimate).

| Percentile | Text tokens | Text + image tokens |
|---|---:|---:|
| p10 | 1 | 523 |
| p25 | 515 | 769 |
| **p50** | **1,101** | **2,833** |
| p75 | 10,657 | 18,514 |
| **p90** | **45,808** | **60,572** |
| p95 | 70,831 | 111,051 |
| **p99** | **211,745** | **452,506** |
| max | 638,200 | 809,591 |
| sum | 4,677,649 | — |

Pages: median 3, p90 85, max 434 (7,120 pages measured). The top 5 % of documents hold 54.7 % of all text tokens.

### 3.1 How many documents fit a context

| Context | Text only | Share | Text + image (central) | Share |
|---:|---:|---:|---:|---:|
| 32k (32,768) | 236 | 87.1 % | 219 | 80.8 % |
| **64k (65,536)** | **254** | **93.7 %** | **246** | **90.8 %** |
| 128k (131,072) | 265 | 97.8 % | 261 | 96.3 % |
| 256k (262,144) | 268 | 98.9 % | 264 | 97.4 % |

The GGUF declares a native `gemma4.context_length` of 262,144, but this host serves 64k (128k fails to allocate its compute buffers; `scripts/serve_local.sh`). Going 64k → 128k buys 11 documents (4 %); 128k → 256k buys 3 more.

### 3.2 Frequency and cumulative graphs

![Documents per token-count bucket](assets/token_frequency.png)

![Documents that fit under a context size](assets/token_cumulative.png)

The mass is at the small end; the tail is a handful of annual reports, rulebooks and government JSON dumps.

---

## 4. What the numbers say

**F1. The corpus is short-document-shaped.** Half the documents are ~1.1k tokens; 94 % fit the served 64k context in a single pass. Chunking is a tail problem, not the normal path.

**F2. The tail is heavy and expensive.** The top 5 % of documents hold 55 % of all text tokens. The largest text document is 638,200 tokens (a 247-page Kannada annual report), ~10× the served context; seven documents exceed the model's native 262k once images are counted (UGC JSON 452k, KVAFSU reports, NC AHP Tripura rules at 809k, LUVAS, Apollon, GSV Hindi).

**F3. `chars_per_token: 4.0` is not conservative.** Measured density is **3.175 chars/token median, 2.0 at p10, 4.399 at p90** (parse cache 3.22, PDF text layer 3.04, extraction text 3.66, raw JSON/HTML 2.74). The comment in `config/models.yaml` says overestimating only moves a document to the chunk path early; in fact 4.0 *under*estimates tokens for ~85 % of documents. A full 237,568-char window is **74,824 tokens at median density** (26 % over the 59,392-token input budget) and 118,784 at p10 density (~2× over). Only documents at ≥4.0 chars/token are safely sized.

**F4. Two documents pass the fit test but cannot fit.** 19 measured documents exceed the 59,392-token input budget; 2 of them are currently sent single-pass because their character count is under the window: 74,105 tokens in 211,408 chars (SVIMS annual report 2009) and 61,264 in 213,138 (TN MGR inspection format). They fail at the provider, not at the sizing gate.

**F5. Fixed windows duplicate little, but they are cut blind.** Under the current rule 17 measured documents are chunked, max 6 windows, none hit the 24-window cap; overlap duplicates 118,784 chars ≈ 37k tokens across the corpus. The cost is not the overlap volume. It is *where* the cuts land: a character budget cut at the nearest page/line boundary still splits multi-page tables and scatters one section across windows.

**F6. Images are not a reading path for this model.** 3.15M central / 50.4M high estimated image tokens across the measured set. One 434-page annual report with 432 images is 110k–1.77M image tokens on its own; the Tripura rules PDF (3,160 images) is 809k at the central estimate. There is no projector on the host, and even if there were, whole-document image reading does not fit any context we can serve.

**F7. Recalibrating is cheap.** Lowering the density constant from 4.0 to the measured p10 (2.0) moves 17 → 29 chunked documents and 300 → 344 windows (+15 %) on the measured corpus. Token-accurate sizing would be even tighter.

---

## 5. Critical evaluation: fixed-size chunking vs. what the pipeline demands

**What fixed windows do well.** They are deterministic, resumable, and every window is a verbatim slice with absolute offsets re-anchored (`fmd/extract/chunking.py`), so provenance and bbox/page projection are unchanged. Overlap guarantees a quote straddling a cut is whole in at least one window, and per-window failure is isolated (`chunk_failed:<n>`), with a per-document cap that reports `chunk_budget_exhausted` rather than silently dropping pages.

**What they get wrong.** The extractor's guardrails are written as if the whole document were in front of the model, and windowing quietly changes their meaning:

1. **Uniqueness becomes window-local.** `validate.py` resolves a quote with a ladder: unique document-wide → table row → nearby context → unique page → unique section. In the chunked path the "document" is the window. A quote that occurs once per window but twice in the document is accepted as `resolution_scope: document` twice; dedupe then decides whether those are one claim or two. Conversely, a quote that is ambiguous in one window but unique in the full document is rejected or abstained. Neither outcome is visible as a chunking artifact.
2. **Cross-window context is severed.** Document-level siblings used by the guards (currency from a table header, period from a document-level field, a table caption on the previous page) can live in the neighbouring window. The claim is then rejected for a missing period/currency, or the row context cannot be matched, and the loss is recorded as an ordinary rejection.
3. **Tables are the worst case.** Fee, seat and placement tables are exactly the multi-page structures the pipeline cares about, and they are exactly what a character budget cuts between header and rows. The existing overlap (1,024 tokens) only covers a straddling quote, not a table whose header is 3 pages before its last row.
4. **The cap hides coverage loss.** 24 windows is a cost guard, but a capped document is partially read while its claims look complete; the run summary says `chunk_budget_exhausted`, the extracted claims do not.
5. **Precision is demanded per window but scored per document.** The model is asked for exact spans, table-cell associations and row context inside a slice, then the verifier and dedupe reason over the merged result. Errors introduced by the cut are attributed to the model, not to the window plan.

This is the "scatter" problem in one sentence: fixed windows optimise for *equal bytes per call*, while extraction optimises for *keeping a fact and its context together*. Those objectives only coincide when documents are homogeneous prose.

---

## 6. Alternatives

| Option | What it buys | What it costs | Verdict |
|---|---|---|---|
| **Structural windows** (`extract.window.strategy: structural`, already implemented) | Whole outline sections and whole table blocks (header + caption) per window; cuts at section starts; overlap only inside an oversized section | Depends on outline quality; a bad outline degrades to fixed; no extra hardware | **Chosen for the tail** |
| Wider context (128k/256k) | 64k → 128k recovers 11 docs (4 %), 128k → 256k 3 more | 128k does not allocate on this host; 256k is out of reach; long-context extraction quality is unproven and every call pays prefill | Rejected now, revisit on a serving change |
| Long-context serving (KV compression/offload, ring attention) | could serve 128k–262k | research/engineering project, and only ~6 % of documents are affected; the binding cost is prefill, not a feature we lack | Not for v1 |
| Retrieval / planning pass to select sections | reads less, keeps context | already the direction of the planning stage; needs its own eval | Complementary, not a substitute |
| Vision projector for images | reads scanned pages directly | no mmproj served; 256–4,096 tokens/image makes a 200-page scan 51k–819k tokens; the text model is not trained for it here | Rejected for extraction; OCR→text stays |
| Map-reduce over sections + document-level verify | keeps section context and document-level checks | more calls, more merge logic | Partly exists (verifier); keep as the safety net for the tail |

The decisive observation: **we do not have a context problem for 94 % of documents, and for the remaining 6 % a wider context is the most expensive and least targeted fix.** The cheap fix is to stop cutting through structure and to size windows with the real tokenizer.

---

## 7. Decision

**DR-1 (2026-12-09): read short documents whole; window the long tail structurally; never size a call by an uncalibrated character heuristic.**

1. **Context stays 64k.** Keep `FMD_MAX_MODEL_LEN=65536`. Do not invest in 128k/256k serving on this host: it recovers 4 % of documents and does not fit.
2. **Single pass is decided in tokens, not characters.** A document is read whole only if the served tokenizer's count of its canonical text plus the output reservation (4,096) and prompt headroom (2,048) fits the served context (≤ 59,392 input tokens). Where the tokenizer is not available at that layer, use the measured conservative constant `chars_per_token: 2.0` (p10), not 4.0.
3. **The tail is windowed structurally.** Set `extract.window.strategy: structural` as the default for chunked documents: pack whole sections and whole table blocks, cut at section starts, overlap only inside a section larger than the budget. Fixed-size stepping is retired as the default.
4. **Window scope is recorded honestly.** When extraction runs on a window, span resolution's "document" scope is a window scope: record it as such (`resolution_scope: window`) and run page/section disambiguation against the full canonical text where the page/section map is available. A window must never make an ambiguous quote look unique without that being visible in the claim.
5. **Images are not a reading path.** Do not serve the vision projector for extraction. Scanned documents go through OCR to text, as today. If a projector is ever served, budget 256–4,096 tokens/image and treat any multi-hundred-image document as unreadable whole.
6. **The cap stays, but coverage is reported per document.** Keep 24 windows as the cost guard and keep `chunk_budget_exhausted`; a capped document must be visibly partial in its extraction record, not only in the run summary.

Why: 94 % of measured documents fit 64k already; the tail is 6 % of documents but 55 % of tokens, and it is exactly the table-heavy annual reports and rulebooks where blind cuts hurt. Structural windows and token-accurate sizing fix the tail at software cost, with no hardware change.

---

## 8. What would change the decision

* **Extraction eval shows structural windows lose supported claims** relative to fixed overlap (or produce more abstentions) on the tail set → revert the default for that family and keep fixed+overlap.
* **A document class arrives where most documents do not fit** (e.g. a source of 300-page reports, making the tail > 50 % of documents) → revisit long-context serving or a retrieval-first strategy; the current decision is calibrated for a short-document corpus.
* **A serving config gives 128k+ with ≥1 GiB headroom** (smaller quant, KV compression, new GPU) → re-run the fit table; at 128k, 11 more documents become single-pass.
* **The served model changes** → re-tokenize (the vocab is model-specific); the fit table is not portable.
* **A projector is served and a document class has no OCR text** (image-only evidence) → the image budget becomes binding; re-run §2.3 with the real mmproj config.

---

## 9. Follow-ups

* `config/models.yaml`: set `chunking.window.strategy: structural` and `chunking.chars_per_token: 2.0` (or wire tokenizer-accurate sizing).
* `fmd/extract/validate.py`: record window scope explicitly in the chunked path.
* Recover or retire the unreachable snapshot stores (143 snapshots) so the next footprint measurement covers 100 %; today's missing set skews JSON.
* When `mmproj-F16.gguf` is next available, replace the image estimate with a measured projector config (CPU inspection only).
