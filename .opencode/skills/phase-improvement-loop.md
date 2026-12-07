# Phase-by-phase iterative improvement loop (exact)

This is not a generic agent loop. It is the exact loop used in this repo to
harden one pipeline phase at a time. Follow it literally.

## Phases (in order)
1. crawl
2. acquire
3. extract
4. verify
5. score

One phase at a time. Never collapse the whole chain into one run while testing a
phase. The pipeline must still run **autonomously within the phase** (one command
drives that phase's internal work + GPU server lifecycle); autonomy is per-phase,
not "hand-sequence the stages".

## The 4 quality signals (check ALL every phase)
1. **Accuracy** — correct values; spans resolve (`claim → extraction → snapshot →
   URL + fetched_at + sha256`); `provenance_coverage == 1.0`; `UNKNOWN` is a value,
   never 0/50; no silent wrong claim.
2. **Coverage** — selection/planned vs done; `selected/parsed/converted/pages`;
   `not_applicable`/`unplanned`/`abstained`/`needs_review`/T3; what is intentionally
   not covered and why.
3. **Scalability** — pages/s; wall vs conversion time; VRAM peak (conversion vs LLM
   phase) + util; concurrency=1; did anything lower work due to VRAM; OOM; behavior
   as batch grows.
4. **Logging quality** — logs/heartbeats are real progress (counts, per-doc
   started/converted, 30 s HEARTBEAT with ps + GPU line, START/END rc); no idle
   gaps; actionable insights extractable (failures, reasons, tiers, VRAM, timing);
   `fmd pipeline insights` works; no noise that hides signal.

## Aggregate stats the logs manager MUST compute + store (every phase)
The logs manager (not the agent) computes and persists these, per run:
- **not-cached count + exact reason** for every `cache_store_skipped` (tier,
  `needs_review`, `ocr_anomaly`, `fallback_from`, `is_empty`, `not_pdf`,
  `store_refusal`, `engine_unpinned`). Not-caching is a QUALITY SIGNAL FAILURE to
  investigate, never a benign skip.
- **T3 count** (human-queue) + anomaly reasons.
- **UNKNOWN count** (value is a first-class stat; never 0/50).
- Per-tier counts (T0/T1/T2/T2b/T3), pages, failures, VRAM peak, pages/s.
- **Actionable insights** for phase 1 (crawl) too — the logs manager must store
  them, not just the agent.
- **Exact artifacts on EVERY negative incident** logged anywhere (failed doc,
  not-cached, T3, UNKNOWN, OOM, adapter failure): store the artifact path/bytes
  (snapshot, parse payload, log slice, summary) so it can be analyzed later.
Persist to a durable store (DB table / JSONL under the run dir), queryable via
`fmd pipeline insights`.

## Loop (repeat per phase)
1. **Pick the phase.** State the phase and the 4 signals.
2. **Preflight (read-only).** `nvidia-smi` free; no llama-server/fmd GPU job;
   `git rev-parse --short HEAD`. Identify the exact single command for that phase
   (e.g. `fmd acquire --phased --device auto --limit N --snapshot-ids ...`).
3. **Run ONE autonomous phase command** in background via
   `scripts/run_logged.sh <log> <cmd>` (START + cmd + PID, 30 s HEARTBEAT, END rc,
   sibling `.status`). Sample `nvidia-smi` ~1 s to a sidecar CSV. Do NOT poll/tail;
   wait for real completion.
4. **Tell the user the exact files to tail** (log, `.status`, `raw/`, summary,
   gpu csv) so they can monitor.
5. **Report against the 4 signals** with numbers, not prose. Include failures
   (invariant-11 hard-fail), tiers, VRAM peak, pages/s, logging quality.
6. **Fix defects in the pipeline** (not by hand-orchestrating). Dispatch a
   subagent with exact scope + gates; verify `ruff` + offline + DB tests; merge to
   `main` only when green. Record deviations in
   `docs/product-development-cycle/05-gaps-and-full-solution-backlog.md`.
7. **Re-run the same single phase command**; confirm the fix; repeat until the 4
   signals are clean.

## The goal and the right question
The goal of every phase is **as much good data as possible, as little bad data as
possible**. Filtering out a bad claim only proves the guard worked. Always ask the
next question: **why was that data bad in the first place?**
- **Source fault** (wrong/stale/ambiguous document, garbage OCR, wrong entity) →
  find better source data.
- **Pipeline fault** (bad parse, wrong page, mis-anchored span, over-strict unit
  parser, loose prompt) → fix the stage that produced it.
Never close a phase on "rejected, so fine". Trace every rejection reason.

## Rules
- Orchestrator by default; subagents do the work; never investigate/code directly
  unless asked.
- Every subagent that FIXES anything must also `git commit` + `git push` its
  branch (the cloud remote is the backup; uncommitted work can be lost).
- Single GPU: never run two GPU phases in parallel.
- Invariant 11: no silent fallback; fail fast; degraded states explicit + halting.
- Config-driven; no user-specific logic.
- Leave the machine clean (server stopped, GPU free) and report free GPU.