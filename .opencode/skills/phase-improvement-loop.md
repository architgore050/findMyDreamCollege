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
  `needs_review`, `ocr_anomaly`, `fallback_from`, `is_empty`, `tier_uncached`,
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
   **A scale run must exercise the CURRENT code.** A run that mostly hits the
   parse cache, a drained queue, or `already_done` frontier rows does not test
   the current code - it replays old outputs. Force fresh work (`--force`,
   uncached snapshots, a refilled queue, or a fresh frontier) and report the
   cache-hit / no-op share. A run with zero effective work is NOT a scale test:
   say so instead of counting it as one.
4. **Tell the user the exact files to tail** (log, `.status`, `raw/`, summary,
   gpu csv) so they can monitor.
5. **Dispatch a DEEP-ANALYSIS subagent** (mandatory, one per iteration) that
   reads every INPUT and OUTPUT artifact in depth and reports the 4 signals with
   numbers. See "Deep analysis per iteration" below. The orchestrator does not
   skim logs itself and does not accept a summary-only report.
6. **Fix defects in the pipeline** (not by hand-orchestrating). Dispatch a
   subagent with exact scope + gates; verify `ruff` + offline + DB tests; merge to
   `main` only when green. Every fixing subagent must commit and push its branch.
   Record deviations in
   `docs/product-development-cycle/05-gaps-and-full-solution-backlog.md`.
7. **Re-run the same single phase command**; confirm the fix; repeat until the 4
   signals are clean.

## Deep analysis per iteration (mandatory, exact)

Every iteration ends with a dedicated deep-analysis subagent. The orchestrator
never skims the logs itself and never accepts a summary-only report.

**Artifacts = the phase's INPUT + the phase's OUTPUT.** Both are in scope:

- **INPUT:** selected snapshot ids with sizes and `bytes_path`, queue state
  before, parse-cache state before, DB rows before (extractions/claims/parses),
  config/policy values used (`acquire.yaml`, `pipeline.yaml`), device/env
  (`FMD_DOCLING_DEVICE`, `FMD_OCR_DEVICE`, server control), model/engine
  versions.
- **OUTPUT:** `summary.json`/emitted summary, `run.log`
  (START/HEARTBEAT/END), `raw/` child stdout+stderr, `incidents/*.json`,
  `logs/quality-stats.json`, `pipeline_run_quality` row, DB deltas
  (extractions, claims, superseded, `document_parses`, `documents.plan_state`),
  scrape-failures, compute-metrics / `nvidia-smi` VRAM samples.

The analysis must:
1. Read **all** of them in depth (not a tail).
2. Compute and cross-check aggregate stats: per-tier counts, pages, pages/s,
   wall vs conversion time, cache hits/stores/skips **by reason**, T3 **by
   anomaly reason**, UNKNOWN, failures **by reason**, rejected claims **by
   reason**, verified/unverified/verification_rejected, VRAM peak per phase,
   util.
3. Report the 4 quality signals (accuracy, coverage, scalability, logging
   quality) with numbers, quoting the artifact each number came from.
4. Trace **every** rejection / filter / not-cached / T3 / UNKNOWN to
   **source-or-pipeline** (the goal question) with evidence.
5. List logic mistakes, gaps and concrete next actions, ranked.

Read-only: the analyst never edits code. A fix goes to a separate fix subagent
that commits and pushes.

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
- **Subagents: foreground only.** A subagent session is NOT resumed by a
  background process. If a subagent starts a long command with `&` / harness
  backgrounding and ends its turn, the process keeps running but the subagent is
  never re-invoked to read the result - the work looks running and is not. Inside
  a subagent, every long command must run in the FOREGROUND with a large
  timeout, or be block-waited (`tail --pid=<pid> -f /dev/null`,
  `job.sh wait <name> <timeout>`). Never end a subagent turn "waiting" for a
  background suite. If a subagent returns early saying its suite is running in
  the background, the orchestrator finds the pytest PID, block-waits on it, and
  resumes the subagent with its sessionID.
- **Detached jobs: query, never assume.** For jobs started via
  `scripts/job.sh`, always check `job.sh status <name>` before claiming anything
  is running; a killed job reports `DONE rc=143` or `LOST`, and a detached job
  does not notify on completion.
- Orchestrator by default; subagents do the work; never investigate/code directly
  unless asked.
- NO fallbacks (invariant 11): never degrade to CPU, a weaker tier/model/engine or
  a degraded mode. Force the GPU; if VRAM is short, batch smaller; if it still
  does not fit, FAIL. Any remaining CPU path must be an approved exception in the
  census, never an automatic degradation.
- One best way, no alternatives (invariant 12): if one option is clearly better
  for all cases, delete the others even if the code is not fallback-shaped.
  Either do it right or stop and report it could not be done right.
- Every subagent that FIXES anything must also `git commit` + `git push` its
  branch (the cloud remote is the backup; uncommitted work can be lost).
- Single GPU: never run two GPU phases in parallel.
- Invariant 11: no silent fallback; fail fast; degraded states explicit + halting.
- Config-driven; no user-specific logic.
- Leave the machine clean (server stopped, GPU free) and report free GPU.
## Every limit must earn itself (no "standard practice" knobs)

A limit, cap, budget, retry bound, backoff, timeout, sample size or threshold
may only exist because it solves a problem we actually ran into. Before adding
or keeping one, answer in writing:

1. **What problem does it solve?** Name the observed failure it prevents (an
   OOM, a hammered host, an unbounded loop, a lost run) - not "good practice".
2. **Why this value?** The number must come from a measurement or a stated
   constraint (card size, politeness rate, timeout of a dependency). "200 because
   200" is not a decision.
3. **What does it cost the goal?** Every cap blocks work; say which work and why
   that loss is acceptable. The goal is more good data, not a tidy number.

If the code came first and the reason came later, the limit probably does not
need to exist: remove it. If a limit is genuinely required (politeness per
invariant 9, VRAM, a dependency timeout), keep it and record the reason in a
decision doc next to the value. The same rule applies to every microdecision
and macrodecision: nothing enters the repo without the problem it solves.
Strip anything that does not solve a problem.

## Waiting for long jobs: foreground block-wait, never a background waiter

Background waiters (a `background: true` shell that sleeps until a unit exits)
have failed us consistently: they are lost across compactions, never resume the
agent, and the job then sits unattended. Do this instead:

- The JOB runs detached and durable (`systemd-run --user --collect`, or
  `scripts/run_logged.sh` under `nohup`) so a harness timeout never kills it.
- The WAIT is one foreground shell command with a timeout sized to the job
  (hours if needed), looping on the job state:
  `while systemctl --user is-active --quiet <unit>; do sleep 60; done; <report>`.
- If the harness interrupts the wait (a user message, a tool timeout), re-check
  the job state and start another foreground wait. Never fall back to a
  background waiter.
- Subagents that run suites must run them in the foreground or be resumed by
  session id after a block-wait (`tail --pid=<pytest> -f /dev/null`); they are
  never resumed by a background process.

## Run ladder: small first, scale only when the small rung is clean

Never spend hours on a scaled run to discover something a small run would have
shown in minutes. Each phase iteration climbs a ladder and steps up only when
the current rung is clean (all 4 signals checked):

1. **Basic** - focused unit/DB tests plus a tiny run (a handful of documents,
   one cycle, fixtures or 1-2 real docs). Minutes. Catches crashes, verdicts,
   wiring, migrations, summary shapes.
2. **Medium** - a bounded e2e run (`--limit 50 --max-cycles 2-3`) on the
   scratch DB. Tens of minutes. Catches stage interactions, gates, counters,
   retries, cache behaviour, server/window lifecycle.
3. **Large** - the full scaled drain (backlog-sized budget, many cycles).
   Hours. Only after basic and medium are clean. Its job is measuring
   throughput, convergence and memory at scale - not finding ordinary bugs.

A failure at a rung is fixed and re-tested AT THAT RUNG before stepping up
again. Never start a scaled run while a smaller rung is red, and never present
a defect a medium run would have caught as a scale finding: report the rung the
evidence came from. When a large run finds something new, add a small-scale
regression (test or fixture) that reproduces it before fixing.

## Sync before anything: local == upstream, always

A stale base silently wastes whole iterations: subagents branch from an old
SHA, main moves underneath them, and the merge pays in conflicts and rework;
a stale shared checkout even loads an old copy of this skill. Rules:

- Before dispatching fixes, merging, or starting a run: `git fetch origin`,
  then `make sync-check` (local `main` vs `origin/main`). Local `main` must
  equal `origin/main` before anything is dispatched from it.
- Every subagent branches from the CURRENT `origin/main` tip at dispatch time
  (record the SHA in its prompt). Never a pinned older SHA.
- If `origin/main` moved while a branch was in flight, the subagent rebases
  (or merges) before pushing; the orchestrator re-checks sync before merging.
- Worktrees live under `~/worktrees` (persistent disk), never `/tmp` (tmpfs:
  cleared on reboot, quota failures). A worktree whose base is behind
  `origin/main` is refreshed or recreated, never reused blindly.
- The shared checkout being behind is a known trap: always read this skill
  and code from an `origin/main` worktree, not the shared checkout.

## Batch changes: verify per batch, not per micro-fix

Re-running the full suites over every small change is the loop's main cost.
Instead, changes travel in batches (change trains):

- One analysis produces a ranked defect list; fixes for a stage accumulate as
  separate commits on ONE branch (one commit per fix, so a red batch is
  bisectable to the exact fix).
- Per fix: targeted tests only (affected modules, offline + DB for those
  modules - seconds to a couple of minutes).
- Per batch: the full gate once (ruff + offline + DB on the batch tree), then
  merge. The merge gate runs on the combined tree only.
- "Iteration" in this skill means one batch + its medium-rung run + deep
  analysis. Per-fix targeted metrics ride along; the mandatory deep analysis
  still happens every iteration, at batch granularity.
- Batch size is bounded by reviewability: one analysis's P0/P1 set for one
  stage, or ~5-8 fixes, whichever is smaller. A red batch is bisected by
  commit, fixed, and re-gated - never split blindly.

## Stage contracts: stages improve in parallel against promises

Serial stage-by-stage work is the other main cost: stage N waits for stage
N-1's run. Replace it with explicit contracts per boundary:

- One handshake doc per stage boundary
  (`docs/product-development-cycle/contracts/<stage>.md`) stating:
  INPUT promise (what the previous stage guarantees: schema, invariants,
  volume profile, UNKNOWN/error semantics) and OUTPUT promise (what this
  stage guarantees the next), each as measurable checks tied to the 4 signals.
- Contracts are versioned (`contract_version`, bumped like planner/prompt
  versions). A breaking change bumps the version and triggers downstream
  revalidation as one batch; a non-breaking fix never touches downstream.
- Each stage has a shadow harness: frozen, versioned corpora at its input
  boundary (frozen frontier seed for crawl, frozen snapshots for acquire,
  frozen parses for extract, frozen claims for verify/score) plus golden
  contract tests. A stage subagent runs its medium rung against frozen inputs
  in minutes - no upstream run needed, current code exercised via `--force`
  on that stage.
- Tracks run in parallel: one subagent track per stage, each burning down its
  contract defects against its frozen corpus. The single GPU is queued
  (one GPU stage at a time, scheduled centrally); CPU-stage work (plan,
  verify, materialise, score) is fully parallel.
- Integration is by contract order at batch merge: orchestrator merges stage
  trains, runs ONE medium e2e to prove the contracts compose end to end,
  deep-analyzes that, then the ladder's large rung at milestones. Frozen
  corpora refresh at each large rung.
- A contract test failure blocks the batch exactly like a red suite: parallel
  tracks may not drift from their promises.

## Sped-up development process (PROVISIONAL — not the quality bar)

This section is an accelerator for parallel subagent work. It does NOT
replace the phase loop, run ladder, deep analysis, or merge gates above:
nothing lands on `main` except through that normal quality bar. The
"Batch changes" and "Stage contracts" sections above are provisional
working modes governed by this section until the user reviews and promotes
them. The user will reconcile this section with the normal iteration
process later, once every track has met its own targets.

### Data reuse and continuous refresh

- Every stage output and frozen corpus carries a producer stamp: stage,
  code SHA, config version, prompt/schema versions, `contract_version`,
  produced-at.
- Downstream stages REUSE the latest available upstream data whenever the
  producer stamp still matches current `main` for that stage (its code,
  config and prompts unchanged). Never re-run an upstream stage just to
  feed yourself.
- A dedicated REFRESHER subagent continuously re-runs live `main` code
  (ladder discipline, detached durable jobs, foreground waits) and
  publishes refreshed data versions. Stage tracks always consume the
  latest published version and record which version they used.
- Refresh cadence: after every merge train lands. Data whose producer is
  behind `main` by more than one train is flagged stale; tracks note the
  delta explicitly and never silently treat stale data as current.

### Roles

- **Refresher track:** runs `main`, refreshes data/corpora, publishes new
  versions. Never fixes stage code.
- **Stage tracks:** improve toward their contract targets using the latest
  available upstream data. They never wait for an upstream track's fix;
  they note the data version they built against.
- **Integrator:** merges tracks into `main` — the orchestrator, or one
  delegated merge subagent. Exactly one integrator at a time; it owns sync
  checks, batch gates and the integration medium run.

### Pause / unpause protocol

The user may pause at any time (e.g. the GPU is needed elsewhere), and will
periodically ask to pause and unpause. The orchestrator relays this to ALL
active subagents — stage tracks, refresher and integrator alike:

- **On pause:** relay immediately. Every track stops new work, reaches a
  safe point, commits and pushes any completed fix, releases its GPU
  window and stops its server. The orchestrator stops durable jobs, kills
  any leftover model server, verifies RAM and VRAM are actually freed
  (`free`, `nvidia-smi`), and reports the paused state. Nothing
  compute-heavy survives a pause.
- **On unpause:** relay to all tracks. First re-sync (`git fetch`,
  `make sync-check`, rebase if `main` moved), the refresher refreshes data
  to current `main`, then tracks resume from their durable branches and
  data versions.
- Paused is the default state. No track self-resumes; only the user's
  unpause resumes work.

## Requirements and testing (read before every iteration)

- Acceptance bars ("good enough" per stage):
  `docs/product-development-cycle/requirements.md`
- How bars are measured (gates, rates, sampled audits, cadence):
  `docs/product-development-cycle/testing.md`
- Per-stage promises: `docs/product-development-cycle/contracts/`

Every iteration states its phase, runs the phase command, then judges the
stage against requirements.md using testing.md tiers. Ratified
2026-12-29: audit samples 30–50/stage/milestone; programmes precision
tolerance ≤1 false positive with recorded reason; completeness bars 80%;
quantitative rollup every medium run, qualitative audit at milestones.

## Polling subagents: the orchestrator never waits blind

The orchestrator must never idle waiting on a job it started, and must never
assert a job's state from memory ("still running" without a fresh check in
the same turn is a defect — the user checks in only rarely, and a wrong
assertion wastes their check).

- Every long-running job (pipeline run, suite, drain) gets a dedicated
  POLLER subagent at launch. The poller block-checks fresh state in
  repeated calls: `systemctl --user is-active/show`, process list,
  artifact mtimes/sizes, DB counts. It reports state changes, stalls
  (no progress evidence), and completion — always ending with
  Result/ExecMainStatus, journal outcome and artifact paths.
- If the harness backgrounds the orchestrator's own foreground wait at its
  timeout cap, responsibility does not transfer to the background shell:
  the poller subagent owns the wait; the orchestrator resumes on the
  poller's report, then re-verifies state itself before acting.
- User-facing claims about a job's state require a fresh verification in
  the same turn; otherwise phrase as "last verified at <time>: <state>".
- Pollers never start, stop, edit or fix anything. One poller per job.

## Stop condition: small-scale completion triggers a decisions audit

The loop's job ends when a SMALL-SCALE run passes all requirements for
all 9 stages (per requirements.md/testing.md: tier-1 invariants green,
bars met or explicitly scale-pending with queue proofs landed). At that
point, WITHOUT being asked again:

1. STOP. No medium/large runs, no new fix batches. Relay the pause to
   every active subagent, stop durable jobs, free RAM/VRAM (pause
   protocol), and report the per-stage small-scale verdict table.
2. REMIND THE USER, in so many words, to trigger a DECISIONS AUDIT
   before any medium-scale work. The reminder is part of the deliverable,
   not an optional follow-up line.
3. The audit (triggered by the user) reviews every fix decision made
   during the loop and classifies each: PATCH (local guard/threshold/
   prompt tweak that made the symptom stop) vs STRUCTURAL (fix at the
   producing stage/mechanism). For each patch it asks: what structural
   change should this problem have triggered instead, and what did the
   patch cost (derivation bumps re-queueing work, verifier backstops
   masking extractor defects, guard-on-guard locality arms races,
   mis-derived bars, absent-vs-zero counter traps rediscovered per stage)?
4. Convert structural findings into backlog entries with owners, and
   amend THIS skill so the pattern cannot recur: when a defect is found,
   classify it patch-vs-structural BEFORE fixing; a patch requires a
   written reason the structural fix is impossible or uneconomic now;
   bars must be derived from measured physics, not prior-corpus folklore;
   deterministic-code changes that stale prior outputs must bump the
   derivation/resume keys in the same commit; every consumer-facing
   counter is explicit-zero from day one.
5. Run the audit (and its skill amendments) with the largest frontier
   model available at trigger time, then re-verify the amended skill
   against the loop's own history before resuming any scaled work.

Medium/large rungs resume only after the audit and skill amendments land.
