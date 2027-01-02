# Phase-by-phase iterative improvement loop (exact)

This is not a generic agent loop. It is the exact loop used in this repo to
harden one pipeline phase at a time. Follow it literally.

## The user outcome is the acceptance criterion

The product exists for one outcome: **help a user choose the best bachelor's
college for them**. Everything below serves that directly or indirectly.
A green test, a green run, or a clean log is not progress by itself. Before any
fix or phase closure, answer: *what does the user see differently now — a more
correct, more complete, or more trustworthy recommendation?* If the answer is
"nothing, but the test passes", it is not done. Judge every finding on user
impact: wrong/withheld/misleading recommendation, missing data, false
confidence, or the ability to actually produce a recommendation at scale.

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

**Zero-data rule (all phases):** a measurement with no data is `UNKNOWN`/not
measured, never pass. `provenance_coverage` over zero claims is a vacuous failure,
not 1.0. An aggregate whose stage was never observed is `UNKNOWN`, never `0`/`False`.
A gate/test that passes vacuously is itself a defect to fix in that phase.

## Aggregate stats the logs manager MUST compute + store (every phase)
The logs manager (not the agent) computes and persists these, per run:
- **not-cached count + exact reason** for every `cache_store_skipped` (tier,
  `needs_review`, `ocr_anomaly`, `fallback_from`, `is_empty`, `tier_uncached`,
  `store_refusal`, `engine_unpinned`). Not-caching is a QUALITY SIGNAL FAILURE to
  investigate, never a benign skip.
- **T3 count** (human-queue) + anomaly reasons.
- **UNKNOWN count** (value is a first-class stat; never 0/50). Missing stage data
  is UNKNOWN, not zero.
- Per-tier counts (T0/T1/T2/T2b/T3), pages, failures, VRAM peak, pages/s.
- **Actionable insights** for phase 1 (crawl) too — the logs manager must store
  them, not just the agent.
- **Exact artifacts on EVERY negative incident** logged anywhere (failed doc,
  not-cached, T3, UNKNOWN, OOM, adapter failure): store the artifact path/bytes
  (snapshot, parse payload, log slice, summary) so it can be analyzed later.
- **Canonical stage ids** from the registry; counts/failures deduplicated; a
  failed stage reported failed in every surface; honest idempotent no-ops
  distinguished from zero-work failures by a registry `work_definition` /
  no-op policy.

Persist to a durable store (DB table / JSONL under the run dir), queryable via
`fmd pipeline insights`. Every aggregate must be recomputable from durable state
and cross-checkable (at least one count per iteration reconciled against the DB).
If the loop cannot see the truth, fixing observability is part of the phase.

## Root-cause discipline — forbidden patch moves

A change is a **patch** (forbidden) if it:
- special-cases the failing document, source, predicate, fixture, or batch size;
- weakens, widens, reroutes, skips, or deletes a guard, test, or assertion instead
  of fixing the producer of the bad/missing data;
- raises a cap, timeout, threshold, or limit without proving the work now
  completes (raising the number and asserting the new config value is not a fix);
- turns a failure into a skip, abstain, fallback, partial success, suppressed
  warning, or a cheaper representation (`T1/T2 failed → T0 text`, verifier error
  → continue, exception → `uncertain`/`None`, DB error → "no data");
- adds or keeps an alternative path when one option is clearly right
  (invariant 12), or leaves the old wrong path alive beside the new one;
- excludes a document/source to save compute or avoid UNKNOWN instead of tracing
  the UNKNOWN to source-or-pipeline (AGENTS.md: never exclude a document to save
  compute);
- reports a partial/truncated/UNKNOWN result as complete.

If the root cause cannot be fixed in this patch, record a decision/gap and
quarantine the bad artifact visibly (`T3`/`needs_review`/failed stage) — never
silently skip, drop, or average it away.

### Required evidence for every fix
1. **Reproduce** on a real artifact/query (not only a new fixture) and state the
   observed bad output. For data bugs, name the artifact and the query.
2. **Locate the producer**: which stage produced the bad/missing value; source
   fault or pipeline fault; one-sentence root cause (`symptom → why the producer
   emitted it → why the previous guard/test missed it`).
3. **Requirement**: the user-visible requirement/invariant and its doc reference —
   not merely the currently failing test.
4. **Fix at the producer**, delete the replaced path, and list rejected
   alternatives and why (invariant 12).
5. **Regression test that fails on the old code** and passes on the new; if a
   test cannot be written, give a reproducible manual proof and why.
6. **Before/after user effect**: what recommendation/data changes; if none,
   justify why this belongs in this phase.
7. **Gates**: ruff, offline unit tests, DB-backed tests, and the relevant
   non-vacuous eval/acceptance; then patch review (§ loop step 7); commit + push.

### Constants, thresholds, caps and config
Every new/changed constant is a decision, not a convenience:
- State the quantity it bounds, the evidence class (standard/spec, measurement in
  this repo, cross-module consistency, documented intent), the measured value,
  what happens at 0.5×/2×/10×, and why it is not computed. If it cannot be
  justified, mark it `VERIFY`, record the measurement needed, and do not present
  it as settled. Never tune a number to the current example or batch size.
- If it belongs in `config/*.yaml`, put it there and prove a consumer reads it.
  A key with no reader is a defect; unknown keys must be rejected by the loader.
- Delete alternatives and old paths in the same patch. No "for now" second
  option, no hidden default in code that duplicates config.
- When changing the versioned scoring/registry contract, bump and persist the
  identity so stale scores cannot be silently reused.

### Evidence and gate honesty
- A test must encode the **requirement** and fail if the fix is reverted; a test
  that asserts a raised cap, a fallback, a legacy predicate spelling, a fixture
  count, or any other patch seam is itself a defect. Never change an expected
  value to match a patch; a requirement change needs a decision record.
- No new skip/xfail, no silently skipped DB tests, no mocking the code under
  test. `make test` must exercise it offline (ephemeral Postgres for DB tests).
- Contract tests: producer↔consumer matrix for every predicate/field the product
  consumes; generated API↔web schema contract; every advertised profile input
  changes an output (or is removed from the UI).
- Non-vacuous gates: zero data fails/does not-measure; provenance 1.0 requires
  real published claims each resolving to snapshot URL + fetched_at + sha256;
  acceptance asserts outcomes (programmes materialised, a hard filter decided, a
  ranking complete, displayed numbers link to spans), never JSON shape/hash
  presence. Never use an acceptance payload the UI cannot produce.
- Every eval/acceptance stream exits non-zero on its own gate failure; no
  self-asserting fixtures; extra/hallucinated claims count as errors; golden-set
  size/strata are gates, not comments.
- A phase/change is not complete on unit tests alone; at least one real-path or
  end-to-end artifact must demonstrate the requirement.

## Loop (repeat per phase)
1. **Pick the phase.** State the phase, the user outcome it must improve, and
   the 4 signals. Read the current decision/audit register for the phase; stale
   or unactioned entries are defects to reconcile, not history.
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
   cache-hit / no-op share **by stratum** (source, doc kind, tier, size). A run
   with zero effective work is NOT a scale test: say so instead of counting it as
   one. When batch behavior is in scope, run enough to cross at least two batch
   boundaries; when resume/invalidation is in scope, force a prompt/model/version
   bump or an injected failure.
4. **Tell the user the exact files to tail** (log, `.status`, `raw/`, summary,
   gpu csv) so they can monitor.
5. **Dispatch a DEEP-ANALYSIS subagent** (mandatory, one per iteration) that
   reads every INPUT and OUTPUT artifact in depth and reports the 4 signals with
   numbers. See "Deep analysis per iteration" below. The orchestrator does not
   skim logs itself and does not accept a summary-only report. **Findings are
   claims:** before acting on any blocker/major, a separate counter-auditor
   verifies the evidence and classifies it `CONFIRMED` / `PARTIAL` / `REFUTED` /
   `UNMEASURABLE`. Do not act on an unverified blocker/major.
6. **Fix defects in the pipeline** (not by hand-orchestrating). Dispatch a
   subagent with exact scope + gates; it must satisfy "Required evidence for
   every fix" above and provide the root-cause statement, regression test,
   before/after user effect, and delete old paths. Verify `ruff` + offline +
   DB tests. Merge to `main` only when green **and** patch review passed. Every
   fixing subagent must commit and push its branch. Record deviations in
   `docs/product-development-cycle/05-gaps-and-full-solution-backlog.md`.
7. **Mandatory patch review.** A subagent that is neither the fixer nor the
   analyst reviews the diff against the checklist below. `fix-needed` goes back
   to step 6; only `approve` merges. Do not merge on "tests pass" alone.
8. **Re-run the same single phase command**; confirm the *user-facing outcome*
   and the artifact/DB fact, not just the test. Compare the before/after
   numbers with what the fix predicted; if the signal is flat, investigate, do
   not close. Repeat until the 4 signals are clean AND the exit criteria hold.

## Mandatory patch-review checklist
Reviewer receives the diff, root-cause statement, reproduction artifact, test
results and before/after numbers. It must answer all and give `approve` or
`fix-needed` with specific evidence:
1. Does this fix the producer/root cause, or just the symptom/fixture? Any
   special-case for the failing document/source/predicate/batch/example?
2. Is the old/wrong path deleted? Any new fallback, degraded default, broad
   `except`, silent skip, or alternative left alive?
3. Caps/timeouts/thresholds: is the bound justified by evidence/measurement; does
   the code report `remaining` and fail/flag when work remains; what breaks at
   10×, a different source, a new document, or the next batch?
4. Invariants 1-12 (AGENTS.md): no user-specific logic, computed numbers, span
   provenance, binary filters, UNKNOWN as a value, internship≠employment,
   registry-driven, append-only/versioned, politeness, no paid APIs, no
   fallbacks, one best way. `UNKNOWN` is first-class in every new output.
5. Tests: does the new test fail on the old code? Does any test change weaken an
   assertion? Are DB/real-path tests included and actually run? Any new
   skip/xfail/mock hiding the failure? Is a test asserting a patch seam?
6. User effect: exactly what recommendation/evidence/data changes for the user —
   and is this the best way to serve the goal, not merely a way to make the run
   green?
7. Observability truth: does the logs/insight path compute the new outcome
   correctly, with UNKNOWN/failed distinctions and artifacts; can one aggregate
   be reconciled against the DB/artifact?
8. Config/docs/decisions: dead/duplicate keys or alternatives? version bump for
   scoring/registry changes? notes and decision record updated? stale register
   entries reconciled?
9. Scope: one root cause per patch; no unrelated drive-by edits; commit and push
   present with an accurate message.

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
   util. Reconcile at least one aggregate against the DB/artifacts; a missing
   stage is UNKNOWN, not zero.
3. Report the 4 quality signals (accuracy, coverage, scalability, logging
   quality) with numbers, quoting the artifact each number came from.
4. State **what the run did NOT exercise** (cache hits, no-op share, skipped
   strata, fields/documents/sources never seen) and whether the run proves
   anything about the current code.
5. Trace **every** rejection / filter / not-cached / T3 / UNKNOWN to
   **source-or-pipeline** (the goal question) with evidence and a disposition
   (fixed / justified / measurement needed). A rejection is a question, never a
   conclusion.
6. Audit the fix's tests: do they encode the requirement and fail on old code?
   Are DB/real-path tests run? Any test asserting the patch? Any new skip/mock?
7. List logic mistakes, gaps and concrete next actions, ranked by user impact.

Read-only: the analyst never edits code. A fix goes to a separate fix subagent
that commits and pushes. The analyst does not accept the logs manager's numbers
uncritically; recompute from durable state when they disagree.

## Scale ladder (ratified 2027-01-02)

Scale is defined by **exhausted domains + a total domain cap**, never by URL/s,
fetch efficiency, makespan, or a batch multiplier. The QA objective is
**depth-first, exhaustive domain capture**: work one admitted college domain
completely before moving to the next, so `extract`/`verify`/`score` receive ALL
relevant information about a single college. Only then can downstream
completeness and extraction recall be honestly tested. Sampling a few pages
from many domains cannot answer "can this pipeline extract everything there is
to capture on one college?".

| Rung | Total distinct domains exhausted (cap) | Typical volume |
|---|---|---|
| small | ≤3 | ~150 relevant documents |
| medium | ≤10 | ~500–1500 relevant documents (10 domains × ~50–150 relevant URLs) |
| large | ≤30 | ~1500–4500 relevant documents |

Basis from the observed corpus: ~33 docs/domain mean with heavy domains of
308 / 543 / 623 queued rows, so 10 exhausted domains exercise ~10–20× the
small rung's documents while keeping the domain set bounded enough for 100%
exhaustive accounting. Config keys introduced by the pipeline branch:
`web_politeness.crawl.domain_exhaustion` and
`web_politeness.crawl.max_domains_per_run` (env `FMD_CRAWL_MAX_DOMAINS`).

Politeness (invariant 9: robots.txt, `Crawl-delay`, per-registrable-domain rps,
truthful UA) is a **constraint**, not a throughput bar. 1 rps/domain paces
exhaustive capture; it is not a target to beat. `URL/s`, `E[T]`, fetched MB/s,
and `max_d ΣT_d` (the slowest domain's serialized critical path) remain
**diagnostics** reported for every run so tails and critical paths stay visible —
they are never pass/fail gates. A domain counts as exhausted when 100% of its
due relevant URLs are attempted, stored, or accounted with an explicit coded
reason (failure, robots refusal, cooldown/deferral) before the next domain is
admitted. Two consecutive clean medium runs are still required before a phase
is done.

## Phase exit criteria and the medium-scale promotion gate

Do not call a phase clean or move to the next scale until all of these hold:
- 4 signals clean with numbers, and no open blocker/major from analysis,
  counter-audit, patch review, or the decision register.
- Every negative incident (rejection, not-cached, T3, UNKNOWN, failure) has a
  disposition traced to source-or-pipeline; none is "rejected, so fine".
- Gates are non-vacuous: real-corpus eval/provenance 1.0 with snapshot chain,
  outcome-level acceptance, DB tests actually run, no test pins a patch.
- One canonical command runs the phase (and the chain where applicable)
  autonomously from a clean start through GPU cleanup, with exit codes that
  fail on any degraded/failed step.
- No silent truncation/caps: work `remaining` is zero or explicitly
  dispositioned, totals are true, and no untested limit is hiding work.

**Before promoting to medium scale**, in addition to the above:
- Run the phase at the **medium rung of the scale ladder**: fresh work on
  ≤10 exhausted domains (capped by `web_politeness.crawl.max_domains_per_run` /
  `FMD_CRAWL_MAX_DOMAINS`), each captured exhaustively depth-first before the
  next domain is admitted — ~10–20× the small rung's documents, not a URL/s bar
  or a batch multiplier. Report effective work and cache-hit/no-op share by
  stratum, plus `metadata.domain_exhaustion` (`domains_exhausted`,
  `domain_cap`, `per_domain`). Report wall, memory, VRAM,
  `URL/s`, `E[T]`, fetched MB/s and `max_d ΣT_d` as diagnostics attached to the
  limits they justify, never as pass/fail gates.
- Exercise resume/invalidation: a prompt/model/version bump and a mid-run kill;
  prove partial work is resumable and stale claims/scores retire.
- Fault-inject: engine/tier failure, model server stop/failure, DB error, bad or
  truncated document, poisoned/conflicting claims; prove honest failure or
  visible quarantine — no silent substitute, no lost page/document.
- Full DB-backed tests, non-vacuous eval/acceptance on the real corpus, and a
  counter-audit of the exit report's top claims. A stale decision record or
  unclosed blocker blocks promotion.

## Delegation and context hygiene (orchestrator rules)
- Read AGENTS.md, the implementation brief, and this skill fully before
  delegating. Do not read the whole codebase yourself; delegate reading.
- Give each subagent a disjoint, named slice, the docs it must read, the exact
  deliverable path, and a reading budget (~150–220k tokens, prioritizing source
  + targeted tests/docs; use grep over exhaustive reads). Subagents write a
  detailed report to a file and return a compact summary; the orchestrator keeps
  its context for judgment and synthesis.
- Use separate agents for analysis, counter-audit and fixes; none edits code in
  an audit/analysis role. Findings must cite `path:line`, commit or artifact and
  separate proven from inferred. Never accept a summary-only report for a phase
  analysis.
- Keep raw reports in a scratch path and put only the intended decisions/audit
  docs in version control.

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
- **NO fallbacks (invariant 11):** never degrade to CPU, a weaker tier/model/engine
  or a degraded mode. Force the GPU everywhere model compute happens; if VRAM is
  short, batch smaller; if it still does not fit, FAIL. Any remaining CPU path must
  be an approved exception in the census, never an automatic degradation. The same
  ban applies to model/engine/tier/verification substitutions and broad exception
  swallowing on data paths.
- **One best way, no alternatives (invariant 12):** if one option is clearly better
  for all cases, delete the others even if the code is not fallback-shaped. Either
  do it right or stop and report it could not be done right.
- Every subagent that FIXES anything must also `git commit` + `git push` its
  branch (the cloud remote is the backup; uncommitted work can be lost).
- Single GPU: never run two GPU phases in parallel.
- Invariant 11: no silent fallback; fail fast; degraded states explicit + halting.
- Config-driven; no user-specific logic. No dead config keys; unknown keys fail.
- No test-only fixes, no weakened gates, no silent caps, no new fallback; delete
  the old path in the same patch.
- Never exclude a document to save compute. A guard may quarantine a bad page or
  flag an anomaly; it must not throw away the document.
- Leave the machine clean (server stopped, GPU free) and report free GPU.
- A patch review, counter-audit of blockers/majors, and non-vacuous gates are
  mandatory, not optional polish.
