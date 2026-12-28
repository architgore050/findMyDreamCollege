# Requirements — what "good enough" means per stage

Status: **ratified** (2026-12-29, decisions at the end). Governing
process: the original phase-by-phase loop (see
`.opencode/skills/phase-improvement-loop.md`). The sped-up process remains
provisional and is not the quality bar. Per-stage promises live in
`contracts/`; this doc sets the acceptance bars those promises must meet.

## Goal

A sourced, filterable shortlist of bachelor's-level MLT/MLS programmes in
India that a researcher can act on: is it really an MLT bachelor's, is it
recognised, how long (incl. internship), how many seats, what does the
first year cost in total, which exam/window applies, who affiliates it,
what language is it taught in. Every published number resolves to a span
(`claim → extraction → snapshot → URL + fetched_at + sha256`); UNKNOWN is
a value, never 0/50.

## Meta-definition of "good enough"

A stage is good enough when the next stage can trust it as sole supplier:

1. Accuracy invariants hold absolutely (provenance resolves; no silent
   wrong values; UNKNOWN preserved).
2. Offered = accounted; every remainder carries a coded reason.
3. Backlogs are bounded and not growing.
4. A full-corpus sweep is feasible in time/memory on this machine.
5. Two consecutive medium runs with no P0/P1 from deep analysis.

## Per-stage requirements

### crawl (contributes: recall ceiling)
- Queued frontier non-growing over a drain at the admission bound (1000).
- ≥95% of due URLs attempted per cycle budget; 0 robots/politeness
  violations; dedupe basis auditable on 100% of stored docs.
- 0 domains stuck without a terminal/cooldown reason; zero-ref domains
  explained.
- Throughput (corrected derivation, 2026-12-29): a fixed URL/s bar is
  meaningless without the transfer-time distribution, because steady-state
  drain rate is bounded by concurrency over mean transfer time, `W/E[T]`,
  whatever the code does. The old "≥0.25 URL/s" came from drained13ad
  (249 fetched in 7835 s ≈ 32 s/URL serial per domain; ×8 domains = 0.25/s).
  This corpus is a different mix: mean transfer 162 s (median elapsed
  10.4 s, ok rates median ~23 KB/s, 24 MB drips at 11-27 KB/s), so
  0.25 URL/s would need W ≥ 41 (0.25 × 162) — a politeness/width change,
  not an efficiency fix. The bars are therefore: (i) drain-only
  steady-state efficiency ≥0.8×W/E[T] measured from fetch completions
  over ≥200 attempts (this corpus at W=8: ≥0.040 URL/s); (ii) batch
  makespan ≤1.2×max(Σdur/W, max_task) over the same completions;
  (iii) fetched MB/s reported alongside any URL/s figure, with E[T] and
  the corpus mix stated. Memory bounded by in-flight width, not backlog
  size.
- Measurement QN: `metadata.drain{budget,attempted,done_*}` plus fetched
  MB/s and E[T] from fetch completions (see throughput derivation above),
  `metadata.admission{bound,queued_at_start,deferred_by_cap}`,
  `metadata.frontier{*}`, `drain.concurrency{peak_running}`,
  `scrape-failures` log. QL: manual sample of 20 fetched docs (right
  institution, bytes match URL kind, robots decision sane).

### ingest (contributes: identity universe)
- 100% of inventory docs scanned → ingested / dedupe-alias /
  not-applicable, with offered known (never UNKNOWN offered).
- Entity matching state-aware: same normalised name in two states never
  silently collapses to one row.
- Kind derived from source declaration/provenance only; hospital rows
  excluded from institution alias resolution; unprovenanced residual
  counted, target <1%.
- No invented website/type/state (explicit text or source metadata only).
- Scan is keyset-paginated (no oldest-N starvation window).
- Measurement QN: `inventory_*` partition counters sums,
  `entities_created/matched`, `entities_reclassified_hospital`, per-source
  `fields{}` for ALL sources. QL: sample 30 entities across sources vs
  their payloads (kind/state/type correct?).

### plan (contributes: what is worth converting)
- Actionable unplanned backlog <2% of evidence docs and shrinking.
- 100% of candidates accounted (linked / terminal / parked-with-signal).
- Family detection recall ≥95% on a golden programme-evidence sample
  (prospectus, syllabus, seat matrix, fee schedule).
- Entity link ≥98% where a host hint exists.
- `needs_review` queue decreasing; ambiguous verdicts never
  terminal-refused; per-doc cost not O(universe) (alias index cached).
- Measurement QN: `corpus_unplanned{reason}`, `plan.review_*`,
  `plan.entity_backfilled`, golden-set recall script. QL: sample 50
  abstained/needs_review docs — was abstaining correct?

### acquire (contributes: bytes → trustworthy text)
- `selected = parsed+refused+needs_review+failed` exactly.
- T3/undecodable ≤2% of documents; page-truncation quarantines pages,
  never whole documents (≥95% of pages preserved in affected docs).
- Cache exact under tool-version pinning; reconversion ≈0 on unchanged
  inputs; every `cache_store_skipped` carries its exact reason.
- Pages/s measured per tier; VRAM fits with headroom (0 OOM, 0 CPU
  fallback); memory bounded by batch size.
- Measurement QN: quality-stats `not_cached{by_reason}`, `t3{by_reason}`,
  `page_quarantine{}`, `pages{pages_per_s}`, `vram_peak_mib`. QL: sample
  30 parses across tiers — readable? mojibake fed downstream?

### extract (contributes: the evidence values themselves)
- `provenance_coverage == 1.0` on eval (existing hard gate).
- Verifier rejection <10%, top reasons traced to source-or-pipeline.
- Decision predicates (programme_name, duration, internship, recognition,
  seats, fee amount+currency+period, medium, affiliation, exam) populated
  or explicit-UNKNOWN on ≥90% of relevant linked docs; golden recall ≥90%
  where printed.
- UNKNOWN counted with source (never null); chunk failures never silent.
- Measurement QN: eval provenance report, `rejected_claims{by_reason}`,
  predicate coverage rollup over linked snapshots. QL: sample 50 claims
  stratified by predicate — value correct in context, span proves it?

### gapfill (contributes: UNKNOWN → evidence)
- 100% of UNKNOWN decision fields on in-scope programmes attempted or
  terminal-with-reason.
- Durable yield measured: claims produced per request (target >0 and
  rising; today only requests are counted).
- Zero spins: identical query repeats = 0; due pairs requeued ≤1/expiry;
  exhausted pairs terminal.
- Measurement QN: `gapfill/summary.json` census, `cooldown_due_requeued`,
  yield = claims created from consumed requests / requests consumed.
  QL: sample 20 terminal requests — truly exhausted or premature?

### verify (contributes: last line before scores)
- 100% of pending claims verdicted (supported/rejected/unverified with
  reason); repair bound honored; `policy_version` stamped.
- False-accept rate ≈0 on a golden fabrication set.
- Provenance and verification reported separately (never conflated).
- Measurement QN: `considered/verified/verification_rejected/unverified`,
  eval `fabrication_caught_rate/false_accepts`. QL: sample 50 verdicts +
  golden fabrications — would a human agree?

### programmes (contributes: the inventory/shortlist itself)
- Audit-sample precision: 0 Master's / document-title / non-MLT false
  positives in-scope.
- ≥99% of duplicate flags adjudicated (merged with audit, or cleared as
  distinct).
- Completeness on in-scope: recognition known ≥95%, duration ≥90%,
  seats ≥80%, fee cost item ≥80%, medium ≥80%, affiliation ≥80%;
  remainder explicit thin UNKNOWN with gapfill queued.
- Cost/exam accounting balances 100% (`claims == accounted` per bucket);
  every field resolves to a claim id in `field_sources`.
- Measurement QN: `metadata.table{with_*}` extended to medium/affiliation,
  `programmes_without_*`, cost/exam counters. QL: sample 30 in-scope rows
  — real bachelor's MLT? every field sourced?

### score (contributes: user-visible ordering)
- Queue reaches the tail every cycle (no fixed-prefix starvation);
  gated/unverified rows never scored or served.
- Stale scores = 0 (claims_hash includes verification state).
- ≥80% of scored entities: point composite present, interval width
  reflects evidence (not default [0,100]); every NULL carries its
  unknown-reason chain.
- Reproducibility exact: same claims_hash + versions ⇒ same score.
- Measurement QN: `selected/programmes/written/skipped/unknown`,
  `programme_coverage{populated_histogram}`, per-sub-score
  `unknown_reason`. QL: researcher task — build a shortlist for a
  synthetic runtime profile; are explanations/UNKNOWNs actionable?

## Milestone definition

One medium e2e on current `main` where: every stage gate passes
offered-vs-done, provenance = 100%, frontier non-growing, completeness
bars met or explicitly thin-with-gapfill, and deep analysis finds no
P0/P1. A subsequent large run then proves only scale (time/memory),
never new correctness.

## Measurement approach (QN + QL)

- **Quantitative (hard gates + diagnostics):** existing counters per
  contract §3, eval provenance report, and a fixed rollup (programmes
  completeness, claims by predicate/reason, frontier/retry states,
  throughput, VRAM/RSS peaks). Hard gates (100% provenance, 0 violations,
  offered=accounted) fail the milestone; rates guide the next iteration.
- **Qualitative (sampled audits):** per milestone, stratified samples
  (by reason code, tier, source, domain) adjudicated against a written
  rubric (correct / wrong / honestly-unknown). Findings convert into
  golden fixtures and contract tests so they stay fixed.
- **Cadence:** quantitative rollup every medium run; qualitative audit +
  deep analysis every milestone. Two consecutive clean mediums = stage
  done; large runs only re-prove scale.


## Ratified decisions (2026-12-29)

1. Qualitative audit sample sizes: **30–50 per stage per milestone** —
   acceptable.
2. Programmes precision tolerance: **≤1 false positive** (Master's /
   document-title / non-MLT) in the audit sample, with the reason
   recorded on the row. Zero remains the aim; one recorded case does not
   fail the stage.
3. Completeness bars (seats, fees/cost, medium, affiliation): **80%** on
   in-scope programmes, remainder explicit thin UNKNOWN.
4. Cadence: **quantitative rollup every medium run; qualitative sampled
   audit at milestones** (with deep analysis). See `testing.md`.
