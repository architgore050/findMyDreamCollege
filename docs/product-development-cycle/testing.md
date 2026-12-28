# Testing & measurement — how requirements are proven

Companion to `requirements.md` (the bars) and `contracts/` (the promises).
Ratified 2026-12-29. Governing process: the original phase loop in
`.opencode/skills/phase-improvement-loop.md`.

## Three tiers of evidence

1. **Hard invariants (binary gates).** Provenance coverage 1.0, 0
   politeness violations, offered = accounted, stale scores 0, no silent
   wrong values, UNKNOWN never 0/50. Any failure fails the milestone.
   Proven mostly by existing counters/eval (contract §3 per stage).
2. **Rates with denominators (diagnostics).** Completeness %, backlog
   trends, throughput, T3/rejection rates, yield. Always reported with
   denominators and over ≥2 runs (trend beats point reading — a relabelled
   partition once masqueraded as growth). Rates guide the next iteration;
   they fail a stage only against its ratified bar.
3. **Qualitative sampled audits (honesty check).** Counters can be green
   around a wrong definition; a human reading actual documents cannot be
   fooled the same way. Every audit finding becomes a golden fixture or
   contract test so it stays fixed.

## Quantitative rollup (every medium run)

From run artifacts + DB, per stage use the exact counters in its
contract §3. Headline rollup (one pass, both DBs' run dirs):

- provenance coverage (eval), claims by predicate/status/reason;
- programmes completeness: recognition/duration/seats/cost/medium/
  affiliation populated vs explicit-thin UNKNOWN, in-scope denominator;
- frontier queued/done/failed trend + admission deferred counts;
  corpus_unplanned partition (actionable vs settled vs parked);
- per-tier pages, pages/s, VRAM/RSS peaks, OOM/restarts;
- gapfill yield = claims created from consumed requests / requests
  consumed (counter to be added by the loop when missing);
- score: queue reached tail, NULL-composite share + interval widths,
  stale-score count.

Surfaces: `fmd pipeline insights`, `logs/quality-stats.json`,
`pipeline_run_quality`, eval report. SQL ledger drops some metadata —
treat DB counters as authoritative, run-dir JSON as complete.

## Qualitative audits (every milestone, 30–50 per stage)

Stratify by reason code / tier / source / domain (sample the suspicious
buckets, not just random rows). Rubric per item: **correct** /
**wrong** (value or decision false) / **honestly unknown** (absent,
recorded, sourced). Record adjudicator + rationale per item.

Golden sets to seed once from the scratch corpus and reuse:
plan evidence sample (family recall), verify fabrication set (false
accepts), extract claims sample (value-in-context), programmes rows
(precision), crawl fetched-docs sample (right bytes/robots).
Labelling is one-time; regression value is permanent.

Per-stage audit focus: crawl 20 fetched docs; ingest 30 entities vs
payloads; plan 50 abstained/needs_review; acquire 30 parses across tiers;
extract 50 claims stratified by predicate; gapfill 20 terminal requests;
verify 50 verdicts + golden fabrications; programmes 30 in-scope rows;
score researcher-task walkthrough on a synthetic runtime profile
(no user-specific logic in code — profiles are runtime input).

## Cadence and scale applicability

- **Small/basic runs:** evaluate tier-1 invariants, reconciliation and
  counter presence; report rates with denominators, marked
  scale-pending where denominators are tiny.
- **Medium runs:** full quantitative rollup against every ratified bar.
- **Milestones:** qualitative audits + deep analysis. Two consecutive
  clean mediums (tier-1 green, bars met, audits clean) = stage done.
- **Large runs:** prove only scale (time/memory/convergence), never new
  correctness.

## Open instrument gaps (loop work items, not blockers)

- Gapfill durable-yield counter (claims per consumed request).
- One-command completeness rollup printing every bar vs actual.
- Golden sets listed above (seed + label).
