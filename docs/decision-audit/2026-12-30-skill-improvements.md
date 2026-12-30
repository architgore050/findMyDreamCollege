# Skill improvements — preventing the patchy-fix loop from recurring

**Date:** 2026-12-30
**Applied to:** `.opencode/skills/phase-improvement-loop.md` (updated in this working
tree; not committed).
**Based on:** the findings in
[`2026-12-30-architecture-decisions-audit.md`](./2026-12-30-architecture-decisions-audit.md)
and [`2026-12-30-code-review-audit.md`](./2026-12-30-code-review-audit.md).

## Why the old loop produced patchy fixes

The audited defects share a root: the loop rewarded *green signals* (tests, summaries,
small-batch runs) more than *user outcomes*, and it had no mechanism forcing a fix to
touch the producer of bad data rather than the place where it surfaced. Concretely:

| Observed failure (evidence) | Missing guardrail in the old skill |
|---|---|
| Gates passing on shape/zero data: provenance 1.0 on 0 claims, 5-entry golden set, acceptance on empty DB, `make test` skipping DB tests (`ARCH-09`, `ARCH-25`, `CR-08`, `CR-83`) | No non-vacuity rule, no requirement-level acceptance, no test-quality review |
| Caps raised, not work completed: verify cap 500→10k while queue intake stayed 500; gapfill steps 8→40 after hitting 8 (`ARCH-13`, `CR-11`, `CR-67`) | No rule that a cap change is a decision requiring proof the work completes and remaining=0 |
| Fallbacks/substitutes: T1/T2→T0, silent verify skip, model context satisfies guards, exception→uncertain, source disabled instead of dispatch fixed (`ARCH-11`, `ARCH-12`, `ARCH-17`, `ARCH-19`, `ARCH-20`) | "No fallbacks" listed only as a rule for CPU; no producer-level root-cause gate |
| Tests assert the patch: `UNKNOWN is False`, T0 fallback, legacy predicate fixtures, `living="hostel"`, review "refuses without note" that submits (`ARCH-25`, §3 code review) | No red→green requirement, no "test change is a finding" rule, no patch review |
| One invariant enforced in one reader: supported claims only in materialisation; scope guard bypassed for dicts; recognition routed away from cutoff (`ARCH-02/03/05`) | No producer↔consumer contract test and no "single boundary" demand |
| UNKNOWN/zero conflation in derived metrics: zeros when stage unobserved, failed run shown ok, double-counted failures, missing artifacts (`ARCH-24`, `CR-62`) | Loop trusted the logs manager instead of requiring cross-checks and tri-state metrics |
| Silent truncation: 500/100/200/2000 caps, offset never advances, `total = len(rows)` (`ARCH-21`, `CR-14`) | No `remaining` contract, no "no silent cap" rule, no cross-batch scale test before medium |
| Profile advertised but unused; acceptance uses web-impossible payload (`ARCH-07`, `CR-07`, `CR-84`) | No rule that every advertised input must change an output, or that acceptance uses the real user contract |
| Agent findings accepted without adversarial check; audits stale (register/census) (`ARCH-27`, method) | No counter-audit mandate; no decision reconciliation |

## Changes made to the skill

1. **User outcome is the acceptance criterion** (new opening section). Explicit: green
   tests/runs are not progress by themselves; ask what the user sees differently.
2. **Zero-data rule.** Zero claims ≠ provenance 1.0; unobserved stage ≠ 0; vacuous
   gates are defects.
3. **Root-cause discipline (forbidden patch moves).** Enumerates the exact moves that
   were happening (special-case, weaken guard/test, raise cap without proof, turn
   failure into skip/fallback/partial success, exclude to save compute, partial-as-
   complete) and requires: reproduce on a real artifact → locate producer → requirement
   → producer fix + delete old path → regression test → user effect → gates.
4. **Constants/thresholds/caps/config as decisions.** Evidence class, measured value,
   0.5×/2×/10× behavior, why not computed; VERIFY when unsettled; prove a consumer
   reads every config key; strict loaders; version identity for scoring/registry.
5. **Evidence and gate honesty.** Requirement tests that fail when the fix is
   reverted; no skip/xfail/mock hiding; DB tests run offline; producer↔consumer and
   generated API↔web contracts; each advertised profile input changes output; acceptance
   asserts outcomes and uses a real user-shaped payload; eval streams exit non-zero;
   extra claims count as errors.
6. **Mandatory patch review** (step 7 of the loop) by an agent that is neither the
   fixer nor the analyst, with a 9-point checklist (root cause vs symptom, special-
   cases, deletion of old paths/fallbacks, caps/remaining/10×, invariants, test
   honesty, user effect, observability truth, config/docs/scope). Merge only on
   `approve`, not on "tests pass".
7. **Counter-audit of blocker/major claims** before action (verdicts
   CONFIRMED/PARTIAL/REFUTED/UNMEASURABLE); the orchestrator does not act on
   unverified claims.
8. **Deep analysis expanded:** reconcile aggregates against the DB/artifacts; report
   what the run did NOT exercise; trace every negative to source-or-pipeline with a
   disposition; audit the fix tests; verify effective work and cache/no-op share by
   stratum; state whether the run proves anything about current code.
9. **Phase exit criteria + medium-scale promotion gate.** Before medium scale: ~10×
   batch and two batch boundaries on fresh work; resume/invalidation (prompt/model
   bump, mid-run kill); fault injection (engine/tier, server, DB, bad/truncated doc,
   conflicting claims); measured wall/memory/VRAM/pages/s; non-vacuous eval/acceptance
   on the real corpus; counter-audit of the exit report; no open blockers.
10. **Observability truth in aggregates.** Canonical stage ids, tri-state UNKNOWN
    metrics, failed runs visible everywhere, deduped failures, artifacts for every
    negative incident, dry-run writes nothing, cross-checkable counts, per-stage
    work definition/no-op policy.
11. **Delegation/context hygiene.** Disjoint named slices, ~150–220k token budgets,
    full report to a file + compact return, separate analysis/counter-audit/fix roles,
    evidence citations, no whole-repo reading by the orchestrator.
12. **Rules section strengthened**: no test-only fixes, no weakened gates, no silent
    caps, no new fallback, delete the old path in the same patch, never exclude a
    document to save compute, mandatory patch review/counter-audit/non-vacuous gates.

## How to use this in the next fixing round

- Treat the two audit docs as the work queue. Do not start a fix without a root-cause
  statement per fix; route each through §loop step 6 and the patch-review checklist.
- Fix in the order of the architecture audit's §1 table / code review's §7 waves.
  The first wave is about stopping wrong/hidden data; it is not "more tests".
- After the fixing round, reconcile the decision register/census and run the
  medium-scale gate checks before starting the medium loop.
- If a patch-review item cannot be answered with evidence, the patch is not done —
  this includes "the test asserts the new cap".

## What this skill still cannot guarantee

- It cannot decide product intent (e.g. whether income is a band or a point, whether
  T3 adjudication remains required, whether hosted providers exist in v1); those are
  recorded as decisions/uncertainties, not silently resolved.
- It relies on the logs manager being truthful; the audit found it is not yet. Fixing
  observability is therefore in scope for the phase, not a separate concern.
- It does not replace an independent audit at each scale; it makes the per-iteration
  checks capable of catching the failure classes this audit found.
