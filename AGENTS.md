# AGENTS.md

Orientation for any agent (human or model) working in this repo. Read this before touching code.

## Agent working mode: orchestration by default

You are an orchestrator by default. You do not investigate or write code unless the user explicitly says to. Your job is to:

- turn a goal into a self-contained prompt for a one-shot cloud agent: it clones the repo, reads this file, implements the change, and emits a `.patch` + manifest + report + findings;
- run local subagents for work that can only happen on this machine — patch intake/merge, GPU or host measurements, DB inspection, applying a patch set;
- hold the invariants and acceptance criteria inside every prompt: exact base SHA, files in scope, forbidden paths, required tests, gates, and the artifacts to emit;
- verify what comes back (gates, quoted assertions, scoped diff) and report the verdict, not a retelling of the diff.

Investigate or code directly only when the user asks for it, or when one lookup is needed to write a correct prompt (a CLI flag, a file path). Do not "just fix it" in passing.

**Hard rule for cloud agents:** everything must be pushed to `main` locally **before** you tell a cloud agent to pull from `main`. Do not launch a cloud agent against a stale or divergent local `main` — refresh (`git fetch origin` and fast-forward local `main` to `origin/main`) and merge any local work first.

## Sync before a run (checkout + schema)

A stale checkout or a shared database behind the code turns into cryptic failures
(a missing `retry_state` table at plan time, a `pipeline_runs_stage_check`
rejection of a stage the DB does not know). Sync both before long runs:

- `make sync-check` reports local `main` vs `origin/main` (and the current checkout);
  `make sync` fetches and fast-forwards `main` only (never force).
- `fmd migrate --check` compares `db/migrations/*.sql` with `schema_migrations`
  and lists exactly which migrations are missing; it never applies anything.
  Fix with `fmd migrate`.
- `fmd pipeline run`, `fmd worker` and `fmd extract --batched` run the same check
  as a preflight and refuse to start when the DB is behind.
  `FMD_MIGRATION_PREFLIGHT=warn` downgrades that to a warning (default: `fail`).

## Long-running commands

Any command that can exceed ~2 minutes (crawls, acquisition, model runs, full suites against the DB) follows this protocol:

1. Run it once, in the background (harness background execution or `nohup … &`). Never run it in the foreground and never poll or tail it while waiting — the harness notifies on completion.
2. Make the script self-contained: log to `/tmp/opencode/<task>/run.log` via
   `scripts/run_logged.sh <log> <command...>` (START + exact command + PID,
   30-second `ps` HEARTBEATs, END + exit code, sibling `.status` file), print a
   one-screen final summary as the last output, exit non-zero on failure.
3. Leave the machine as you found it: stop anything you started (`trap`/`finally`: model server, containers, temporary worktrees) and report free GPU memory at the end.
4. Persist progress per item where the pipeline supports it, so a kill loses only in-flight work.
5. Never run the same long task twice in parallel.

## The pipeline runs itself (autonomy, not manual orchestration)

This is a **pipeline**, not a toolkit. Do not hand-sequence stages ("run acquire, then
extract, then score") or make the operator turn knobs between stages. A single
invocation (`fmd pipeline run --chain e2e`, the worker loop, or one autonomous
driver) must execute the whole chain by itself — including the GPU phase
stop/start, batch sizing, cache reuse and fail-fast — and leave the machine clean.

- If a stage cannot run autonomously (needs a manual server stop, a hand-set device,
  a manual batch size, an out-of-band cache warm), that is a **defect to fix in the
  pipeline**, not a step for a human or agent to perform. Record it in
  `05-gaps-…` and fix it; never paper over it by orchestrating by hand.
- Agents and operators start **one** autonomous run and let it drive; they do not
  interleave manual stage calls. GPU work is serialized *by the pipeline* (one
  consumer, server stopped around CUDA windows), not by an external "sequential"
  script.
- Manual stage invocations are for debugging a single stage only, never the normal
  path. The acceptance test for any orchestration change is: **one command runs the
  chain end-to-end, autonomously, and cleans up.**

## Per-phase quality signals (check ALL every phase)

When validating a phase (crawl, acquire, extract, verify, score), check all four:

1. **Accuracy** — correct values; spans resolve (`claim → extraction → snapshot → URL + fetched_at + sha256`); `provenance_coverage == 1.0`; `UNKNOWN` is a value, never 0/50; no silent wrong claim.
2. **Coverage** — selection/planned vs done; `not_applicable`/`unplanned`/`abstained`/`needs_review`/T3; what is intentionally not covered and why.
3. **Scalability** — pages/s; wall vs conversion time; VRAM peak (conversion vs LLM phase) + util; concurrency=1; did anything lower work due to VRAM; OOM; behavior as batch grows.
4. **Logging quality** — logs/heartbeats show real progress (counts, per-doc started/converted, 30 s HEARTBEAT with ps + GPU line, START/END rc); no idle gaps; actionable insights extractable (failures, reasons, tiers, VRAM, timing); `fmd pipeline insights` works; no noise that hides signal.

## What this is

A data-mining + scoring tool that inventories bachelor's-level Medical Laboratory Technology / Medical Laboratory Science programmes, mines public evidence, and produces a sourced, filterable shortlist for a user-supplied profile.

**v1 scope: India only, maximum depth.** Global coverage is tracked in `docs/product-development-cycle/05-gaps-and-full-solution-backlog.md`. Do not expand scope silently.

## The goal (every decision serves it)

Produce **as much good data as possible and as little bad data as possible**.
Every phase, filter, guard and score exists to raise the ratio of good to bad
output. A filtered-out claim is not a success by itself: it is a question.

**Ask the right question.** "The system filtered out bad claims" only says the
guard worked. The next question is always: *why was that data bad in the first
place?* Trace it to one of two roots:

- **The source is bad** (wrong document, stale, ambiguous, garbage OCR, wrong
  entity) → find better source data: better domains, document kinds, inventory
  and admission sources.
- **The pipeline is bad** (bad parse, wrong page, mis-anchored span, unit parser
  too strict, prompt too loose) → fix the pipeline at the stage that produced it.

Never stop at "rejected, so it's fine". A rising rejection count is a signal to
investigate, and every rejection reason gets traced to source-or-pipeline.

**Compute is for processing, not for conserving.** Never exclude a document to
save compute. Chunking exists so large documents can be ingested, not so they can
be discarded accurately. A guard may quarantine a bad page or flag an anomaly; it
must not throw away the document. Spending compute on a document is the point of
having the compute.

**Commit and push as you go.** Every subagent that fixes anything must also
`git commit` and `git push` its branch. The cloud remote is the backup:
uncommitted work is work we can lose.

## Read in this order

1. `docs/product-development-cycle/04-phase-3-implementation-brief.md` — the build contract. Authoritative.
2. `docs/product-development-cycle/01..03-*.md` — why the product exists.
3. `docs/product-development-cycle/05-gaps-and-full-solution-backlog.md` — what is intentionally missing.
4. `config/` — the registry. If behaviour is not driven by config, it is probably wrong.
5. `docs/product-development-cycle/18-scrape-failures.md` — reading the scraping-failure log (what we lose to blocked/failed fetches).
6. `docs/product-development-cycle/14-deferred-items.md` — deferred/future items (e.g. the prompt-injection prevention pass, §E); consult when starting new work.
7. `docs/product-development-cycle/20-future-paid-web-services.md` — the paid-service OPPORTUNITY list (Firecrawl Cloud, Tavily, proxies, Alexandria, …): read it so you know what exists, but DO NOT implement any of it by default — invariant 10 keeps the code free/self-hosted; the implemented path is `19-free-web-data-stack.md`.

## Invariants (a PR that violates one is rejected)

1. **No user-specific logic.** No applicant's marks, budget, intake year, country, or family situation in code, defaults, seeds, or fixtures. Profiles are runtime input.
2. **Numbers are computed; prose is generated.** LLMs extract claims. They never emit scores.
3. **Every published number resolves to a span** — `claim → extraction → snapshot → URL + fetched_at + sha256`. Unresolvable ⇒ drop or mark `modelled`.
4. **Filters are binary; scores are weighted.** Closed registration, travel-required exams, unmet eligibility, unrecognised institutes are cutoffs, never penalties.
5. **`UNKNOWN` is a value**, never 0 and never 50. It propagates as an interval.
6. **Internships are not employment.** Enforced in schema and scoring.
7. **Registry-driven.** Countries, sources, weights, exams, fee rules ⇒ `config/*.yaml`.
8. **Append-only evidence, versioned scores.** Never mutate a claim; supersede it.
9. **Politeness beats throughput.** robots.txt is honoured, no auth/CAPTCHA bypass, per-registrable-domain rate limits, truthful UA with contact.
10. **No paid APIs in v1.** Open-source crawling only; model access goes through the provider-agnostic router.
11. **No fallbacks. Fail fast.** Automatic fallbacks are a forbidden path, not merely forbidden when silent. This includes library defaults (ONNX Runtime CPU EP, torch CPU, llama.cpp layer offload caps, Docling `device=auto`), broad exception swallowing, tier/model/engine downgrades, and degraded modes. Force the GPU everywhere model compute happens; when VRAM is short, batch smaller; when it still does not fit, fail. Any CPU path that remains must be an explicitly approved exception (pure-CPU utility work with no GPU implementation), listed in a census doc, never an automatic degradation. `UNKNOWN` is a value; a degraded device is an error. Rationale: slow code that uses fallbacks is worse than code that does not work, because nobody notices the slow path or fixes it while the fallback "works fine".
12. **One best way, no alternatives.** Every alternative we choose from is not a strategy. If we could not get something to work and kept a second option, that is foolery: we satisfied ourselves with a subpar outcome. When several options exist and one is clearly better for all cases, delete the others even if the code at hand is not fallback-shaped. Either we do it to our best ability or we stop and report that we could not do it right. This governs all decision-making in the code going forward.

## Layout

```
config/            countries, sources, weights, exams, models, cost rules
db/migrations/     plain SQL, numbered, forward-only
packages/pipeline/ Python 3.12 package `fmd` (+ tests beside modules)
apps/web/          Next.js app (TS, Tailwind, shadcn)
infra/             docker-compose, Dockerfiles
scripts/           seed, crawl, score, eval entrypoints
docs/              product-development-cycle/
```

Python: `uv` for env/deps, `ruff` for lint+format, `pytest` for tests, `pydantic` for all I/O boundaries.
TypeScript: `pnpm`, `eslint`, `prettier`, `zod` for runtime schemas.

## Common commands

```
make up          # postgres + pgvector + api + web
make migrate     # apply SQL migrations
fmd migrate --check  # compare code migrations with the DB (never applies)
make sync        # fetch origin and fast-forward main (never force)
make sync-check  # report local main vs origin/main
make seed        # load config registry into DB
make crawl       # run the frontier (respects budgets)
make extract     # snapshots -> extractions -> claims
make score       # claims -> scores + insights
make eval        # golden set, provenance coverage, drift
fmd pipeline run --dry-run --chain e2e --limit 5   # exact stage plan, executes nothing
fmd pipeline insights --run <run_id|log-dir> --json  # offline run analysis (doc 21)
make dev         # web app against local API
make test        # pytest + vitest, mock model provider, no network
```

`make test` must never hit the network or a real model. Use the `--mock` provider and committed fixtures.

## How to add a source

1. Add a `config/sources.yaml` entry: `id, name, base_url, kind, format, cadence_days, trust, adapter, enabled`.
2. Implement `SourceAdapter.fetch() -> Iterable[DocumentRef]` in `fmd/adapters/<family>.py`. No parsing in the fetch layer.
3. Add an extraction schema in `fmd/extract/schemas/<source>.py` with `value/unit/quote/char_start/char_end/confidence` on every field.
4. Add a fixture + a test asserting span resolution on the fixture.
5. Record `trust` honestly. Low-trust sources may inform `modelled` claims only.

## How to add a country (post-v1)

Read `05-gaps-…` §G1.6 first. Minimum: programme inventory source, regulator/recognition source, admissions calendar source, city CoL basket, currency, licensure gate, student-work rules. Country files are data, not branches.

## Data rules

- Claims: append-only; corrections insert + set `superseded_by`.
- Quotes are verbatim; spans must resolve in `extractions.text`.
- Rates require a denominator in the same claim's `qualifier_json`, or they are rejected.
- Money always carries `currency`, `period`, and `as_of`.
- Salaries: prefer median → Q1 → mean; mean-only cannot produce a point estimate.
- Every modelled value carries method + confidence + interval.

## Testing expectations

- Pipeline unit tests per module; golden-set tests for extraction on committed fixtures.
- `provenance_coverage` must stay at 100%: any published number whose span does not resolve is a failing test, not a warning.
- Score changes require a version bump (`scorer_version` / `weights_version`) and an eval report diff.

## Documentation expectations

- Prompt changes: bump `prompt_version`, keep the old file.
- Schema changes: new migration, never edit an applied one.
- Any deviation from the brief: note it in `05-gaps-…` with a reason.

## Definition of done for any task

`make test` green, `make eval` provenance coverage 100%, docs updated, and no new user-specific assumptions. If a task cannot meet that, say so instead of shipping it.
