# 21 — Pipeline orchestration and observability

**Status:** implemented on `v1/pipeline-platform` (2026-11-30). **Owner:** WS-O / platform.
**Companions:** `04-phase-3-implementation-brief.md` (build contract),
`11-inference-runbook.md` §6 (GPU phases and compute metrics),
`config/pipeline.yaml` (stage/chain registry), `fmd/obs/metrics.py` (resource probes).

## 1. Why

The ad-hoc `/tmp/opencode/e2e-autonomous/driver.sh` wrapped every stage in
`run_logged.sh`, but its log showed only 30-second heartbeats while the job sat
idle for **43 minutes in `uv sync`**. Users could not see real progress, the
stage list was a shell literal, and a child failure was reported by a shell
variable rather than a durable record. This document defines the in-repo
replacement: one command, a structured event log, a live view with real
numbers, and an offline analyser that names the failure mode explicitly.

No LLM is called by the orchestrator. It only starts our own CLI as a child,
reads that child's structured output, and samples resources using the
existing `fmd.obs.metrics` probes.

## 2. Commands

All commands run from `packages/pipeline` (or via `uv run fmd ...`).

```bash
# one stage
fmd pipeline run --stage crawl --limit 140

# arbitrary chain, any length and order (repeats are allowed and reported)
fmd pipeline run --chain crawl,plan,acquire,extract,verify,score --limit 100

# named chain from config/pipeline.yaml
fmd pipeline run --chain e2e --limit 100

# per-stage override (global 100, crawl only 7)
fmd pipeline run --chain e2e --limit 100 --stage-limit crawl=7

# exact plan, no subprocess, no writes
fmd pipeline run --dry-run --chain e2e --limit 5

# explicit run directory; CI/non-TTY (no ANSI live view)
fmd pipeline run --chain e2e --limit 5 --log-dir /tmp/my-run --no-live

# offline analysis
fmd pipeline insights --run <run_id|log_dir> [--json] [--md] \
    [--idle-threshold 60] [--fail-on failure] [--fail-on zero-work]
python ../../scripts/pipeline_insights.py <run_id|log_dir> --json

# gate matrix: exact dry-run plan assertions (offline, no stage is executed)
fmd pipeline gates --dry-run --chain e2e
fmd pipeline gates --dry-run --stage crawl
# targeted offline pytest node ids for a stage
fmd pipeline gates --pytest --chain e2e
# bounded real-work assertion over a run that was recorded by an operator
fmd pipeline gates --real-work <run_dir> --chain e2e
scripts/pipeline_gates.sh --chain e2e [--real-work <run_dir>]
```

`--stage` and `--chain` are mutually exclusive. `--limit N` applies to every
stage with `supports_limit: true` (a whole-table stage such as `programmes`
still runs completely); `--stage-limit stage=N` (repeatable) overrides it for
that stage. An explicit limit on a stage that does not support it is an error,
never a silently dropped flag. The default run directory is
`reports/pipeline-runs/<run_id>`; the live view is on when stderr is a TTY and
off with `--no-live`.

A stage is terminated with `SIGTERM`, then `SIGKILL` after `kill_grace_s`
(registry default 10 s), including its whole process group so an `uv`-spawned
server cannot be orphaned. The run fails fast: the first child failure stops
the chain, records the reason, and no stage is ever reported as successful
when its child exited nonzero or timed out.

## 3. Registry and environment policy

`config/pipeline.yaml` is data, not code. It defines stage id, argv template
(the `{python}`, `{limit}`, `{run_dir}` and `{repo_dir}` placeholders),
`supports_limit`, `timeout_s`, `categories`, the `count_key` naming the stage's
items-out count, named chains, the child `work_dir` (default
`packages/pipeline`, the package root `{python} -m fmd.cli` imports from), and
the child-environment policy. `{python}` is the interpreter running the
pipeline (`sys.executable`): a stage runs in the same environment as its
parent, so it never re-syncs or builds a second one. Stages are invoked with
`shell=False`, so no config string can inject a command.

The `gates:` block is the per-stage gate matrix: a dry-run limit, targeted
offline pytest node ids, and `real_work` (`count_key`, `min_count`, `limit`,
and optionally `offered_key` / `done_keys`). Every stage has a complete gate
entry; all numbers and test ids live in the registry. `fmd pipeline gates` is a
pure runner: `--dry-run` asserts plans without starting a stage, `--pytest`
runs only the configured node ids, and `--real-work` reads `events.ndjson`
through `analyse_run` and fails on UNKNOWN counts, out-of-bounds counts, failed
stages and zero work. Zero work is stage-aware: `crawl` reports
`zero_effective_work` (a drained frontier) as a warning in the detail and
judges its bounded `attempted` count, while every other stage fails when its own
`count_key` value is 0 and the registry minimum is positive (`min_count: 0`
declares that a stage may legitimately be empty: `plan` when every candidate is
terminal, parked or in backoff, `gapfill` when there is no UNKNOWN field, and
`verify` when extract already verified everything). A stage with an
`offered_key` is judged on offered versus done: when the offered count is a
measured 0 the stage was handed nothing (a drained queue), so the minimum is
waived; UNKNOWN still fails. `acquire` offers `selected` snapshots and declares
`done_keys: [parsed, refused, needs_review, failed]`: every selected snapshot
must be accounted for by one of them, so a documented refusal or T3 park is a
recorded outcome, not a lost document, and `min_count` applies to that done
total. `extract` offers the queue at cycle start (`queued`) and declares its
own outcome keys (`extracted`, `refused`, `t3`, `skipped`, `reused`,
`deferred`, `abstained`, `acquisition_failed`): a refused document with a
recorded reason is accounted for, while a queued document with no outcome at
all is a silent loss and fails. `ingest` offers `inventory_considered`, the
documents the run actually visited (the work budget stops the loop, so a capped
run never reports unvisited documents as losses), and declares `done_keys:
[inventory_documents, skipped_already_ingested, skipped_dedupe_alias,
inventory_not_applicable, skipped, rejected]`: a drained inventory (every
document already ingested, a dedupe alias or declared not-applicable) is a
terminal state, while a visited document with no recorded outcome fails.
`programmes` offers `claims`: an empty corpus materialises nothing, while
claims offered with no programme materialised is a silent no-op and fails.
A failed crawl (network abort, adapter crash) still fails the gate.

`fmd pipeline run` enforces the same `real_work` gates at the end of every
chain: a chain whose stages all exit 0 but whose recorded counts miss a
configured gate is a failed run - non-zero exit, `failure_reason` in the
manifest and `run.end`, a `run.gate_failed` event naming each stage and count.
With `--until-drained` or `--max-cycles` the chain repeats, so the gates are
judged once at the end of the drain loop on the aggregate of every cycle:
counts are summed, while each run's `limit` stays a per-run bound. A
mid-drain empty cycle is normal and never aborts the loop; an invocation whose
total misses a minimum fails naming the aggregate counts (and the verdict is
recorded under `real_work_gate` in the last cycle's manifest). `verify`'s
minimum is 0: verification runs inline in extract, so the stage only drains
leftover unverified claims and an empty verify is a legitimate outcome.
`score`'s gate counts `programmes`, the evaluated work, not `written`: a rerun
whose evidence and versions are unchanged evaluates every programme and skips
each as already scored (`written=0`, `skipped=N`), which is a correct no-op for
the database but not an empty run. It offers `selected`, every programme row the
scorer selected before its scope and review gates, and declares `done_keys:
[programmes, out_of_scope, needs_review, failed]`: a drained table selects
nothing and passes, a documented exclusion is an outcome, and an unaccounted
selected row fails. A run that selected programmes and evaluated none still
fails, and a failed score stage fails on its own `ok` flag.
A stage summary always emits its defined work counters, including an explicit
zero, so an omitted key can never be read as UNKNOWN. A real
run is an operator action, never part of `make test`.

The child environment is an allowlist. Operational names (`DATABASE_URL`,
provider selection flags, contact e-mail, RPS settings) are forwarded by name
only; their values are never written to an event, a manifest or a dry-run
plan. `env.set` entries are generic process settings; a `${NAME:-default}`
value is expanded from the parent environment, so an operator export still
wins while the variable is guaranteed to exist in the child (the llama.cpp
serving geometry `FMD_MAX_MODEL_LEN`/`FMD_PARALLEL_SLOTS` reaches every stage
that way). Every provider key and secret name is removed by explicit name
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AWS_*`, `FMD_API_LLM_*`, …) and by
pattern (`*_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_CREDENTIALS`, `AWS_*`,
`*_PROXY`). No paid API or key is required anywhere.

## 4. Event schema (NDJSON, append-only)

Layout of one run directory:

```
reports/pipeline-runs/<run_id>/
  manifest.json              # git SHA, config hash, argv, env allowlist, exit codes, failure reason
  events.ndjson              # one JSON object per line, flushed on every event
  raw/
    01-crawl.stdout.log      # verbatim child stdout
    01-crawl.stderr.log      # verbatim child stderr
    02-acquire.stdout.log
    ...
```

Every event carries `ts` (ISO-8601 UTC), `seq` (monotonic), `run_id` and
`event`. Stage events also carry `stage` and `index`.

| `event` | Additional fields |
|---|---|
| `run.start` | `git_sha`, `git_dirty`, `config_sha256`, `cli_argv`, `chain`, `limit`, `stage_limits`, `log_dir`, `env_allowlist`, `started_at`, `dry_run` |
| `stage.start` | `stage`, `index`, `total`, `argv`, `timeout_s`, `categories`, `limit`, `count_key`, `items_in`, `started_at` |
| `stage.progress` | `stage`, `source` (`json_counts`, `crawl_ref`, `adapter_progress`, `acquire_doc` or `acquire_started`), `counts`, `items_done`, `rate_per_s`, `elapsed_s`, `raw` |
| `resource.sample` | `stage`, `elapsed_s`, `gpu_util_pct`, `vram_used_mib`, `power_draw_w`, `cpu_percent`, `rss_mib` |
| `stage.end` | `stage`, `index`, `duration_s`, `counts`, `items_in`, `items_out`, `throughput_per_s`, `progress_events`, `returncode` |
| `stage.failed` | as `stage.end`, plus `reason`, `detail`, `tail`, `signal` |
| `run.end` | `status`, `exit_code`, `duration_s`, `failure_reason` |

Progress is **parsed from our own CLI**, never fabricated: a sorted JSON
summary line (`{"counts":...}`, as printed by `RunSummary.as_json()`) supplies
absolute counts; each `[acquire] doc=...` line is one real document observed;
the crawl emits one cumulative `{"counts":...,"source":"crawl_ref"}` line per
planned and per drained ref (including the derived `effective` count). The
final summary line always takes precedence over streamed ref lines. A value
that never appeared is `null` (UNKNOWN), never zero. `RunSummary.effective` is
stage-aware: `crawl` sums only the distinct pages that preserve usable evidence
(`stored` for a new snapshot, `not_modified` for a conditional revalidation;
`fetched`, `deduped`, `rejected` (404/410), failures and bookkeeping are not
work — `fmd/orchestrate/ledger.py:38`), every other stage sums its own work
counter (`extracted`, `verified`, `programmes`, …), and a stage with no
definition is UNKNOWN (`null`), never a fabricated 0; `zero_effective_work` is
true only when
that stage's counters prove it produced nothing. Failure taxonomy:
`child_nonzero`, `timeout`, `vram_oom`, `validation`, `network`. `network` is
reserved for a genuine multi-host outage: the crawl's outage breaker only raises
`network_unavailable` when transport failures span ≥2 distinct registrable
domains (`config/acquire.yaml` `web_politeness.fetch.outage`) *and* the
connectivity probe to a known-good endpoint fails too, so a single slow host (or
several dead hosts on a working link) no longer surfaces as a `network` stage
failure (see `13-network-robustness.md` §2).

Acquisition never silently downgrades a device (AGENTS.md invariant 11). When
the T2 OCR device is requested as `cuda` but onnxruntime has no
`CUDAExecutionProvider` (or the card is unmeasurably/insufficiently free), the
backend raises `acquisition_failed:cuda_unavailable_*` instead of converting on
CPU; the acquire child exits non-zero and the run halts. An explicitly
configured `cpu` device is rejected by name. The requested device is not
evidence: after the ONNX Runtime sessions are built, their recorded per-node EP
assignment is verified. Any node outside the CUDA EP is a named failure, except
the shape-metadata ops ONNX Runtime itself places on the CPU EP (approved in the
CPU-exceptions census and counted in the report); `engine_meta.execution` records
the actual providers, node assignment and device. The acquire stage also
emits a `[acquire] doc=... status=started` line before conversion; it signals
activity only (never an output count) so a single slow PDF is visible as work,
not an idle gap.

Long network fetches are not a black box: an adapter that declares a
`progress_sink` (currently `institution_site`) emits cumulative integer-only
`{"counts":...,"source":"adapter_progress","event":"adapter","stage":"crawl"}`
lines from inside its crawl loop — one domain attempted, one page before each
network call, one per discovered ref and one per failure. The live view therefore
shows real work *inside* a network call rather than waiting for the stage's
first ref line. The counters are plain integers (`adapter.domains`,
`adapter.pages`, `adapter.refs`, `adapter.failures`); URLs, anchor text, headers
and ladder error strings are never emitted. Adapter lines are folded as
cumulative progress and `items_done` falls back to the largest counter when the
stage's `planned` count is absent; the `crawl_ref` ledger and the final summary
still win. Adapters that do not declare `progress_sink` are unchanged.

## 5. Live view

`LiveView` tails `events.ndjson` from the last byte and renders on every real
event. Each snapshot shows run id/status/elapsed/chain, current stage with its
index/total, elapsed, **real** items-done and rate, the last progress line,
failure count, idle threshold, and the latest CPU/GPU/VRAM sample, followed by
a one-line result for each completed stage. It uses only the standard library;
ANSI clear-screen is used only when the output stream is a TTY, otherwise the
lines are plain and greppable. A resource heartbeat is never shown as the only
information — if no progress has arrived the view says
`awaiting first progress event`.

## 6. Insights algorithm

`fmd pipeline insights` reads the recorded events and computes all numbers;
the prose is templated from those numbers. No network, GPU or model access.

* **Stages** — one record per `stage.start`, folded with its `stage.end` /
  `stage.failed`: duration, exit code, items in/out, counts, progress-event
  count, and `throughput = items_out / duration` (UNKNOWN if either is absent).
* **Bottleneck** — the stage with the largest recorded duration, with its
  share of total run duration and its throughput.
* **Idle gaps** — for each stage, activity points are
  `[0, elapsed_s of each progress event, duration_s]`; any consecutive gap
  greater than `--idle-threshold` (default 60 s) is reported with stage,
  from/to time and gap seconds. A gap that begins at an in-flight
  `status=started` acquire line is a document still converting, not an idle
  host, so it is not reported. This is the exact `uv sync` failure mode.
  `idle.fraction_of_run` is total gap seconds divided by run duration.
* **Resources** — from `resource.sample`: GPU/CPU idle fraction is the share
  of samples below 5 % utilisation, computed only over samples that carry a
  value (UNKNOWN when none do). GPU samples are bucketed by the stage recorded
  at `stage.start` (`categories` from `config/pipeline.yaml`) and counted only
  for stages declared `gpu`. A network/DB stage's zero GPU counter cannot
  create a false GPU-idle recommendation; samples with no recorded category
  are reported as UNKNOWN (`gpu_unknown_category_samples`), never as 0 %.
* **Restarts** — repeated stage ids in the run's chain (`len - len(set)`).
* **Failures** — count, by reason, and the failed stages.
* **Findings** — `failure`, `idle`, `timeout`, `bottleneck` (share ≥ 50 %) and
  `zero_work`. `zero_work` is stage-aware: `crawl` is a no-op when its recorded
  effective count is zero (every ref was already done or no URL was due); every
  other stage is a no-op when its own `count_key` items-out is 0 (a missing
  items-out is UNKNOWN, never zero). This keeps a non-crawl stage that recorded
  `parsed`/`extracted`/… > 0 from being reported as a false zero. A drained
  crawl is a finding, not a stage failure: the crawl summary records a
  `zero_work` warning and exits 0 so the chain continues to the stages that
  still have work. Source-plan abstentions (`robots_disallow`, `unreachable`,
  `form_replay_unverified`, `no_domain`, `no_snapshot`, a registry-marked
  `abstained`) are recorded outcomes with their reason, counted as
  `plan.abstained.<reason>` and summarised in a `plan_abstained` warning: a
  zero-effective crawl made only of them stays ok. A hard crawl failure
  (network abort, adapter crash, invalid config, contract violation) still
  exits non-zero; durable enqueued refs, not the warning, decide whether the
  `--until-drained` loop continues. The command
  exits 0 unless a requested `--fail-on` name is present; `--fail-on zero-work`
  catches a green no-op run.
* **Recommendations** — prioritised P1 (child failure, idle gaps), P2
  (bottleneck, GPU idle), P3 (restarts), or a single OK line when there is
  nothing actionable.

The golden fixture `tests/fixtures/pipeline_run/events.ndjson` asserts exact
computed values: 2 idle gaps totalling 387 s (worst 298 s in `acquire`),
bottleneck `acquire` at 300 s / 75 % of a 400 s run, GPU idle 0.5, one
restart, one `vram_oom` failure.

## 7. Migration from the `/tmp` driver

| Old (`/tmp/opencode/e2e-autonomous/driver.sh`) | New |
|---|---|
| Stage list as shell lines | `config/pipeline.yaml` registry, any chain/order |
| `run_logged.sh` 30 s heartbeats only | NDJSON events + real progress counts + live view |
| `uv sync` stall invisible for 43 min | `idle` gap finding and P1 recommendation |
| `BLOCKED_STAGE` shell variable | durable `stage.failed` + manifest `failure_reason` |
| Secrets `unset` in a shell here-doc | allowlisted child env, sanitized by name and pattern |
| Ad-hoc summary `grep` | `fmd pipeline insights [--json] [--md] [--fail-on …]` |
| Logs under `/tmp`, lost on reboot | `reports/pipeline-runs/<run_id>/` in the checkout |

The old driver is **not** invoked or required. This platform starts the same
stage argv from config and needs no external script, no GPU job of its own and
no model server of its own. A real end-to-end run remains an operator action;
CI and gates only exercise the fake subprocess runner and the golden fixture.

## 8. Invariants

No user-specific values in config or code; numbers computed from recorded
events; UNKNOWN propagates as `null`; no paid APIs or keys; append-only event
log and immutable manifest per run; no LLM call and no score emitted by the
orchestrator. Queue bookkeeping (`already_done`, `no_due`) is never counted as
work; a zero-work run is a finding, not success (judged on `effective` for
`crawl`, on the stage's own `count_key` items-out for every other stage). A
drained crawl records the warning and exits 0; a hard failure still exits
non-zero. Gate
thresholds are registry data, gate checks execute no stage in dry-run mode, and `make test`
stays offline. A deviation from the brief is recorded in doc 05.

## 9. Scrape-yield counters in a run summary

`config/acquire.yaml:web_politeness.fetch` is the single source of fetch
timeouts, retry budgets and frontier cooldowns after the 2026-11-30 yield
fixes. The crawl stage publishes these extra integer counters (still counted as
planning bookkeeping, **not** effective work):

* `stale_skipped` — adapter refs dropped by
  `config/sources.yaml:url_reject_patterns` before a frontier row exists;
* `timeout_deferred` — timed-out refs actually requeued with the registry
  `timeout_requeue_s` cooldown instead of the default 60 s exponential retry;
* `parked_timeout` — timed-out refs that hit `max_attempts` and were parked for
  `failed_recheck_days`. They are off the queue, so counting them as
  `timeout_deferred` claimed a retry that will not happen;
* `blocked_by_robots` / `unreachable_disallow` — an explicit robots `Disallow`
  versus a robots.txt that could not be obtained (DNS/TLS/timeout). The source
  outcome carries `robots_blocked` / `robots_unreachable` and
  `metadata.robots` records the robots cache's per-URL counts plus the blocked
  and unreachable domains. An unreachable robots.txt is a loss to retry, not a
  policy answer.

`--limit N` bounds **attempts**, not discovery (2026-12-15): every ref an
adapter offers is enqueued into the frontier, bounded only by the adapter's own
caps/cursors (institution `pages_per_cycle`/per-domain caps, a payload's row
count for an inventory API). Discovery used to be
truncated to the per-cycle budget, so a cycle could stop with thousands of
already-discovered refs never persisted - they died with the process and the
`--until-drained` probe saw an empty frontier. Terminal rows (`done`,
404-expired, or `failed` in their recheck cooldown) are still upserted and
reported as `already_done`/`already_failed`; the idempotent upsert keeps their
state and recheck stamp. Failed and 404-expired rows are revived before
planning once their recheck stamp passes, capped by `revive_max_per_run` so
retries cannot starve new work.

Because discovery is unbounded, a fixed small `--limit` can never drain a
frontier that discovery keeps filling (drained13ad: 2354-2605 refs enqueued per
cycle against 50 attempted, +4016 queued rows in 2.5 h). In `--until-drained`
mode the crawl attempt budget is therefore derived from the queue each cycle:
`drain_crawl_budget` is the due frontier backlog (`probe_drain`, the same due
query the crawl drain selects from), so a cycle consumes the queue instead of
growing it. `--limit` keeps bounding every other stage and an explicit
`--stage-limit crawl=N` is still the operator override. The budget bounds
attempts only; robots and the per-domain rate limits still bound how fast each
domain is fetched. The summary's `metadata.drain` records `budget`,
`queued_at_start`, `due_at_start`, `attempted`, `done_at_start`, `done_after`
and the per-source attempted/deferred maps, so the derivation is auditable per
cycle; the aggregate real-work gate judges `attempted` against the budget the
run was actually planned with.

Because enqueue is unbounded, source fairness moved to claim time:
`list_due` ranks each source's rows by priority/due time/URL and then rotates
one source per turn (`config/sources.yaml:crawl.claim_min_share` rows per
turn). Every source with due work gets a turn before any source gets a second
turn, and a source that runs out releases its turns to the others - the
max-min fair allocation, computed online over the frontier instead of over the
plan. The drain summary records `budget`, `queued_at_start`, `due_at_start`,
`attempted`, `done_at_start`, `done_after`,
`metadata.drain.attempted_by_source` and `metadata.drain.deferred_by_source`
(the due backlog the next cycle will attempt), so budget vs enqueued vs
attempted vs deferred is readable per source and per cycle. The crawl
real-work gate bounds `attempted` (discovery is unbounded by design), judged
against the budget the run was planned with.
When terminal refs are at least `saturation_threshold` of the refs seen, the
summary records `metadata.saturated: true` with the ratio and a warning is
logged: a mostly-replayed run is visible and cannot be mistaken for a scale
test (it is still not a failure).

A 404/410 is a terminal `expire()` outcome: the frontier row becomes `done`
with a future `next_allowed_at` (and an `expired_at` marker, migration 0018)
and no yield credit, so a later plan reports it as `already_done` rather than
fresh work; once the stamp passes, `revive_due` returns it to the queue. These
counters are inspectable in the
stage summary JSON / `fmd pipeline insights`; no raw URL or page content enters
the event stream. See doc 18 for the failure taxonomy and the documented
limitations.

The institution-domain queue applies the same honesty to whole domains
(migration 0028). A turn that fails without reading a new page is recorded on
the queue row: a transient reason (robots disallow, unreachable, blocked,
timeout, 5xx) sets `retry_after` for `params.domain_retry_cooldown_hours` and
the domain is **not** admitted again before it elapses, with its BFS cursor
intact; 404/410 is terminal at once. After `params.max_domain_attempts` failed
turns the domain is parked as `skipped` with the reason and its enumeration
cursor is finalised as done. A partial walk that made progress is marked
`resume_pending` and is admitted **before** a fresh domain (the per-domain
`max_pages_per_domain` bounds it), so enumeration converges instead of being
starved by a constant stream of new domains. The crawl summary records
`institution_queue.domains` - per admitted domain its outcome, pages walked,
refs found and failures by reason - plus `zero_ref` (domains that yielded
nothing), `cooled`, `skipped` and `failure_reasons`; a domain that produces no
evidence is therefore a visible row, not a silent "4 domains admitted".

## 8. Detached long jobs (`scripts/job.sh`)

A background job tied to an agent session is SIGTERM'd (`rc=143`) when the
session goes away, and a killed job never delivers a completion notification -
"it is still running" becomes an assumption. `scripts/job.sh` starts a job in
its own session (`setsid`), records `cmd/started/pid/stdout.log/stderr.log`,
and writes a `status` file atomically on exit (including TERM/INT), so the real
state is always queryable:

```
scripts/job.sh start <name> -- <command...>
scripts/job.sh status <name>     # RUNNING | DONE rc=N | LOST
scripts/job.sh wait <name> [timeout_s]
scripts/job.sh tail <name> [lines]
scripts/job.sh list
scripts/job.sh stop <name>
```

A missing status file with a dead pid is reported as `LOST`, never as running.
Always query `status` before claiming a job is alive; never infer it from
having started one.
