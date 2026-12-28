# 22 — Gap-fill stage (UNKNOWN field closure)

Status: implemented. Stage id `gapfill`, CLI `fmd gapfill`, registry
`config/gapfill.yaml`, migration `0020_gapfill_requests`.

## Why

Extraction is honest about what it could not find: an UNKNOWN field is stored as
an abstain outcome with a reason code, never as 0/50. Until this stage nothing
acted on those outcomes. Gap-fill asks the next question: *where is the missing
source?* It closes gaps by discovering the source, not by guessing a value.

## Contract

Input is the **latest extraction per snapshot** (`extractions.structure_json`),
joined with `documents`/`entities` context:

- non-`resolved` field outcomes whose kind is in
  `policy.gap_outcomes` (`abstained`, `unresolved`, `ambiguous` by default).
  `ambiguous` is a rejected claim whose span could not be pinned: the fact is
  in the document, so the gap can earn a focused re-extraction instead of
  ending in silence;
- a field that resolved in *any* window is not a gap;
- `policy.skip_reason_codes` drops outcomes that are not source gaps. The
  committed registry lists `not_requested` (the document kind cannot carry the
  field) and `not_in_source` (the document was read and the value is not in
  it): both are terminal for the held document. A gap with a terminal reason is
  also refused by the agent's re-extraction paths even when a stale request
  exists - re-reading the same document can only reproduce the same abstention -
  but it does not end the gap: the family search path stays open, so an
  operator who wants to search elsewhere can remove the code from the registry
  and gap-fill will still refuse only the re-extraction.

For each gap (bounded by `--limit` and `budgets.max_gaps_per_run`) the agent
loop runs at most `max_steps_per_gap` *effective* planner decisions **and** at
most `max_seconds_per_gap` seconds of wall time, whichever binds first (the
time budget is checked before every planner call and the remainder is shown to
the planner). The planner (the `gapfill` model profile, prompt
`fmd/gapfill/prompts/gapfill/v2.md`; v1 is kept) may:

- `search` a query (SearXNG, free/self-hosted),
- `fetch` one URL through the normal fetch ladder (robots, per-domain rate
  limits, browser tier only when a page blocks),
- `candidate` a URL it judges to carry the field,
- `reextract` the held document with a narrow question + page/section hint,
- `stop` with a reason.

Queries are anchored on the registry's programme label, the field's own words
and the institution (`QUERY ANCHOR` in the prompt): a generic "syllabus" query
returns other programmes' documents and is not a lead.

A repeated query/URL is recorded as a cheap **observation** (incident only) and
never consumes a step: the live ADTU run burned all 8 steps re-appending the
same candidate URL. The duplicate is rendered in the planner state as an
explicit hard negative ("you already tried X; do not repeat"). A rejection
that adds no new hard negative leaves the planner state unchanged, so the gap
ends with `planner_stalled` right there - no second planning round on the same
state (the drained run asked three identical times per stalled gap). Only a
newly recorded hard negative (an off-domain URL) earns one more call;
`budgets.max_consecutive_duplicates_per_gap` still bounds that recovery path,
and `budgets.max_observations_per_gap` bounds the whole observation budget.

A search that returns zero results is an explicit outcome, never an invisible
step: its incident step carries `reason: no_results`, the summary counts it as
`empty_searches`, and the planner sees a dedicated hard negative ("your search
X returned ZERO results - reformulate it from the QUERY ANCHOR or try another
source; never repeat it"). If the planner still repeats that query, the agent
does not re-send it and does not end the gap on one empty search: it issues the
next anchored variant itself - the QUERY ANCHOR, then the anchor restricted to
the institution's registrable domain (`site:<domain>`) - each variant at most
once. When the ladder is spent the gap stops (`planner_stalled`) instead of
looping on one query. A repeated query that *did* return results keeps the
strict behaviour above (immediate stall).

A stall that produced no durable output is parked in
`gapfill_gap_cooldowns` (migration 0027) instead of being re-planned next
cycle: the drained run re-planned the same 15 gaps on every cycle and spent 136
LLM calls (69% of the run) with zero output. The pair is excluded while its
exponential backoff has not elapsed and stays excluded once
`budgets.stalled_max_attempts` is spent; a due pair below the bound is
collected again. A stall that appended a frontier URL (or queued a request) did
real work and is never parked: its lead must stay chaseable. The summary counts
parked stalls as `stalled_cooled`.

The same ledger parks a re-extraction attempt that produced no value
(`reason=reextract_no_output`): the request stays `consumed` with one bounded
attempt left, and the only requeue path is gap-fill planning the same gap
again - a whole agent loop per cycle for no output (drained13ad planned the
same 7 gaps twice with 0 searches each). The extractor records the attempt, so
the pair waits out the backoff and the retry, when it comes, is gap-fill work
again rather than a tight loop. The extract summary counts it as
`gapfill_retry_cooled`; at the attempt bound the consume settles the request
`failed`/`field_exhausted` instead (terminal).

Gap collection also excludes pairs that already have a `gapfill_requests` row
that is `pending` (the work is queued; re-planning can only return the same row
while spending a whole agent loop) or terminal (`failed`, or `consumed` at the
attempt bound).

A fetched PDF is read through the existing T0 text layer (`pdftext`, the
approved CPU utility) so the planner can read it like any other page. A PDF
whose bytes cannot be read (no text layer, pdftext unavailable, unsupported
type) is recorded as **unreadable** and that URL is forbidden for the rest of
the gap: the live run retried one Information Bulletin PDF seven times. The
URL can still be queued as a frontier candidate - OCR is the acquire stage's
job.

Re-extraction targets only the document the gap came from. If the planner names
a different held document, or asks for a re-extraction after fetching a newly
discovered page, the URL is queued on the frontier instead and no request is
written for an unrelated snapshot: the live NAAC gap fetched the NAAC page and
then asked to re-extract the origin meeting-minutes snapshot. The batched
extractor (`extract --batched`) consumes pending `gapfill_requests` through the
same `Extractor` path as the non-batched stage, including a run whose document
queue is empty (a request targets an already-extracted snapshot), so one chain
closes the loop.

Before the loop, a deterministic pre-check prefers a focused re-extraction when
the held document can answer: the document family's schema declares the field
and the field's own words appear in its text. This path needs no model call and
emits the `gapfill_requests` row the live run never produced.

Every decision, query, URL, HTTP status, tier, bounded page-text slice and model
output is recorded per gap as an incident:
`<run_dir>/gapfill/incidents/<gap_id>.json`, plus `summary.json`.

`summary.json` is **cumulative for the run**, not per cycle: a drain repeats the
chain in the same run dir, and each cycle merges into the file instead of
overwriting it (counters and stop reasons summed, outcomes/failures appended,
`cycles` + `cycle_counts` kept; the last drained run's only doing gap was
invisible because the next cycle wrote zeros). The request-queue census
(`request_queue`, keyed `<status>` or `<status>:<failure_reason>`) is the latest
snapshot, and failed requests are also counted by reason
(`reextract_failures_by_reason`). A dry run never replaces a real run's
accumulated summary.

## Search endpoint resolution

`config/sources.yaml` names the compose hostname (`http://searxng:8080`), which
does not resolve on the host. Resolution is first-hit-wins: `SEARXNG_URL` (an
operator export always wins), then the registry URL when its host resolves, then
the compose-published localhost port (`http://127.0.0.1:${SEARXNG_PORT:-8888}`).
The chosen URL and its source are recorded in `summary.json` under
`search_endpoint`. If no candidate resolves, the stage fails with a clear
message, unless `policy.on_unavailable: skip` (then each gap records the skip).

## The only two outputs (never a value)

1. **Frontier append** — a candidate URL we do not hold is enqueued on
   `crawl_frontier` with `policy.frontier_priority`. The normal crawl → acquire
   → extract path then decides what the document says.
2. **Targeted re-extraction request** — a candidate URL we already hold (a
   document with stored bytes for the institution) writes a
   `gapfill_requests` row: question + page/section hint + field/predicate. The
   extract stage consumes pending requests first and calls the same
   `ExtractPipeline` with an `ExtractFocus`; the focus is appended to the user
   turn as *metadata* (never quotable), validation/span resolution/claim
   persistence are unchanged, and the resulting claims still resolve
   `claim → extraction → snapshot → URL + fetched_at + sha256`. Requests are
   grouped per snapshot: one focused call answers every pending field of a
   document, a field the held extraction already answered (resolved, or a
   terminal `not_in_source`/`not_requested`) is settled without a call, and a
   document that really needs a second look reuses its latest extraction row
   (never appends a duplicate copy) limited to the hinted window/page, with
   claims it already holds filtered out. The request is marked `consumed` with
   the extraction id, or `failed` with the reason. A consume that produced no
   value for the requested field at the attempt bound is settled `failed` with
   `field_exhausted` immediately, so the row is terminal before gap-fill can
   re-plan it; below the bound it stays `consumed` for the remaining attempt,
   and the pair is parked in the cooldown ledger so gap-fill does not re-plan
   it every cycle just to requeue that attempt.

There is no value field in `GapResult`/`ReextractionRequest` by construction.

A pair parked in `gapfill_gap_cooldowns` (a stalled plan, or a focused
re-read that produced no value) is excluded while backing off and forever
once its attempts are spent. When the backoff elapses below the bound the
pair is due: collection requeues it first (flagged `cooldown_due`, counted
as `cooldown_due_requeued` in the cumulative summary and as `due` in the
`cooldown_queue` census), exactly once per expiry — pending, failed and
exhausted exclusions still win. The bounds themselves are unchanged.

## Bounds and failure policy

All bounds are registry data (`config/gapfill.yaml`): gaps per run, steps,
seconds per gap, queries, fetches, text chars, frontier appends per gap. A
second bound,
`UNIQUE (snapshot_id, field)` on `gapfill_requests`, prevents a field from being
re-requested forever across runs: `attempts` counts every queueing and a
request re-queued `max_attempts_per_field` times without resolving is settled
terminally as `failed` with `failure_reason = field_exhausted` (never left
`consumed` forever). The settle happens at consume time (no value for the
field and attempts spent) and, as defence in depth, gap collection also
excludes a `consumed` row at the bound so a reader racing the settle cannot
re-plan it. The gap-fill summary reports such rows under `reextract_failed`,
separate from `reextract_requests` (queued) and `reextract_not_queued`. The
`--until-drained` probe counts a pending request only when its target snapshot
is not parked in extract retry/backoff and its document is not parked in
acquire retry/backoff: the drain could only refuse it, so the loop must not
stay alive while the cooldown runs out (the same two gates the extractable
queue applies). A missing parse is acquire's condition, so it is recorded on
the document's acquire row, never on the snapshot's extract row; requests that
the pre-routing code settled `failed` for it are re-opened by migration
`0031_gapfill_missing_parse_repair` (one honest attempt, like `0029` for the
retry ledger), because the parse may have been acquired since and a failed row
is never planned again.

A pending request that is only waiting for a retry clock is not dropped
silently: when the backoff is due within `budgets.retry_wait_s` the extract
drain waits for it (the server is started afterwards, not held idle) and runs
it in the same run; a later due time stays pending for the next run, and the
extractor records a `deferred` outcome naming the request ids, the reason and
the `due_at`.

If the planner or search backend is unavailable, `policy.on_unavailable`
decides: `fail` (default) marks the run failed and exits non-zero;
`skip` records the per-gap reason and continues. There is no silent fallback to
another backend or provider (invariant 11). Fetch/robots failures are recorded
steps, not run failures: the planner sees the status and decides.

## Tests

- `tests/test_gapfill_agent.py` (fakes): held document → re-extraction request
  (deterministic pre-check and planner `candidate`/`reextract`); new URL →
  frontier append; multiple candidates bounded; step/query/fetch budgets;
  repeated query/URL are observations that do not consume a step; observation
  bound; consecutive duplicates end in `planner_stalled` and appear as hard
  negatives in the planner state; an empty search is an explicit `no_results`
  outcome with a ZERO-results hard negative, the repeated query is never
  re-sent (the anchor, then anchor+`site:`, is issued instead), and the ladder
  is finite; PDF text through T0; an unreadable PDF is fetched once and
  forbidden after; re-extraction only for the origin document (another held URL
  or a newly fetched page is queued); out-of-domain refusal; blocked page
  recorded; bounded page slice; query anchor (programme + field + institution);
  terminal abstain reasons refuse every re-extraction path while the search
  path stays open; no value channel.
- `tests/test_gapfill_stage.py`: side effects + artifact contents, dry-run
  executes nothing, `fail`/`skip` policy, missing sink is a visible failure,
  the search endpoint is recorded in the summary, a stalled gap with no output
  is parked (and a stall with a frontier append is not), the summary accumulates
  across cycles (counts, stops, outcomes, `cycle_counts`) while a dry run never
  replaces it, the request census is recorded, failed requests are counted by
  reason, and an empty search is counted.
- `tests/test_gapfill_search.py`: endpoint resolution order (env → registry →
  compose localhost) and the no-endpoint case.
- `tests/test_gapfill_collect.py` / `test_gapfill_config.py`: outcome filtering,
  resolved-field exclusion, stable ids, registry validation, programme anchor.
- `tests/test_extract_focus.py`: focus is metadata after the delimited text, a
  focused rerun bypasses the resume skip, a fabricated quote is still rejected,
  the extractor consumes/fails requests, and a no-output consume parks the retry
  in the cooldown ledger (a value-producing or exhausted one does not) while a
  request whose target is parked at the acquire bound is settled, not pending.
- `tests/test_orchestrate_batched.py`: the batched extractor is wired to the
  gap-fill queue, consumes a pending request in a cycle, and drains requests
  when the document queue is empty.
- `tests/test_gapfill_db.py`: latest-extraction query, context/section data,
  idempotent request queue and settlement (including an exhausted request
  settling as failed/`field_exhausted`), the stage counting it as
  `reextract_failed`, pending/failed pairs excluded from collection while a
  normal gap stays, the bounded stall cooldown (due → collected, backoff →
  parked, bound → terminal), a no-output retry waiting out its cooldown and then
  settling terminal, the census reporting every status+reason, and the drain
  probe ignoring a pending request whose snapshot is backing off (Postgres).
