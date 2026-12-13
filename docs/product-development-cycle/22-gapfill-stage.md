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
  `policy.gap_outcomes` (`abstained`, `unresolved` by default);
- a field that resolved in *any* window is not a gap;
- `policy.skip_reason_codes` drops outcomes that are not source gaps
  (`not_requested` for a document kind that cannot carry the field).

For each gap (bounded by `--limit` and `budgets.max_gaps_per_run`) the agent
loop runs at most `max_steps_per_gap` planner decisions **and** at most
`max_seconds_per_gap` seconds of wall time, whichever binds first (the time
budget is checked before every planner call and the remainder is shown to the
planner). The planner (the
`gapfill` model profile, prompt `fmd/gapfill/prompts/gapfill/v1.md`) may:

- `search` a query (SearXNG, free/self-hosted),
- `fetch` one URL through the normal fetch ladder (robots, per-domain rate
  limits, browser tier only when a page blocks),
- `candidate` a URL it judges to carry the field,
- `stop` with a reason.

Every decision, query, URL, HTTP status, tier, bounded page-text slice and model
output is recorded per gap as an incident:
`<run_dir>/gapfill/incidents/<gap_id>.json`, plus `summary.json`.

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
   `claim → extraction → snapshot → URL + fetched_at + sha256`. The request is
   marked `consumed` with the extraction id, or `failed` with the reason.

There is no value field in `GapResult`/`ReextractionRequest` by construction.

## Bounds and failure policy

All bounds are registry data (`config/gapfill.yaml`): gaps per run, steps,
seconds per gap, queries, fetches, text chars, frontier appends per gap. A
second bound,
`UNIQUE (snapshot_id, field)` on `gapfill_requests`, prevents a field from being
re-requested forever across runs.

If the planner or search backend is unavailable, `policy.on_unavailable`
decides: `fail` (default) marks the run failed and exits non-zero;
`skip` records the per-gap reason and continues. There is no silent fallback to
another backend or provider (invariant 11). Fetch/robots failures are recorded
steps, not run failures: the planner sees the status and decides.

## Tests

- `tests/test_gapfill_agent.py` (fakes): held document → re-extraction request;
  new URL → frontier append; multiple candidates bounded; step/query/fetch
  budgets; out-of-domain refusal; blocked page recorded; bounded page slice;
  no value channel.
- `tests/test_gapfill_stage.py`: side effects + artifact contents, dry-run
  executes nothing, `fail`/`skip` policy, missing sink is a visible failure.
- `tests/test_gapfill_collect.py` / `test_gapfill_config.py`: outcome filtering,
  resolved-field exclusion, stable ids, registry validation.
- `tests/test_extract_focus.py`: focus is metadata after the delimited text, a
  focused rerun bypasses the resume skip, a fabricated quote is still rejected,
  and the extractor consumes/fails requests.
- `tests/test_gapfill_db.py`: latest-extraction query, context/section data,
  idempotent request queue and settlement (Postgres).
