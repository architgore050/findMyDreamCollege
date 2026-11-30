#!/usr/bin/env bash
# Gate-matrix wrapper (docs 21). The dry-run assertion is offline and bounded;
# it never executes a stage. A real-work assertion is only made against a
# recorded run directory supplied by the operator, so `make test` stays offline.
set -euo pipefail

ROOT=$(cd "$(dirname "$(realpath "$0")")/.." && pwd)
LOG_ROOT=${FMD_GATES_LOG_ROOT:-/tmp/opencode/pipeline-gates}
LIMIT=${FMD_GATES_LIMIT:-5}
MODE_FLAG=--chain
SELECTOR=e2e
RUN_DIR=

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage|--chain) MODE_FLAG=$1; SELECTOR=${2:?missing selector}; shift 2 ;;
    --real-work) RUN_DIR=${2:?missing run directory}; shift 2 ;;
    *) echo "usage: $0 [--stage ID|--chain IDS] [--real-work RUN_DIR]" >&2; exit 2 ;;
  esac
done

PYTHON=${PYTHON:-$ROOT/packages/pipeline/.venv/bin/python}
if [[ ! -x "$PYTHON" ]]; then PYTHON=$(command -v python3); fi
export PYTHONPATH="$ROOT/packages/pipeline${PYTHONPATH:+:$PYTHONPATH}"

# 1. Offline, bounded plan assertion (no stage subprocess, no network).
"$ROOT/scripts/run_logged.sh" "$LOG_ROOT/dry-run.log" \
  "$PYTHON" -m fmd.cli pipeline gates "$MODE_FLAG" "$SELECTOR" --dry-run

# 2. Optional real run + assertion over what was actually recorded. This is an
#    operator action (network/DB/GPU); the wrapper itself starts no server.
if [[ -n "$RUN_DIR" ]]; then
  "$ROOT/scripts/run_logged.sh" "$LOG_ROOT/real-run.log" \
    "$PYTHON" -m fmd.cli pipeline run "$MODE_FLAG" "$SELECTOR" \
    --limit "$LIMIT" --no-live --log-dir "$RUN_DIR"
  "$ROOT/scripts/run_logged.sh" "$LOG_ROOT/real-work.log" \
    "$PYTHON" -m fmd.cli pipeline gates "$MODE_FLAG" "$SELECTOR" --real-work "$RUN_DIR"
fi

echo "pipeline gates: dry-run ok; real-work $([ -n "$RUN_DIR" ] && echo verified || echo skipped)"
