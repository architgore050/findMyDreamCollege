#!/usr/bin/env bash
# Model ablation harness: run the SAME golden set under two named model
# profiles and diff the two `fmd eval` reports metric by metric.
#
# Offline by default: the mock/replay provider answers from committed fixtures,
# so no model server, network or GPU is needed. A real model run is a separate
# operator action (start the serving endpoint first); this script never starts
# a server or touches a GPU job.
#
# See docs/product-development-cycle/08-eval-methodology.md ("Model ablation
# harness") for what a flat vs moving diff means (harness-limited vs
# model-limited fields) and config/ablation.yaml for the named profiles.
set -euo pipefail

ROOT=$(cd "$(dirname "$(realpath "$0")")/.." && pwd)
PIPELINE_DIR="$ROOT/packages/pipeline"
PYTHON=${PYTHON:-$PIPELINE_DIR/.venv/bin/python}
if [[ ! -x "$PYTHON" ]]; then PYTHON=$(command -v python3); fi

BASE= CANDIDATE= ROLE= CONFIG= OUT_DIR= GOLDEN="$ROOT/data/golden"
DRY_RUN=0 ALLOW_PROMPT_CHANGE=0
EXTRA=()

usage() {
  cat <<'EOF'
usage: scripts/model_ablation.sh --base PROFILE --candidate PROFILE [options] [-- fmd eval args...]

Runs `fmd eval --golden <dir>` twice, once per named profile from
config/ablation.yaml, then diffs the two JSON reports.

options:
  --base PROFILE          baseline profile name (required)
  --candidate PROFILE     candidate profile name (required)
  --role ROLE             extract|verify|nlp|embed (default: infer; must be unique)
  --golden DIR            golden set (default: <repo>/data/golden)
  --out-dir DIR           where base/candidate/diff JSON go
                          (default: /tmp/opencode/model-ablation/<utc-stamp>)
  --config FILE           ablation config (default: <config-dir>/ablation.yaml)
  --allow-prompt-change   permit base/candidate prompt_version to differ (confound)
  --dry-run               resolve + print the exact commands; run nothing
  -h, --help              this text

Everything after `--` is passed to BOTH `fmd eval` invocations, e.g.
  -- --verify-fixtures packages/pipeline/tests/fixtures/verify/<case> --fail-under 0.9

Exit status is non-zero when either eval exits non-zero (the reports are still
diffed) or when the diff cannot be computed.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE=${2:?--base needs a profile}; shift 2 ;;
    --candidate) CANDIDATE=${2:?--candidate needs a profile}; shift 2 ;;
    --role) ROLE=${2:?--role needs a value}; shift 2 ;;
    --golden) GOLDEN=${2:?--golden needs a directory}; shift 2 ;;
    --out-dir) OUT_DIR=${2:?--out-dir needs a directory}; shift 2 ;;
    --config) CONFIG=${2:?--config needs a file}; shift 2 ;;
    --allow-prompt-change) ALLOW_PROMPT_CHANGE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "model_ablation: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$BASE" || -z "$CANDIDATE" ]]; then
  echo "model_ablation: --base and --candidate are required" >&2
  usage >&2
  exit 2
fi
if [[ ! -d "$GOLDEN" ]]; then
  echo "model_ablation: golden directory not found: $GOLDEN" >&2
  exit 2
fi
if [[ -z "$OUT_DIR" ]]; then
  if [[ $DRY_RUN -eq 1 ]]; then
    OUT_DIR="/tmp/opencode/model-ablation/dry-run"
  else
    OUT_DIR="/tmp/opencode/model-ablation/$(date -u +%Y%m%dT%H%M%SZ)-$$"
  fi
fi

PLAN_ARGS=(eval-ablation resolve --base "$BASE" --candidate "$CANDIDATE" --format shell)
[[ -n "$ROLE" ]] && PLAN_ARGS+=(--role "$ROLE")
[[ -n "$CONFIG" ]] && PLAN_ARGS+=(--config "$CONFIG")
[[ $ALLOW_PROMPT_CHANGE -eq 1 ]] && PLAN_ARGS+=(--allow-prompt-change)

PLAN=$(cd "$PIPELINE_DIR" && "$PYTHON" -m fmd.cli "${PLAN_ARGS[@]}")
eval "$PLAN"

BASE_REPORT="$OUT_DIR/base-${ROLE}.json"
CANDIDATE_REPORT="$OUT_DIR/candidate-${ROLE}.json"
DIFF_REPORT="$OUT_DIR/diff-${ROLE}.json"

DIFF_ARGS=(eval-ablation diff
  --base "$BASE_REPORT" --candidate "$CANDIDATE_REPORT"
  --base-profile "$BASE" --candidate-profile "$CANDIDATE"
  --role "$ROLE" --report-out "$DIFF_REPORT")
[[ -n "$CONFIG" ]] && DIFF_ARGS+=(--config "$CONFIG")

run_eval() {
  local env_name=$1 report=$2
  local -n env_ref=$env_name
  ( cd "$PIPELINE_DIR" && env "${env_ref[@]}" "$PYTHON" -m fmd.cli eval \
      --golden "$GOLDEN" --report-out "$report" ${EXTRA[@]+"${EXTRA[@]}"} )
}

if [[ $DRY_RUN -eq 1 ]]; then
  echo "model ablation (dry run)"
  echo "  role: $ROLE ($MODEL_PROFILE)"
  echo "  base: $BASE_LABEL"
  echo "  candidate: $CANDIDATE_LABEL"
  echo "  golden: $GOLDEN"
  echo "  out dir: $OUT_DIR"
  echo "  would run: env ${BASE_ENV[*]} $PYTHON -m fmd.cli eval --golden $GOLDEN --report-out $BASE_REPORT ${EXTRA[*]:-}"
  echo "  would run: env ${CANDIDATE_ENV[*]} $PYTHON -m fmd.cli eval --golden $GOLDEN --report-out $CANDIDATE_REPORT ${EXTRA[*]:-}"
  echo "  would run: $PYTHON -m fmd.cli ${DIFF_ARGS[*]}"
  exit 0
fi

mkdir -p "$OUT_DIR"
BASE_RC=0 CANDIDATE_RC=0
run_eval BASE_ENV "$BASE_REPORT" || BASE_RC=$?
run_eval CANDIDATE_ENV "$CANDIDATE_REPORT" || CANDIDATE_RC=$?

for report in "$BASE_REPORT" "$CANDIDATE_REPORT"; do
  if [[ ! -f "$report" ]]; then
    echo "model_ablation: eval did not write $report (base rc=$BASE_RC candidate rc=$CANDIDATE_RC); cannot diff" >&2
    exit 1
  fi
done

( cd "$PIPELINE_DIR" && "$PYTHON" -m fmd.cli "${DIFF_ARGS[@]}" )

if [[ $BASE_RC -ne 0 || $CANDIDATE_RC -ne 0 ]]; then
  echo "model_ablation: eval exited non-zero (base=$BASE_RC candidate=$CANDIDATE_RC); reports were still diffed" >&2
  exit 1
fi
echo "model ablation: reports $BASE_REPORT $CANDIDATE_REPORT diff $DIFF_REPORT"
