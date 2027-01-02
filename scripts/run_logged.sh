#!/usr/bin/env bash
# Visible long-command runner.
#
# Usage:
#   scripts/run_logged.sh /tmp/opencode/<task>/run.log <command> [args...]
#
# Records START + exact command + PID, a ps HEARTBEAT every 30s (override with
# RUN_LOGGED_HEARTBEAT_S), and END + exit code. A sibling <log>.status file is
# machine-readable. Command stdout/stderr goes to the log; this wrapper prints
# only START/END so harness output stays quiet.
set -uo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <log-path> <command> [args...]" >&2
  exit 2
fi

LOG=$1
shift
printf -v CMD_DISPLAY '%q ' "$@"
HEARTBEAT_S=${RUN_LOGGED_HEARTBEAT_S:-30}
case "$HEARTBEAT_S" in
  ''|*[!0-9]*) echo "RUN_LOGGED_HEARTBEAT_S must be a positive integer" >&2; exit 2 ;;
esac
if [ "$HEARTBEAT_S" -lt 1 ]; then
  echo "RUN_LOGGED_HEARTBEAT_S must be >= 1" >&2
  exit 2
fi

mkdir -p "$(dirname "$LOG")"
STATUS="${LOG}.status"
now() { date -u +%FT%TZ; }

# Resident set of the child in MiB, for the 30s HEARTBEAT (long-run protocol).
# /proc is preferred (exact VmRSS); ps rss (KiB) is the portable fallback.
# If neither yields a number, report UNKNOWN - never a fabricated 0.
PROC_ROOT=${RUN_LOGGED_PROC_ROOT:-/proc}
rss_mib() {
  local pid=$1 kb=""
  if [ -r "$PROC_ROOT/$pid/status" ]; then
    kb=$(awk '/^VmRSS:/ {print $2; exit}' "$PROC_ROOT/$pid/status" 2>/dev/null)
  fi
  if [[ ! "$kb" =~ ^[0-9]+$ ]]; then
    kb=$(ps -o rss= -p "$pid" 2>/dev/null | head -1)
    kb=${kb//[[:space:]]/}
  fi
  if [[ "$kb" =~ ^[0-9]+$ ]]; then
    echo $((kb / 1024))
  else
    echo UNKNOWN
  fi
}

{
  echo "[$(now)] START $CMD_DISPLAY"
  echo "[$(now)] WRAPPER_PID=$$"
} >>"$LOG"
printf 'RUNNING %s\n' "$CMD_DISPLAY" >"$STATUS"
echo "START $CMD_DISPLAY"
echo "log: $LOG"

"$@" >>"$LOG" 2>&1 &
CHILD_PID=$!
{
  echo "[$(now)] CHILD_PID=$CHILD_PID"
  echo "[$(now)] CMD $CMD_DISPLAY"
} >>"$LOG"

cleanup() {
  if kill -0 "$CHILD_PID" 2>/dev/null; then
    echo "[$(now)] WRAPPER_INTERRUPTED sending TERM to $CHILD_PID" >>"$LOG"
    kill -TERM "$CHILD_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

# Observability extras (FMD-CLOUD-030): the HEARTBEAT answers "what is the
# bottleneck?" while a long run is still going. Lines are appended only when
# the tool exists — the START/END/.status contract is untouched.
gpu_line() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  nvidia-smi \
    --query-gpu=utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader,nounits 2>/dev/null | head -1
}

# AGENTS.md long-run protocol: report free VRAM at END as well as in HEARTBEAT.
end_gpu_line() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local csv="" used="" total="" free=""
  csv=$(nvidia-smi --query-gpu=memory.used,memory.total \
    --format=csv,noheader,nounits 2>/dev/null | head -1) || return 0
  [ -n "$csv" ] || return 0
  IFS=',' read -r used total <<<"$csv"
  used=${used// /}
  total=${total// /}
  [[ "$used" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]] || return 0
  free=$((total - used))
  echo "  END GPU free_mib=$free mem_used_mib=$used mem_total_mib=$total"
}

while kill -0 "$CHILD_PID" 2>/dev/null; do
  sleep "$HEARTBEAT_S"
  if kill -0 "$CHILD_PID" 2>/dev/null; then
    {
      echo "[$(now)] HEARTBEAT rss_mib=$(rss_mib "$CHILD_PID")"
      ps -o pid,ppid,etime,%cpu,%mem,rss,stat,cmd -p "$CHILD_PID" | sed 's/^/  /'
      if gpu=$(gpu_line) && [ -n "$gpu" ]; then
        echo "  GPU util%,mem_used_mib,mem_total_mib,power_w: $gpu"
      fi
    } >>"$LOG"
  fi
done

wait "$CHILD_PID"
RC=$?
{
  echo "[$(now)] END rc=$RC $CMD_DISPLAY"
  end_gpu_line
} >>"$LOG"
printf 'DONE rc=%s\n' "$RC" >"$STATUS"
echo "END rc=$RC"
echo "log: $LOG"
exit "$RC"
