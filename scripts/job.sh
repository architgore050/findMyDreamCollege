#!/usr/bin/env bash
# job.sh - detached long-running job control for agents and operators.
#
# Why this exists: a background job tied to the opencode session is SIGTERM'd
# (rc=143) when the session goes away, and a killed job never delivers a
# completion notification - so "it is still running" quietly becomes an
# assumption. This wrapper starts a job in its OWN session (setsid), keeps its
# state in a durable directory, and always records the exit status (even on
# TERM/INT). The real state can then be queried at any time.
#
# Usage:
#   job.sh start <name> -- <command...>   detached run; prints the job dir
#   job.sh status <name>                  RUNNING | DONE rc=N | LOST | ...
#   job.sh wait <name> [timeout_s]        block until the job ends (0 = forever)
#   job.sh tail <name> [lines]            tail the job's stdout/stderr
#   job.sh list                          every job with its state
#   job.sh stop <name>                   TERM the job's whole process group
#
# Jobs live in ${FMD_JOB_DIR:-/tmp/opencode/jobs}/<name>/:
#   cmd  started  pid  stdout.log  stderr.log  launcher.log  status
# `status` is written atomically when the job ends: "DONE rc=<n> finished=<utc>".
# A missing status file with a dead pid is reported as LOST, never as running.

set -uo pipefail

JOB_ROOT=${FMD_JOB_DIR:-/tmp/opencode/jobs}

usage() { sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'; }

dir_of() { printf '%s/%s\n' "$JOB_ROOT" "$1"; }

require_name() {
  case ${1:-} in
    '' | */* | .*) echo "invalid job name: '${1:-}' (non-empty, no slashes)" >&2; exit 2 ;;
  esac
}

state_of() {
  local dir=$1 pid
  if [[ -f $dir/status ]]; then
    cat "$dir/status"
    return 0
  fi
  pid=$(cat "$dir/pid" 2>/dev/null || true)
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
    printf 'RUNNING pid=%s started=%s\n' "$pid" "$(cat "$dir/started" 2>/dev/null || echo '?')"
    return 0
  fi
  printf 'LOST pid=%s - no status file and the process is gone (see %s/stderr.log)\n' "${pid:-?}" "$dir"
  return 1
}

cmd_start() {
  local name=${1:-}
  shift || true
  [[ ${1:-} == -- ]] && shift
  require_name "$name"
  [[ $# -gt 0 ]] || { echo "start needs a command: job.sh start <name> -- <command...>" >&2; exit 2; }
  local dir old
  dir=$(dir_of "$name")
  old=$(cat "$dir/pid" 2>/dev/null || true)
  if [[ -n $old ]] && kill -0 "$old" 2>/dev/null; then
    echo "job '$name' is already running (pid $old)" >&2
    exit 1
  fi
  rm -rf "$dir"
  mkdir -p "$dir"
  printf '%q ' "$@" >"$dir/cmd"
  printf '\n' >>"$dir/cmd"
  date -u +%FT%TZ >"$dir/started"

  setsid nohup bash -c '
    dir=$1; shift
    printf "%s\n" "$$" > "$dir/pid"
    finish() {
      rc=$?
      printf "DONE rc=%s finished=%s\n" "$rc" "$(date -u +%FT%TZ)" > "$dir/status.tmp" \
        && mv "$dir/status.tmp" "$dir/status"
      exit "$rc"
    }
    trap finish EXIT
    trap "exit 143" TERM
    trap "exit 130" INT
    "$@" > "$dir/stdout.log" 2> "$dir/stderr.log"
  ' _ "$dir" "$@" >"$dir/launcher.log" 2>&1 </dev/null &

  local i
  for i in 1 2 3 4 5 6 7 8 9 10; do
    [[ -f $dir/pid ]] && break
    sleep 0.1
  done
  echo "started '$name' pid=$(cat "$dir/pid" 2>/dev/null || echo '?') dir=$dir"
}

cmd_status() {
  local name=${1:-} dir
  require_name "$name"
  dir=$(dir_of "$name")
  [[ -d $dir ]] || {
    echo "no such job: $name" >&2
    return 1
  }
  echo "job: $name"
  echo "cmd: $(cat "$dir/cmd" 2>/dev/null)"
  echo "started: $(cat "$dir/started" 2>/dev/null)"
  state_of "$dir"
}

cmd_wait() {
  local name=${1:-} timeout_s=${2:-0} dir pid
  require_name "$name"
  dir=$(dir_of "$name")
  [[ -d $dir ]] || {
    echo "no such job: $name" >&2
    return 1
  }
  pid=$(cat "$dir/pid" 2>/dev/null || true)
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
    if [[ $timeout_s != 0 ]]; then
      if ! timeout "$timeout_s" tail --pid="$pid" -f /dev/null; then
        echo "timeout after ${timeout_s}s"
        state_of "$dir"
        return 124
      fi
    else
      tail --pid="$pid" -f /dev/null
    fi
  fi
  state_of "$dir"
}

cmd_tail() {
  local name=${1:-} lines=${2:-50} dir
  require_name "$name"
  dir=$(dir_of "$name")
  [[ -d $dir ]] || {
    echo "no such job: $name" >&2
    return 1
  }
  tail -n "$lines" "$dir/stdout.log" "$dir/stderr.log" 2>/dev/null
}

cmd_list() {
  local d
  [[ -d $JOB_ROOT ]] || {
    echo "no jobs"
    return 0
  }
  for d in "$JOB_ROOT"/*; do
    [[ -d $d ]] || continue
    printf '%-24s %s\n' "$(basename "$d")" "$(state_of "$d")"
  done
}

cmd_stop() {
  local name=${1:-} dir pid
  require_name "$name"
  dir=$(dir_of "$name")
  pid=$(cat "$dir/pid" 2>/dev/null || true)
  [[ -n $pid ]] || {
    echo "job '$name' has no pid" >&2
    return 1
  }
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
    echo "sent TERM to job '$name' (pgid $pid)"
  else
    echo "job '$name' is not running"
  fi
}

case ${1:-} in
  start) shift; cmd_start "$@" ;;
  status) shift; cmd_status "${1:-}" ;;
  wait) shift; cmd_wait "${1:-}" "${2:-0}" ;;
  tail) shift; cmd_tail "${1:-}" "${2:-50}" ;;
  list) cmd_list ;;
  stop) shift; cmd_stop "${1:-}" ;;
  -h | --help | help | '') usage ;;
  *)
    echo "unknown command: $1" >&2
    usage
    exit 2
    ;;
esac
