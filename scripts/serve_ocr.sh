#!/usr/bin/env bash
# Serve the OCR stage (T2) that `fmd.acquire.tiers` calls at
# $FMD_T2_URL/extract.
#
#   scripts/serve_ocr.sh vision-install  # create the vLLM venv if it is missing
#   scripts/serve_ocr.sh vision-start    # serve Qwen3-VL-8B on 0.0.0.0:8001
#   scripts/serve_ocr.sh vision-status   # pid + /v1/models + VRAM
#   scripts/serve_ocr.sh vision-stop
#
#   scripts/serve_ocr.sh build           # docker compose --profile ocr build ocr
#   scripts/serve_ocr.sh start           # up -d the OCR adapter (no polling)
#   scripts/serve_ocr.sh status          # container state + one /health curl
#   scripts/serve_ocr.sh logs
#   scripts/serve_ocr.sh stop            # stop + remove the adapter
#
#   scripts/serve_ocr.sh paddle-start    # paddle T2-backend adapter (vLLM VLM + Paddle layout)
#   scripts/serve_ocr.sh paddle-vision-start   # serve PaddleOCR-VL-1.8 on :8118
#   scripts/serve_ocr.sh paddle-vision-status
#   scripts/serve_ocr.sh paddle-vision-stop
#
# Two processes on purpose. The weights live in vLLM on the host (CUDA wheels
# with sm_120 kernels); the container is a thin HTTP adapter plus pdfium. Neither
# is a systemd unit: both are developer processes. Both HTTP OCR engines
# (Qwen3-VL and PaddleOCR-VL-1.8, selectable as backends.T2.backend) are
# served by vLLM on the GPU; there is no CPU engine path.
#
# The service is optional by design. When it is down or unhealthy, /health says
# `unavailable` with a reason and /extract answers 503, so T2 raises
# TierUnavailable: the document goes to the human queue and NO claims are
# produced from it (config/acquire.yaml, fmd/acquire/tiers.py::_fallback).
#
# Model ids and the served name come from config/acquire.yaml (backends.T2
# .service). No model path is hardcoded here.
#
# Environment (all optional):
#   FMD_MODEL_DIR       host weight root              (default /home/archit-gore/models)
#   FMD_VLLM_OCR_MODEL  override the local dir to serve
#   FMD_OCR_SERVED_NAME override the served name (must match the config)
#   FMD_OCR_VLLM_PORT   vLLM port                     (default 8001)
#   FMD_VLLM_GPU_MEM_UTIL                             (default 0.85)
#   FMD_OCR_MAX_MODEL_LEN context                     (default 8192)
#   FMD_T2_URL          URL the pipeline calls        (default http://localhost:8110)
#   FMD_T2_PORT         published adapter port        (default 8110)
#
# Weights are host data under $FMD_MODEL_DIR, never a Hub fetch at serve time and
# never a docker volume. Prefetch once with
#   scripts/fetch_model.sh Qwen/Qwen3-VL-8B-Instruct-FP8

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$REPO_ROOT/config/acquire.yaml"
COMPOSE=(docker compose -f "$REPO_ROOT/infra/docker-compose.yml")
SERVICE=ocr
PADDLE_SERVICE=ocr-paddle
URL="${FMD_T2_URL:-http://localhost:${FMD_T2_PORT:-8110}}"
VENV="${FMD_VLLM_VENV:-$HOME/.venvs/fmd-vllm}"
RUN_DIR="${FMD_RUN_DIR:-/tmp/opencode/fmd-serve}"

mkdir -p "$RUN_DIR"

# Read one key from backends.<tier>.service without a YAML parser: the registry
# is indented consistently and every key is unique inside its block.
config_value() {
  local tier="$1" key="$2"
  sed -n "/^  $tier:/,/^  T[0-9A-Za-z]*:/p" "$CONFIG" \
    | sed -n "s/^ *$key: *//p" | head -1
}

MODEL_DIR="${FMD_MODEL_DIR:-/home/archit-gore/models}"
GPU_UTIL="${FMD_VLLM_GPU_MEM_UTIL:-0.85}"
MAX_LEN="${FMD_OCR_MAX_MODEL_LEN:-8192}"

# Point the vLLM helpers at one OCR tier. The adapter config is the single
# source of model id and served name; only the port/pid/log differ per tier.
set_vision_tier() {
  local tier="$1" port="$2" slug="$3" hub
  VISION_TIER="$tier"
  PORT="$port"
  PID_FILE="$RUN_DIR/vllm-$slug.pid"
  LOG_FILE="$RUN_DIR/vllm-$slug.log"
  hub="$(config_value "$tier" hub_id)"
  if [ -n "${FMD_VLLM_OCR_MODEL:-}" ]; then
    MODEL="$FMD_VLLM_OCR_MODEL"
  else
    case "$hub" in
      /*) MODEL="$hub" ;;                 # explicit absolute path in config
      "") MODEL="" ;;
      *)  MODEL="$MODEL_DIR/$hub" ;;      # directory name under the host root
    esac
  fi
  SERVED="${FMD_OCR_SERVED_NAME:-$(config_value "$tier" served_name)}"
}

# PaddleOCR-VL as the T2 backend: no separate tier config exists, so its
# serving pair is env-overridable here (defaults = the former paddle block).
set_paddle_vision_tier() {
  VISION_TIER=paddle
  PORT="${FMD_OCR_PADDLE_VLLM_PORT:-8118}"
  PID_FILE="$RUN_DIR/vllm-ocr-paddle.pid"
  LOG_FILE="$RUN_DIR/vllm-ocr-paddle.log"
  MODEL="${FMD_VLLM_OCR_MODEL:-$MODEL_DIR/PaddleOCR-VL-1.8}"
  case "$MODEL" in
    /*) ;;
    *) MODEL="$MODEL_DIR/$MODEL" ;;
  esac
  SERVED="${FMD_OCR_SERVED_NAME:-PaddleOCR-VL-1.8-0.9B}"
}

set_vision_tier T2 "${FMD_OCR_VLLM_PORT:-8001}" ocr

# vLLM made per-request mm_processor_kwargs opt-in and rejects them with
# HTTP 400 unless the server is started with --trust-request-mm-kwargs
# ("Per-request mm_processor_kwargs are disabled by default"). PaddleOCR-VL
# sends image pixel bounds as mm kwargs, so the paddle server needs the flag.
# The flag is version-dependent (PaddleOCR documents 0.19; presence there is
# unverified) and an unknown flag makes `vllm serve` exit at startup: detect it
# from the CLI contract (--help=all) instead of assuming a version.
vllm_supports_trust_mm_kwargs() {
  "$VENV/bin/vllm" serve --help=all 2>&1 | grep -q -- '--trust-request-mm-kwargs'
}

cmd_vision_install() {
  if [ ! -x "$VENV/bin/vllm" ]; then
    FMD_VLLM_VENV="$VENV" "$REPO_ROOT/scripts/serve_local.sh" install
  fi
  "$VENV/bin/python" -c \
    "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
}

cmd_vision_start() {
  local prefetch
  case "$VISION_TIER" in
    paddle) prefetch="PaddlePaddle/PaddleOCR-VL-1.8" ;;
    *)   prefetch="Qwen/Qwen3-VL-8B-Instruct-FP8" ;;
  esac
  [ -n "$MODEL" ] || { echo "no hub_id in $CONFIG backends.$VISION_TIER.service" >&2; exit 1; }
  [ -x "$VENV/bin/vllm" ] || { echo "no vLLM in $VENV — run: $0 vision-install" >&2; exit 1; }
  if [ ! -d "$MODEL" ]; then
    echo "no vision weights at $MODEL" >&2
    echo "prefetch once: scripts/fetch_model.sh $prefetch" >&2
    exit 1
  fi
  if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "already running: pid $(cat "$PID_FILE")"; exit 0
  fi
  # FlashInfer JIT shells out to `ninja`; invoking $VENV/bin/vllm by absolute
  # path leaves the venv's bin off PATH and the server died with
  # FileNotFoundError: 'ninja'. Put the serving env first for the process tree.
  export PATH="$VENV/bin:$PATH"
  local -a trust_args=()
  if [ "$VISION_TIER" = paddle ]; then
    if vllm_supports_trust_mm_kwargs; then
      trust_args+=(--trust-request-mm-kwargs)
    else
      echo "vLLM in $VENV has no --trust-request-mm-kwargs." >&2
      echo "PaddleOCR-VL sends per-request mm_processor_kwargs (image pixel" >&2
      echo "bounds) and the server rejects them without it (HTTP 400)." >&2
      echo "Install a vLLM that supports the flag (0.33 verified) — no fallback." >&2
      exit 1
    fi
  fi
  echo "serving $MODEL as '$SERVED' on 0.0.0.0:$PORT (ctx $MAX_LEN)"
  echo "log: $LOG_FILE"
  setsid nohup "$VENV/bin/vllm" serve "$MODEL" \
    --served-model-name "$SERVED" \
    --host 0.0.0.0 --port "$PORT" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --limit-mm-per-prompt '{"image": 1}' \
    "${trust_args[@]}" \
    --trust-remote-code >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  echo "pid $(cat "$PID_FILE") written to $PID_FILE"
  echo "wait for: curl -s localhost:$PORT/v1/models"
}

cmd_vision_status() {
  if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "running: pid $(cat "$PID_FILE")"
  else
    echo "not running (no live pid in $PID_FILE)"
  fi
  curl -fsS "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | head -c 400 || echo "(no /v1/models yet)"
  echo
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
}

cmd_vision_stop() {
  if [ ! -f "$PID_FILE" ]; then echo "no pid file"; return 0; fi
  local pid; pid="$(cat "$PID_FILE")"
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
  echo "stopped"
}

case "${1:-status}" in
  vision-install) cmd_vision_install ;;
  vision-start)   cmd_vision_start ;;
  vision-status)  cmd_vision_status ;;
  vision-stop)    cmd_vision_stop ;;
  vision-logs)    tail -n "${2:-80}" "$LOG_FILE" ;;
  build)  "${COMPOSE[@]}" --profile ocr build "$SERVICE" ;;
  start)
    "${COMPOSE[@]}" --profile ocr up -d "$SERVICE"
    # One check, no polling: until vLLM answers, /health is `unavailable` with a
    # reason and that is the correct state, not something to wait out silently.
    curl -sS "$URL/health" || echo "(no response from $URL/health)"
    echo
    ;;
  status)
    "${COMPOSE[@]}" --profile ocr ps "$SERVICE" || true
    curl -sS "$URL/health" || echo "(no response from $URL/health)"
    echo
    ;;
  stop)
    "${COMPOSE[@]}" --profile ocr stop "$SERVICE"
    "${COMPOSE[@]}" --profile ocr rm -f "$SERVICE"
    ;;
  logs)   "${COMPOSE[@]}" --profile ocr logs --tail="${2:-100}" -f "$SERVICE" ;;
  paddle-start)
    "${COMPOSE[@]}" --profile ocr-paddle up -d "$PADDLE_SERVICE"
    curl -sS "http://localhost:${FMD_OCR_PADDLE_PORT:-8111}/health" || true
    echo
    ;;
  paddle-stop)
    "${COMPOSE[@]}" --profile ocr-paddle stop "$PADDLE_SERVICE"
    "${COMPOSE[@]}" --profile ocr-paddle rm -f "$PADDLE_SERVICE"
    ;;
  paddle-vision-start)
    set_paddle_vision_tier
    cmd_vision_start
    ;;
  paddle-vision-status)
    set_paddle_vision_tier
    cmd_vision_status
    ;;
  paddle-vision-stop)
    set_paddle_vision_tier
    cmd_vision_stop
    ;;
  paddle-vision-logs)
    set_paddle_vision_tier
    tail -n "${2:-80}" "$LOG_FILE"
    ;;
  *)
    echo "usage: $0 {vision-install|vision-start|vision-status|vision-stop|vision-logs|build|start|status|stop|logs|paddle-start|paddle-stop|paddle-vision-start|paddle-vision-status|paddle-vision-stop|paddle-vision-logs}" >&2
    exit 2
    ;;
esac
