#!/usr/bin/env bash
# Serve the bulk-extraction text model with llama.cpp `llama-server` (GGUF).
#
# Decision of record: docs/product-development-cycle/10-inference-and-model-selection.md
# ("Decision update — 2026-11-17 (locked: Gemma 4 26B-A4B / UD-IQ4_XS)") and
# 11-inference-runbook.md §2.7.
#
# Weights : unsloth/gemma-4-26B-A4B-it-GGUF, file
#           gemma-4-26B-A4B-it-UD-IQ4_XS.gguf (13,597,177,568 B = 12.66 GiB)
#           — the *raw* (non-QAT) model, chosen deliberately.
# Server  : llama.cpp, not vLLM. Gemma 4 MoE GGUFs have no vLLM GGUF path on
#           this host and llama.cpp is the only server that applies the chat
#           template and the constrained decoder the router needs.
# KV cache: 8-bit (q8_0/q8_0) + flash attention. Measured cost table lives in
#           docs/.../11-inference-runbook.md §2.7; the default below is the
#           measured safe context with >=1 GiB VRAM headroom. 64k q8 measured
#           15,052-15,150 MiB used of 16,303 MiB at -np 1 (1,153-1,251 MiB
#           free). nvidia-smi additionally reserves ~462 MiB on this driver,
#           so allocatable free is that minus ~462 MiB; the >=1 GiB rule and
#           every table in the runbook use memory.total - memory.used.
# Slots  : -np FMD_PARALLEL_SLOTS (default 2) so several generations batch on
#           one resident model. -c is the TOTAL context shared by the slots:
#           each slot gets -c / -np (64k total over 2 slots = 32k per slot).
#           -np divides the context; it does NOT shrink the KV allocation.
#           Measured on this 16 GB card at 64k total: -np 4 leaves only 487 MiB
#           free and the 4th concurrent generation crashes the server with a
#           cuBLAS workspace OOM (1-3 concurrent succeed), so 2 is the safe
#           default. A live 2-slot run (2026-12-13) measured the idle server
#           at 15,246 MiB used: 1,057 MiB by memory.total-used but only 595 MiB
#           allocatable after the driver reserve. The batching default below
#           was lowered to -ub 1024 because of that measurement. Context is a
#           config value, NOT a fit guarantee: 262144 is
#           accepted (FMD_MAX_MODEL_LEN) but does NOT fit this GPU - the KV
#           allocation of 2,720 MiB failed even at -np 1 (12.66 GiB weights +
#           ~5.3 GiB KV + compute > 16.3 GiB).
#           -np is a RUNTIME value, not a fixed server setting: the extraction
#           scheduler (fmd/orchestrate/slots.py, models.yaml:extract.slots)
#           sizes each document against -c / -np and restarts this script with
#           fewer slots when a document needs more context than one slot
#           offers, then restores the normal count. A single large document
#           therefore gets the whole -c at -np 1.
# Batching: -b 4096 -ub 1024. The 2026-11-18 sweep chose -ub 2048 for prefill
#           (4,784 tok/s vs 4,508 at -ub 1024, +6%) because it was the largest
#           ubatch that clears 1 GiB at -np 1. At the default -np 2 it does
#           not: the 2026-12-13 live run measured 595 MiB allocatable idle
#           (see Slots above). -ub 1024 is the measured 2-slot fix: 14,838 MiB
#           used with two concurrent 6k documents (1,465 MiB by total-used,
#           ~1,003 MiB allocatable during generation and ~100 MiB more idle),
#           and it is also faster there (83.4-83.6 vs 82.2-83.1 tok/s
#           aggregate, runbook §2.8.3). The -6% prefill cost applies only at
#           -np 1, the rare oversized-document reconfiguration.
#
#   scripts/serve_local.sh install  # fetch the llama-server binary if absent
#   scripts/serve_local.sh start    # background serve on 127.0.0.1:8010
#   scripts/serve_local.sh status   # pid + /health + /v1/models + GPU memory
#   scripts/serve_local.sh probe    # 3 assertions: text, no thought leak, guided JSON (+nullable)
#   scripts/serve_local.sh stop     # SIGTERM the process group
#   scripts/serve_local.sh logs     # tail the log
#   scripts/serve_local.sh fg       # foreground (Ctrl-C to stop)
#
# Environment (all optional):
#   FMD_MODEL_DIR     host weight root     (default ~/models)
#   FMD_VLLM_MODEL    .gguf file OR dir     (default
#                     $FMD_MODEL_DIR/gemma-4-26B-A4B-it-UD-IQ4_XS)
#                     Name kept for compatibility with .env; selects a GGUF.
#   FMD_SERVED_NAME   OpenAI model id       (default gemma-4-26b-a4b-gguf)
#   FMD_LLAMA_SERVER  llama-server binary   (default ~/.local/llama.cpp/bin/llama-server)
#   FMD_VLLM_PORT     port                  (default 8010)
#   FMD_LLAMA_HOST    bind address          (default 127.0.0.1)
#   FMD_MAX_MODEL_LEN context               (default 65536; 262144 accepted but
#                     does NOT fit this 16 GB card: the q8 KV allocation fails)
#   FMD_KV_TYPE       KV cache type          (default q8_0; set f16 for parity tests)
#   FMD_PARALLEL_SLOTS parallel slots         (default 2; llama.cpp -np. -c is
#                     shared: per-slot context is -c / slots. 4 slots at 64k
#                     leave 487 MiB free and the 4th generation OOMs. The
#                     extraction scheduler reconfigures this per document
#                     group: fewer slots for a document that needs more context)
#   FMD_SPEC          MTP speculative decode (default 0 = off; see docs §MTP)
#   FMD_DRAFT         MTP drafter .gguf      (only read when FMD_SPEC=1)
#   FMD_NGL           GPU layers             (default 999)
#
# Weights are host data: they live under FMD_MODEL_DIR and are never downloaded
# by an image build or a docker volume. This script refuses to start without
# them, so a restart can never trigger a multi-GB fetch.

set -euo pipefail

MODEL_DIR="${FMD_MODEL_DIR:-${MODEL_DIR:-$HOME/models}}"
MODEL_SPEC="${FMD_VLLM_MODEL:-$MODEL_DIR/gemma-4-26B-A4B-it-UD-IQ4_XS}"
SERVED="${FMD_SERVED_NAME:-gemma-4-26b-a4b-gguf}"
PORT="${FMD_VLLM_PORT:-8010}"
BIND="${FMD_LLAMA_HOST:-127.0.0.1}"
# Context default: 65536. The 2026-11-18 sweep at -np 1 measured 32k = 14,682
# MiB, 64k = 15,150 MiB (1,153 MiB free), 96k = 15,684 MiB (619 MiB free);
# 128k failed to allocate its compute buffers. Decode is flat from 32k to 96k
# and documents are 2k-12k tokens, so 64k is the operating point: more context
# buys nothing and only spends headroom. The 26B's 12.66 GiB of weights, not
# the KV cache, is what bounds context here.
# FMD_MAX_MODEL_LEN may be raised (262144 is accepted) but that is a request,
# not a measurement: KV grows with context, and at 256k the KV allocation of
# 2,720 MiB failed even at -np 1 on this card (12.66 GiB weights + ~5.3 GiB KV
# + compute > 16.3 GiB). 256k does NOT fit this GPU.
CTX="${FMD_MAX_MODEL_LEN:-65536}"
KV="${FMD_KV_TYPE:-q8_0}"
# Number of llama.cpp slots (-np) served from the one context: the pool the
# router's concurrency fills. Total context stays -c; per-slot is -c / slots.
# 2 is the safe default: at 64k, 4 slots leave 487 MiB free and the 4th
# concurrent generation crashes the server with a cuBLAS workspace OOM.
SLOTS="${FMD_PARALLEL_SLOTS:-2}"
NGL="${FMD_NGL:-999}"
SPEC="${FMD_SPEC:-0}"
DRAFT="${FMD_DRAFT:-$MODEL_DIR/gemma-4-26B-A4B-it-UD-IQ4_XS/mtp-gemma-4-26B-A4B-it.gguf}"
RUN_DIR="${FMD_RUN_DIR:-/tmp/opencode/fmd-serve}"
PID_FILE="$RUN_DIR/llama-server.pid"
LOG_FILE="$RUN_DIR/llama-server.log"
BASE_URL="http://127.0.0.1:$PORT"

mkdir -p "$RUN_DIR"

# Resolve a .gguf from a file or directory. In the weights directory the mmproj
# (vision projector) and mtp-*.gguf (multi-token-prediction head) files are
# ballast for this profile: text extraction neither needs nor wants them.
resolve_model() {
  local spec="$1"
  if [ -f "$spec" ]; then echo "$spec"; return 0; fi
  if [ -d "$spec" ]; then
    local f
    f=$(find "$spec" -maxdepth 1 -name '*.gguf' \
          ! -name 'mmproj*' ! -name 'mtp-*' ! -name '*MTP*' \
          -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2-)
    [ -n "$f" ] && { echo "$f"; return 0; }
  fi
  return 1
}

MODEL="$(resolve_model "$MODEL_SPEC" || true)"

llama_bin() {
  local b="${FMD_LLAMA_SERVER:-$HOME/.local/llama.cpp/bin/llama-server}"
  if [ -x "$b" ]; then echo "$b"; return 0; fi
  if command -v llama-server >/dev/null 2>&1; then command -v llama-server; return 0; fi
  return 1
}

die_no_weights() {
  echo "no GGUF weights at: $MODEL_SPEC" >&2
  echo "fetch once (detached; resumable; HF_INCLUDE picks the single quant):" >&2
  echo "  HF_REPO_ID=unsloth/gemma-4-26B-A4B-it-GGUF HF_REPO_SUBDIR= HF_REVISION=main \\" >&2
  echo "    HF_INCLUDE='gemma-4-26B-A4B-it-UD-IQ4_XS.gguf' \\" >&2
  echo "    HF_OUTPUT_DIR=\"$MODEL_DIR/gemma-4-26B-A4B-it-UD-IQ4_XS\" \\" >&2
  echo "    ~/.venvs/hf-downloader/bin/python -u scripts/hf_download.py" >&2
  echo "then point FMD_VLLM_MODEL at the .gguf (or its directory)." >&2
}

require_weights() {
  [ -n "${MODEL:-}" ] && [ -s "$MODEL" ] || { die_no_weights; exit 1; }
}

cmd_install() {
  "$(dirname "$0")/install_llama_cpp.sh" "${1:-install}"
}

serve_args() {
  require_weights
  local args=(
    -m "$MODEL"
    --alias "$SERVED"
    --host "$BIND" --port "$PORT"
    -ngl "$NGL"
    -c "$CTX"
    -fa on
    -ctk "$KV" -ctv "$KV"
    -b 4096 -ub 1024
    # -np: FMD_PARALLEL_SLOTS generations at once (continuous batching). -c is
    # the total across slots, so per-slot context is CTX / SLOTS; -np does not
    # shrink the KV allocation. Measured at -np 2, -c 65536: 14,838 MiB used
    # (1,465 MiB free by total-used) with -ub 1024, the default; -ub 2048 used
    # 15,340 MiB (963 MiB free), runbook §2.8.3. At -np 4 (64k) only 487 MiB
    # remain and the 4th concurrent generation OOMs (cuBLAS workspace); 1-3
    # succeed.
    -np "$SLOTS"
    --jinja
    -rea off
    --chat-template-kwargs '{"enable_thinking":false}'
  )
  # Do NOT pass --no-mmap: it no longer exists (b12468 renamed it --load-mode),
  # and forcing a 12.66 GiB read into RAM is wrong on this host anyway — model
  # loading is mmap by default, which lets the page cache evict, and -ngl 999
  # still puts every weight on the GPU.
  # MTP / speculative decoding. Default OFF, and it is not merely unverified:
  # the drafter is not on this host. Parity gate (runbook §2.7 E, 2026-11-18)
  # could not run — mtp-gemma-4-26B-A4B-it-Q8_0.gguf is absent, and the only
  # mtp *.gguf on disk is a qwen4exp-mtp head that llama-server refuses with
  # "unknown model architecture". Leave OFF until the gemma4-assistant drafter
  # exists and the greedy byte-parity test passes.
  if [ "$SPEC" = "1" ]; then
    args+=( --model-draft "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 4 )
  fi
  printf '%s\n' "${args[@]}"
}

cmd_serve() {
  local bin; bin="$(llama_bin)" || {
    echo "llama-server not found — run: $0 install" >&2; exit 1; }
  local -a args
  mapfile -t args < <(serve_args)
  # --jinja: the Gemma 4 GGUF chat template must be applied by the server.
  # -rea off: llama.cpp would otherwise route the JSON answer into
  #           `reasoning_content` and leave `content` empty — the router reads
  #           `content` only (fmd/llm/providers.py), so this is mandatory.
  exec "$bin" "${args[@]}"
}

cmd_start() {
  if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "already running: pid $(cat "$PID_FILE")"; exit 0
  fi
  llama_bin >/dev/null || { echo "llama-server not found — run: $0 install" >&2; exit 1; }
  require_weights
  echo "serving $(basename "$MODEL") as '$SERVED' on $BIND:$PORT"
  echo "  ctx $CTX, kv $KV, ngl $NGL, spec $SPEC, slots $SLOTS"
  echo "log: $LOG_FILE"
  setsid nohup bash -c "$(printf '%q ' "$0" fg)" >>"$LOG_FILE" 2>&1 < /dev/null &
  echo $! >"$PID_FILE"
  echo "pid $(cat "$PID_FILE") written to $PID_FILE"
  echo "wait for: curl -fsS $BASE_URL/health"
}

cmd_status() {
  if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "running: pid $(cat "$PID_FILE")"
  else
    echo "not running (no live pid in $PID_FILE)"
  fi
  echo "model: ${MODEL:-<unresolved: $MODEL_SPEC>}"
  echo "ctx:   $CTX (kv $KV, ngl $NGL, spec $SPEC, slots $SLOTS)"
  echo -n "health: "; curl -fsS "$BASE_URL/health" 2>/dev/null || echo "(no /health)"
  echo
  echo -n "/v1/models: "
  curl -fsS "$BASE_URL/v1/models" 2>/dev/null | head -c 400 || echo "(no /v1/models)"
  echo
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true
}

cmd_stop() {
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

# Probe: run only after the weights are complete and the server is up.
# Mirrors the request the router actually sends (fmd/llm/providers.py):
#   POST /v1/chat/completions with `temperature` and, when guided_json is on,
#   response_format = {"type":"json_schema","json_schema":{name,schema,strict}}.
# Nullable properties matter: the router's schemas use ["string","null"] and
# llama.cpp compiles those to `alternative-0 | null`, which has its own failure
# modes — so the probe asserts a nullable field is *emitted as null*.
cmd_probe() {
  require_weights
  curl -fsS "$BASE_URL/health" >/dev/null 2>&1 || {
    echo "server not answering at $BASE_URL/health — run: $0 start" >&2; exit 1; }
  python3 - "$BASE_URL" "$SERVED" <<'PY'
import json, sys, urllib.error, urllib.request

base, served = sys.argv[1], sys.argv[2]
failed = 0

def post(payload, timeout=300):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def fail(name, msg):
    global failed
    failed += 1
    print(f"FAIL {name}: {msg}")

# (a) a plain chat completion returns text at all
content = ""
try:
    body = post({
        "model": served,
        "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
        "temperature": 0,
        "max_tokens": 64,
    })
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    if content.strip():
        print(f"PASS a/text: {content.strip()[:60]!r}")
    else:
        rc = (msg.get("reasoning_content") or "")[:120]
        fail("a/text", f"empty content; reasoning_content={rc!r} (missing -rea off?)")
except Exception as exc:  # noqa: BLE001
    fail("a/text", f"request failed: {exc}")
    print("\nprobe aborted: server unusable")
    sys.exit(1)

# (b) no raw thought markers leaked into content
leaks = [m for m in ("<|channel>", "<|channel>thought", "<|think|>", "<|thought|>", "thought\n")
         if m in content]
if leaks:
    fail("b/no-thought-leak", f"content contains {leaks}")
else:
    print("PASS b/no-thought-leak: no channel/thought markers in content")

# (c) guided response_format with a small flat NULLABLE schema (the router's shape).
# Two calls: one where every optional field is present, one where the model must
# emit null, so the `alternative-0 | null` branch is exercised and not just compiled.
schema = {
    "type": "object",
    "properties": {
        "institute_name": {"type": ["string", "null"]},
        "seats": {"type": ["integer", "null"]},
        "is_recognised": {"type": ["boolean", "null"]},
    },
    "required": ["institute_name", "seats", "is_recognised"],
    "additionalProperties": False,
}
types = {"institute_name": (str, type(None)), "seats": (int, type(None)),
         "is_recognised": (bool, type(None))}

def guided(label, system, user, require_null=()):
    try:
        body = post({
            "model": served,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 256,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "InstituteFact", "schema": schema, "strict": True},
            },
        })
        raw = body["choices"][0]["message"].get("content") or ""
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("not a JSON object")
        errs = []
        if set(obj) != set(schema["properties"]):
            errs.append(f"keys={sorted(obj)}")
        for k, ok in types.items():
            if k in obj and not isinstance(obj[k], ok):
                errs.append(f"{k}={obj[k]!r} wrong type")
        if isinstance(obj.get("seats"), bool):
            errs.append("seats is a bool")
        for k in require_null:
            if obj.get(k, "missing") is not None:
                errs.append(f"{k} should be null, got {obj.get(k)!r}")
        if errs:
            fail(label, "; ".join(errs) + f" raw={raw[:200]!r}")
        else:
            print(f"PASS {label}: {json.dumps(obj, ensure_ascii=False)[:120]}")
    except urllib.error.HTTPError as exc:
        fail(label, f"HTTP {exc.code}: {exc.read().decode()[:300]}")
    except Exception as exc:  # noqa: BLE001
        fail(label, f"schema-invalid or unparsable: {exc}")

guided(
    "c/guided-json",
    "Extract the facts as JSON. Use null when a field is absent.",
    "Government Medical College, Nagpur reports 120 MBBS seats for 2026-27; "
    "NMC recognition is listed as valid.",
)
guided(
    "d/guided-json-nullable",
    "Extract the facts as JSON. Use null when a field is absent.",
    "A college brochure was uploaded. It contains no seat count and no recognition status.",
    require_null=("seats", "is_recognised"),
)

print("\nPROBE " + ("FAILED" if failed else "OK"))
sys.exit(1 if failed else 0)
PY
}

case "${1:-status}" in
  install) cmd_install "${2:-install}" ;;
  start)   cmd_start ;;
  fg)      cmd_serve ;;
  status)  cmd_status ;;
  stop)    cmd_stop ;;
  logs)    tail -n "${2:-80}" "$LOG_FILE" ;;
  probe)   cmd_probe ;;
  *) echo "usage: $0 {install|start|fg|status|probe|stop|logs}" >&2; exit 2 ;;
esac
