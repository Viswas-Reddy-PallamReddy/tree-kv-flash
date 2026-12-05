#!/usr/bin/env bash
# vLLM server for the orchastrator experiments (DGX Spark or the 3090 box).
#   MODEL=<hf id> bash scripts/serve_vllm.sh download     # weights into the HF cache (gated models: run `hf auth login` once)
#   MODEL=<hf id> bash scripts/serve_vllm.sh tokcheck     # vLLM tokenizes exactly as Hugging Face? (E0) -- run before any experiment
#   MODEL=<hf id> bash scripts/serve_vllm.sh start        # server on :$PORT with an edge-sized KV pool ($KV_GB GiB)
#   MODEL=<hf id> bash scripts/serve_vllm.sh status | log | stop
# Env: PORT=8100, KV_GB=4 (KV pool in GiB; edge emulation), MAX_LEN=32768, UTIL=0.30, TOKENIZER=<dir> (only if
#      tokcheck fails: then `bash scripts/serve_vllm.sh tokfix` and start with TOKENIZER=tokenizers/<tag>), RP=<reasoning parser>
#      (default: none -- traces keep <think>...</think> in the text so per-token logprobs cover every token),
#      VV=<vLLM venv> (default ~/Desktop/Viswas/.venv), VLLM_EXTRA="<more vllm serve flags>".
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root
VV=${VV:-$HOME/Desktop/Viswas/.venv}
MODEL=${MODEL:?set MODEL, e.g. MODEL=meta-llama/Llama-3.2-3B-Instruct}
PORT=${PORT:-8100}
KV_GB=${KV_GB:-4}
MAX_LEN=${MAX_LEN:-32768}
UTIL=${UTIL:-0.30}
RP=${RP:-}
TAG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9\n' '_')
mkdir -p logs tokenizers
LOG=$PWD/logs/server_${TAG}_p${PORT}.log
PIDF=$PWD/logs/server_p${PORT}.pid
served() { curl -sf "http://localhost:$PORT/v1/models" 2>/dev/null | grep -o '"id": *"[^"]*"' | head -n 1 | sed 's/.*"\([^"]*\)"$/\1/'; }

case "${1:-}" in
  download)
    "$VV/bin/python" - "$MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"])
print("cached at", p)
EOF
    ;;
  tokcheck) "$VV/bin/python" experiments/e0_tokenizer_check.py --model "$MODEL" ${TOKENIZER:+--tokenizer "$TOKENIZER"};;
  tokfix)   "$VV/bin/python" experiments/e0_tokenizer_check.py --model "$MODEL" --save "tokenizers/$TAG"
            echo "if PASS: start the server with TOKENIZER=$PWD/tokenizers/$TAG";;
  start)
    if [ "$(served)" = "$MODEL" ]; then echo "already serving $MODEL on :$PORT"; exit 0; fi
    [ -z "$(served)" ] || { echo "port $PORT serves $(served); stop it first (PORT=$PORT bash scripts/serve_vllm.sh stop)"; exit 1; }
    setsid nohup "$VV/bin/vllm" serve "$MODEL" --port "$PORT" --dtype bfloat16 --max-model-len "$MAX_LEN" \
      --gpu-memory-utilization "$UTIL" --kv-cache-memory=$((KV_GB * 1024 * 1024 * 1024)) \
      --enable-prefix-caching --enable-prompt-tokens-details --max-logprobs 20 \
      ${RP:+--reasoning-parser "$RP"} ${TOKENIZER:+--tokenizer "$TOKENIZER"} ${VLLM_EXTRA:-} \
      > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "starting $MODEL on :$PORT, KV pool ${KV_GB} GiB, max len $MAX_LEN; log $LOG"
    for t in $(seq 240); do
      if [ "$(served)" = "$MODEL" ]; then
        echo "up after $((t * 5)) s"
        grep -aiE "KV cache size|maximum concurrency" "$LOG" | tail -n 3 || true
        exit 0
      fi
      kill -0 "$(cat "$PIDF")" 2>/dev/null || { echo "server exited:"; grep -aiE "error|exception|out of memory" "$LOG" | tail -n 12; exit 1; }
      [ $((t % 12)) -eq 0 ] && echo "  ... $((t * 5)) s: $(grep -av '^\s*$' "$LOG" | tail -n 1 | cut -c1-140)"
      sleep 5
    done
    echo "not up after 20 min; see $LOG"; exit 1;;
  status) echo "port $PORT serves: '$(served)'"; grep -aiE "KV cache size|maximum concurrency" "$LOG" 2>/dev/null | tail -n 3 || true;;
  log)    tail -n 40 "$LOG";;
  stop)
    if [ -f "$PIDF" ]; then P=$(cat "$PIDF"); kill -- "-$P" 2>/dev/null || kill "$P" 2>/dev/null || true; rm -f "$PIDF"; fi
    echo "stopped :$PORT";;
  *) sed -n '2,12p' "$0";;
esac
