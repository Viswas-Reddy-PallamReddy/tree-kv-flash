#!/usr/bin/env bash
# E3 across policy models: the same problem sets, the same PRM (already serving on :8101), the policy on :8100.
# For each model: E0 tokenizer check -> swap the policy server -> 5-problem smoke -> the full sets.
# A model is skipped (and the sweep moves on) if tokcheck fails, its server does not start, or the smoke run shows
# empty steps / no answers (the prompt-template failure seen on 26 Nov).
#   MODELS="unsloth/Meta-Llama-3.1-8B-Instruct google/gemma-4-12B-it" SETS="math500 math500_l5" N=100 bash scripts/run_beam_sweep.sh
# Env: KV_GB (4), VV, PY, VLLM_EXTRA (applies to every model).
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root
export VV=${VV:-$HOME/Desktop/Viswas/.venv}
PY=${PY:-$HOME/g1venv/bin/python}
KV_GB=${KV_GB:-4}
MODELS=${MODELS:-"unsloth/Meta-Llama-3.1-8B-Instruct google/gemma-4-12B-it google/gemma-4-E4B-it"}
SETS=${SETS:-"math500 math500_l5"}
N=${N:-100}
mkdir -p logs

curl -sf http://localhost:8101/v1/models > /dev/null || { echo "PRM server not up on :8101 -- start it first"; exit 1; }

for M in $MODELS; do
  tag=$(basename "$M" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9\n' '_')
  echo "=== $M  $(date '+%F %T')"
  if ! HF_HUB_OFFLINE=1 MODEL=$M bash scripts/serve_vllm.sh tokcheck > "logs/tokcheck_$tag.log" 2>&1; then
    echo "  tokcheck FAIL (logs/tokcheck_$tag.log) -- skipped; fix with: MODEL=$M bash scripts/serve_vllm.sh tokfix"
    continue
  fi
  MODEL=$M PORT=8100 bash scripts/serve_vllm.sh stop > /dev/null
  for i in $(seq 60); do curl -sf http://localhost:8100/v1/models > /dev/null || break; sleep 2; done
  if ! HF_HUB_OFFLINE=1 MODEL=$M PORT=8100 KV_GB=$KV_GB bash scripts/serve_vllm.sh start; then
    echo "  server did not start -- skipped (logs/server_${tag}_p8100.log)"
    continue
  fi
  if ! "$PY" experiments/e3_beam_search_prm.py --model "$M" --problems math500 --n 5 --suffix _smoke 2>&1 | tee "logs/e3_${tag}_smoke.log"; then
    echo "  smoke run crashed -- skipped"; continue
  fi
  st=$("$PY" experiments/run_status.py "runs/e3/${tag}_math500_b16w4_smoke")
  echo "  $st"
  if echo "$st" | grep -q "WARNING" || [ "$(grep -c 'best .* (None vs' "logs/e3_${tag}_smoke.log")" -ge 4 ]; then
    echo "  smoke run looks broken (empty steps or no answers) -- skipped"; continue
  fi
  for S in $SETS; do
    "$PY" experiments/e3_beam_search_prm.py --model "$M" --problems "$S" --n "$N" 2>&1 | tee "logs/e3_${tag}_${S}.log"
  done
done
echo "=== sweep done $(date '+%F %T')"
"$PY" experiments/run_status.py runs/e3
