#!/usr/bin/env bash
# Batch E6 tree-search traces across policy models (non-Qwen), one policy server at a time on :8100,
# the PRM (RLHFlow/Llama3.1-8B-PRM-Deepseek-Data) staying up on :8101.
#
# Per job: tokcheck -> swap the policy server -> 2-problem smoke (skip the job if broken) -> full run.
# Deadline: HOURS after launch no new problem starts (experiments/e6_tree_search.py --stop-at); in-flight trees finish, and a hard
# kill comes GRACE_MIN later. Runs are resumable per problem: rerunning this script continues unfinished jobs
# and skips finished ones.
#   tmux new -s trees 'cd ~/tree-kv-flash && HOURS=7.5 bash scripts/run_tree_search_batch.sh 2>&1 | tee -a logs/tree_search_batch.log; exec bash'
#   JOBS=jobs.txt bash scripts/run_tree_search_batch.sh      # custom job list, same line format as JOBS_DEFAULT below
#   DRY=1 bash scripts/run_tree_search_batch.sh              # print the jobs and their run directories, run nothing
# Env: HOURS (7.5), GRACE_MIN (30), MIN_LEFT_MIN (25: skip a job if less time is left), PY, VV.
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root
export VV=${VV:-$HOME/Desktop/Viswas/.venv}
PY=${PY:-$HOME/g1venv/bin/python}
HOURS=${HOURS:-7.5}
GRACE_MIN=${GRACE_MIN:-30}
MIN_LEFT_MIN=${MIN_LEFT_MIN:-25}
STOP_AT=$("$PY" -c "import time; print(int(time.time() + $HOURS * 3600))")
mkdir -p logs

# model | KV_GB | MAX_LEN | experiments/e6_tree_search.py args [| extra vllm serve flags, e.g. --kv-cache-dtype fp8]   (priority order)
HARD="--problems math500_l5 --n 40 --par 8 --expansions 128 --expand 3 --solutions 32 --suffix _hard"
JOBS_DEFAULT="
google/gemma-4-E4B-it                     | 20 | 32768 | --algo mcts $HARD
google/gemma-4-E4B-it                     | 20 | 32768 | --algo bfs $HARD
deepseek-ai/DeepSeek-R1-Distill-Llama-8B  | 32 | 40960 | --algo mcts --problems math500_l5 --n 20 --par 2 --expansions 128 --expand 3 --solutions 32 --warm-tokens 4096 --suffix _w3
unsloth/Meta-Llama-3.1-8B-Instruct        | 20 | 32768 | --algo mcts $HARD
unsloth/Meta-Llama-3.1-8B-Instruct        | 20 | 32768 | --algo bfs $HARD
google/gemma-4-12B-it                     | 20 | 32768 | --algo mcts $HARD
"
if [ -n "${JOBS:-}" ]; then JOBLIST=$(cat "$JOBS"); else JOBLIST=$JOBS_DEFAULT; fi

say() { echo "[$(date '+%F %T')] $*"; }
left_min() { echo $(( (STOP_AT - $(date +%s)) / 60 )); }
served() { curl -sf http://localhost:8100/v1/models 2>/dev/null | grep -o '"id": *"[^"]*"' | head -n 1 | sed 's/.*"\([^"]*\)"$/\1/'; }
arg() { echo " $ARGS " | sed -n "s/.* --$1 \([^ ]*\) .*/\1/p"; }          # value of an experiments/e6_tree_search.py flag in ARGS
ndone() { local n; n=$(grep -c '"ev": "problem_end"' "$1/events.jsonl" 2>/dev/null); echo "${n:-0}"; }

if [ -z "${DRY:-}" ]; then
  curl -sf http://localhost:8101/v1/models > /dev/null || { say "PRM server not up on :8101 -- start it first"; exit 1; }
fi
say "start; no new problem after $(date -d @"$STOP_AT" '+%F %T'); hard stop +${GRACE_MIN} min"
declare -A BAD

while IFS='|' read -r M KV ML ARGS XV <&3; do
  M=$(echo $M); KV=$(echo $KV); ML=$(echo $ML); ARGS=$(echo $ARGS); XV=$(echo ${XV:-})
  [ -z "$M" ] || [ "${M:0:1}" = "#" ] && continue
  tag=$(basename "$M" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/_/g; s/^_+|_+$//g')
  w=$(arg warm-tokens); [ -n "$w" ] && [ "$w" != 0 ] && w="_w$w" || w=""
  run="runs/e6/${tag}_$(arg problems)_$(arg algo)_k$(arg par)${w}$(arg suffix)"
  say "=== $run  ($(ndone "$run")/$(arg n) done, $(left_min) min left)"
  [ -n "${DRY:-}" ] && { echo "    $M  KV ${KV} GiB  max len $ML  :: $ARGS"; continue; }
  [ "$(ndone "$run")" -ge "$(arg n)" ] && { say "  already complete -- skipped"; continue; }
  [ "$(left_min)" -lt "$MIN_LEFT_MIN" ] && { say "  too little time left -- skipped"; continue; }
  [ -n "${BAD[$M]:-}" ] && { say "  model failed earlier tonight -- skipped"; continue; }

  # 1. tokenizer check (E0): vLLM must tokenize exactly as Hugging Face, or prefixes are not exact
  TK=""; [ -d "tokenizers/$tag" ] && TK="$PWD/tokenizers/$tag"    # saved HF tokenizer (scripts/serve_vllm.sh tokfix), if any
  if ! HF_HUB_OFFLINE=1 MODEL=$M TOKENIZER=$TK bash scripts/serve_vllm.sh tokcheck > "logs/tokcheck_$tag.log" 2>&1 < /dev/null; then
    say "  tokcheck FAIL (logs/tokcheck_$tag.log) -- skipped; fix: MODEL=$M bash scripts/serve_vllm.sh tokfix"; BAD[$M]=1; continue
  fi
  # 2. swap the policy server when the model or the pool changes (also kills a server whose pid file is gone)
  if [ "$(served)" != "$M" ] || [ "$(cat logs/batch_pool_p8100 2>/dev/null)" != "$M/$KV/$ML/$XV" ]; then
    MODEL=x PORT=8100 bash scripts/serve_vllm.sh stop > /dev/null
    for i in $(seq 30); do [ -z "$(served)" ] && break; sleep 2; done
    [ -n "$(served)" ] && pkill -f "vllm serve .*--port 8100"
    sleep 20                                   # let the GPU memory of the old server free up
    if ! HF_HUB_OFFLINE=1 MODEL=$M TOKENIZER=$TK PORT=8100 KV_GB=$KV MAX_LEN=$ML VLLM_EXTRA="$XV" bash scripts/serve_vllm.sh start < /dev/null; then
      say "  server did not start (logs/server_${tag}_p8100.log) -- skipped"; BAD[$M]=1; continue
    fi
    echo "$M/$KV/$ML/$XV" > logs/batch_pool_p8100
  fi
  # 3. smoke: 2 problems, 16 expansions; broken if it crashes, steps are empty or shallow, or ids are not exact
  SM=$(echo "$ARGS" | sed -E 's/--n [0-9]+/--n 2/; s/--expansions [0-9]+/--expansions 16/; s/--par [0-9]+/--par 2/; s/--suffix ([^ ]+)/--suffix \1_smoke/')
  rm -rf runs/e6/"${tag}"_*_smoke
  slog="logs/e6_$(basename "$run")_smoke.log"
  if ! timeout 40m "$PY" -u experiments/e6_tree_search.py --model "$M" $SM > "$slog" 2>&1 < /dev/null; then
    say "  smoke crashed ($slog) -- skipped"; tail -n 5 "$slog"; continue
  fi
  # healthy = real steps (mean >= 8 tokens), the tree gets deep (>= 3), prompts hit the prefix cache (exact ids).
  # Answers are NOT required: 16 MCTS expansions on level-5 problems often reach no \boxed{} yet.
  srun="runs/e6/${tag}_$(arg problems)_$(arg algo)_k2${w}$(arg suffix)_smoke"
  chk=$("$PY" - "$srun" <<'EOF'
import json, sys
g = []
for l in open(sys.argv[1] + "/events.jsonl"):
    if '"ev": "gen"' in l:
        g.append(json.loads(l))
ct = [e.get("completion_tokens") or 0 for e in g]
d = max([e.get("depth") or 0 for e in g] or [0])
deep = [e for e in g if (e.get("depth") or 0) >= 2 and e.get("prompt_tokens")]
hit = sum(e.get("cached_tokens") or 0 for e in deep) / max(1, sum(e["prompt_tokens"] for e in deep))
ok = bool(g) and sum(ct) / len(ct) >= 8 and d >= 3 and hit >= 0.5
print("OK" if ok else "BAD", f"{len(g)} steps, mean {sum(ct) / max(1, len(ct)):.0f} tok/step, max depth {d}, "
      f"prefix-cache hit {hit:.0%}")
EOF
)
  if grep -q RETOKENIZED "$slog" || [ "${chk%% *}" != OK ]; then
    say "  smoke looks broken ($chk) -- skipped:"; tail -n 4 "$slog"; continue
  fi
  say "  smoke ok: $chk; $(grep -E ' solutions$' "$slog" | tr '\n' ' ' | cut -c1-200)"
  # 4. full run: starts no problem after STOP_AT, hard-killed GRACE_MIN later
  flog="logs/e6_$(basename "$run").log"
  hard=$(( STOP_AT + GRACE_MIN * 60 - $(date +%s) ))
  timeout -s INT "$hard" "$PY" -u experiments/e6_tree_search.py --model "$M" $ARGS --stop-at "$STOP_AT" >> "$flog" 2>&1 < /dev/null
  rc=$?
  say "  exit $rc$([ $rc -eq 124 ] && echo ' HARD TIMEOUT: the last problems are partial'); $(ndone "$run")/$(arg n) done;" \
      "$(grep -c ': OK ' "$flog") OK of $(grep -cE ': (OK|BAD) ' "$flog") in the log"
done 3<<< "$JOBLIST"

say "=== night done"
for d in runs/e6/*/; do printf '  %-72s %4s problems\n' "$(basename "$d")" "$(ndone "$d")"; done
