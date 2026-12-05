#!/usr/bin/env bash
# GoT on sorting_032, problems 0-99: run -> KV blocks -> pin/wait/dead analysis. Fit on 0-49, test bench 50-99.
# SUF=name (output suffix), METHODS="got", SKIP_RUN=1 (analyze an existing run; converts it to blocks if needed)
set -u
SUF=${SUF:-sort32_r3}
METHODS=${METHODS:-got}
export AMCAS_DATA=$HOME/amcas_data
D=$AMCAS_DATA
T=$HOME/Desktop/vyshnavi/tiering
mkdir -p $D/results
conv() {  # $1 = method
  (cd $T/lifecycle && $HOME/g1venv/bin/python conv_llmr.py --calls $D/runs/${1}_$SUF/shard_*/calls.jsonl \
      --src ${1}_$SUF --tokenizer Qwen/Qwen2.5-7B-Instruct)
}
if [ -z "${SKIP_RUN:-}" ]; then
  curl -sf localhost:8000/v1/models >/dev/null || { echo "server not up: cd $T/runs; MODEL=Qwen/Qwen2.5-7B-Instruct bash run_g1_spark.sh server"; exit 1; }
  cd $T/runs
  for m in $METHODS; do
    [ -e $D/runs/${m}_$SUF ] && { echo "$D/runs/${m}_$SUF exists: move it or change SUF"; exit 1; }
    echo "== $m run: $(date)"
    for i in $(seq 0 7); do
      $HOME/g1venv/bin/python run_got.py --method $m --n 100 --shard $i/8 \
        --out $D/runs/${m}_$SUF/shard_0$i > $HOME/${m}_${SUF}_$i.log 2>&1 &
    done
    wait
    conv $m
  done
else
  [ -d $D/runs/got_$SUF ] || { echo "no run folder $D/runs/got_$SUF"; exit 1; }
  [ -f $D/logs/got_$SUF.jsonl ] || conv got
fi
python3 $T/runs/got_summary.py $SUF | tee $D/results/got_accuracy_$SUF.txt
P=$HOME/Desktop/vyshnavi/venv/bin/python
G=$D/runs/got_$SUF
cd $T/sim
echo "== 1. fit on GoT 0-49, test bench GoT 50-99";  $P predictability.py --train $G:0-49 --test $G:50-99 \
  --out $D/results/pred_got_within_$SUF.json 2>&1 | tee $D/results/pred_got_within_$SUF.txt
echo "== 2. MCTS table -> GoT test bench";           $P predictability.py --train $D/runs/g1_mcts:0-199 --test $G:50-99 \
  --out $D/results/pred_mcts_to_got_$SUF.json 2>&1 | tee $D/results/pred_mcts_to_got_$SUF.txt
echo "== 3. beam table -> GoT test bench";           $P predictability.py --train $D/runs/beam_qwq_32b:0-29 --test $G:50-99 \
  --out $D/results/pred_beam_to_got_$SUF.json 2>&1 | tee $D/results/pred_beam_to_got_$SUF.txt
echo "== 4. GoT table -> QwQ MCTS and beam";         $P predictability.py --train $G:0-99 \
  --test $D/runs/g1_qwq_32b:0-29 $D/runs/beam_qwq_32b:0-29 \
  --out $D/results/pred_got_to_others_$SUF.json 2>&1 | tee $D/results/pred_got_to_others_$SUF.txt
echo "== done: $(date)"
