#!/usr/bin/env bash
# Re-run io/cot/tot/tot2/got on sorting_032 (problems 0-99) -> convert to blocks -> predictability. New folders (suffix).
set -u
SUF=${SUF:-sort32_r2}
export AMCAS_DATA=$HOME/amcas_data
D=$AMCAS_DATA
HERE=$HOME/Desktop/vyshnavi/tiering
curl -sf localhost:8000/v1/models >/dev/null || { echo "vLLM server is not up: MODEL=Qwen/Qwen2.5-7B-Instruct bash run_g1_spark.sh server"; exit 1; }
mkdir -p $D/results
cd $HERE/runs
for m in got tot tot2 cot io; do
  echo "== $m: $(date)"
  for i in $(seq 0 7); do
    $HOME/g1venv/bin/python run_got.py --method $m --n 100 --shard $i/8 \
      --out $D/runs/${m}_$SUF/shard_0$i > $HOME/${m}_${SUF}_$i.log 2>&1 &
  done
  wait
  (cd $HERE/lifecycle && $HOME/g1venv/bin/python conv_llmr.py --calls $D/runs/${m}_$SUF/shard_*/calls.jsonl \
      --src ${m}_$SUF --tokenizer Qwen/Qwen2.5-7B-Instruct)
done
python3 $HERE/runs/got_summary.py $SUF | tee $D/results/got_accuracy_$SUF.txt
P=$HOME/Desktop/vyshnavi/venv/bin/python
cd $HERE/sim
$P predictability.py --train $D/runs/got_$SUF:0-49 --test $D/runs/got_$SUF:50-99 \
  --out $D/results/pred_got_within_$SUF.json | tee $D/results/pred_got_within_$SUF.txt
$P predictability.py --train $D/runs/got_$SUF:0-99 \
  --test $D/runs/tot_$SUF:0-99 $D/runs/tot2_$SUF:0-99 $D/runs/cot_$SUF:0-99 \
  --out $D/results/pred_got_to_others_$SUF.json | tee $D/results/pred_got_to_others_$SUF.txt
$P predictability.py --train $D/runs/g1_mcts:0-199 --test $D/runs/got_$SUF:0-99 \
  --out $D/results/pred_mcts_to_got_$SUF.json | tee $D/results/pred_mcts_to_got_$SUF.txt
echo "== done: $(date)"
