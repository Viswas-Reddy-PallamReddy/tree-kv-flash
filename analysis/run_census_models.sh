#!/usr/bin/env bash
# RQ1 census of the new models' hard runs (exact-prefix block replay), pools = 2 GiB of each model's KV + 18,720 tokens.
cd "$(dirname "$0")"
E=../runs/e6
python3 census_prefix_replay.py $E/gemma_4_e4b_it_math500_l5_mcts_k8_hard $E/gemma_4_e4b_it_math500_l5_bfs_k8_hard \
  --pools 18720,96768 --bpt 22184 --out $E/rq1_gemma_e4b.json > $E/rq1_gemma_e4b.txt 2>&1 &
python3 census_prefix_replay.py $E/meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard $E/meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard \
  --pools 16384,18720 --bpt 131072 --out $E/rq1_llama8b.json > $E/rq1_llama8b.txt 2>&1 &
wait
echo "census done $(date +%T)"
