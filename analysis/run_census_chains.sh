#!/usr/bin/env bash
# Chain-logging census (per-request prefix order of returning spans) for the Llama MCTS / best-first runs.
cd "$(dirname "$0")"
E=../runs/e6
python3 census_prefix_replay_chains.py $E/llama_3_2_3b_instruct_math500_l5_mcts_k8_hard $E/llama_3_2_3b_instruct_math500_l5_bfs_k8_hard \
  --pools 18720 --bpt 114695 --out $E/rq1_l3b_chain.json > $E/rq1_l3b_chain.txt 2>&1 &
python3 census_prefix_replay_chains.py $E/meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard $E/meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard \
  --pools 16384 --bpt 131072 --out $E/rq1_l8b_chain.json > $E/rq1_l8b_chain.txt 2>&1 &
wait
echo "done $(date +%T)"
