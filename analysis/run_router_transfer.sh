#!/usr/bin/env bash
# Router look-ahead (router_lookahead_replay.py) and the frozen Llama-3B agnostic model (features_engine_only.py --test) on the new models' runs.
# Both run in parallel; outputs in runs/e6/node_moe_models.* and runs/e6/agnostic_transfer.*
cd "$(dirname "$0")"
R="gemma-E4B MCTS=gemma_4_e4b_it_math500_l5_mcts_k8_hard"
R="$R,gemma-E4B BFS=gemma_4_e4b_it_math500_l5_bfs_k8_hard"
R="$R,Llama-8B MCTS=meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard"
R="$R,Llama-8B BFS=meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard"
[ -n "${EXTRA:-}" ] && R="$R,$EXTRA"
python3 router_lookahead_replay.py --runs "$R" --out ../runs/e6/node_moe_models.json > ../runs/e6/node_moe_models.txt 2>&1 &
~/pkvenv/bin/python features_engine_only.py --test "$R" --out ../runs/e6/agnostic_transfer.json > ../runs/e6/agnostic_transfer.txt 2>&1 &
wait
echo "done $(date +%T)"
