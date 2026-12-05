#!/usr/bin/env bash
# Window-aware census of the gemma-4 runs (sliding-window hybrids). --bpt = full + sliding KV bytes/token from the
# model configs (config-derived; only used for the GB printouts here).
cd "$(dirname "$0")"
E=../runs/e6
python3 census_prefix_replay_window.py $E/gemma_4_e4b_it_math500_l5_mcts_k8_hard $E/gemma_4_e4b_it_math500_l5_bfs_k8_hard \
  --pools 96768 --bpt 57344 --out $E/rq1_gemma_e4b_win.json > $E/rq1_gemma_e4b_win.txt 2>&1 &
python3 census_prefix_replay_window.py $E/gemma_4_12b_it_math500_l5_mcts_k8_hard \
  --pools 18720,28000 --bpt 335872 --out $E/rq1_gemma_12b_win.json > $E/rq1_gemma_12b_win.txt 2>&1 &
wait
echo "done $(date +%T)"
