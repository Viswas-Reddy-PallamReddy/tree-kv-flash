#!/usr/bin/env bash
# Census of the beam / best-of-N runs (exact-prefix replay + per-request chains). Skips runs not copied yet.
cd "$(dirname "$0")"
E=../runs/e6
G="$E/gemma_4_e4b_it_math500_l5_beam_k8_hard $E/gemma_4_e4b_it_math500_l5_bon_k8_hard"
L="$E/meta_llama_3_1_8b_instruct_math500_l5_beam_k8_hard $E/meta_llama_3_1_8b_instruct_math500_l5_bon_k8_hard"
have() { for d in $1; do [ -f "$d/events.jsonl" ] || return 1; done; }
if have "$G"; then
  ~/pkvenv/bin/python census_prefix_replay.py $G --pools 18720,96768 --bpt 22184 --out $E/rq1_gemma_shapes.json > $E/rq1_gemma_shapes.txt 2>&1 &
  ~/pkvenv/bin/python census_prefix_replay_chains.py $G --pools 96768 --bpt 22184 --out $E/rq1_gemma_shapes_chain.json > $E/rq1_gemma_shapes_chain.txt 2>&1 &
fi
if have "$L"; then
  ~/pkvenv/bin/python census_prefix_replay.py $L --pools 16384,18720 --bpt 131072 --out $E/rq1_l8b_shapes.json > $E/rq1_l8b_shapes.txt 2>&1 &
  ~/pkvenv/bin/python census_prefix_replay_chains.py $L --pools 16384 --bpt 131072 --out $E/rq1_l8b_shapes_chain.json > $E/rq1_l8b_shapes_chain.txt 2>&1 &
fi
wait
echo "done $(date +%T)"
