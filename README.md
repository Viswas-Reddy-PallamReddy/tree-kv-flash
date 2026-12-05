# tree-kv-flash

**Which tree-search KV deserves a flash write?** Endurance-aware KV caching for branching LLM inference.

Branching inference (beam search, best-of-N, MCTS, best-first, Graph of Thoughts) creates far more KV cache than
the GPU pool holds. Every evicted node then needs one of three fates:
- **keep** it in fast memory;
- **write** it to the SSD;
- **drop** it and recompute it if it is ever needed again.

This repo holds two parts:
- the **GPU experiments**, which record exact-token tree-search traces with vLLM on a DGX Spark;
- the **laptop analysis**, which replays those traces through a block-level KV pool, an SSD/FTL model and learned
  keep/write gates.

The term paper and slide deck are in `paper/` and `slides/`.

## Layout

```
experiments/   GPU clients (run on the Spark against a vLLM server)
scripts/       server control and batch drivers (run from the repo root)
analysis/      trace replay, gates, flash simulation, charts (laptop / WSL)
got/           Graph of Thoughts runners and the constrained-RL search controller (see got/README.md)
runs/          result summaries (*.json / *.txt); raw traces are not in git
paper/         IEEE-style term paper (HTML source, PDF, figures, figs.py)
slides/        final deck (HTML, PDF) and speaker notes
docs/          KV-SSD endurance calculator workbook
```

### experiments/

| Script | ID | What it measures |
|---|---|---|
| `common.py` | — | Shared code: the event log, a vLLM `/metrics` sampler, datasets (MATH-500, MathArena AIME/HMMT) and answer grading. |
| `e0_tokenizer_check.py` | E0 | Does vLLM tokenize each model exactly as Hugging Face does? (exact prefixes depend on it) |
| `e1_reload_vs_recompute.py` | E1 | Is reading KV back from NVMe cheaper than recomputing it, per model and context length? |
| `e1b_reload_recompute_params.py` | E1b | Repeated E1 measurements with mean ± std; these feed the break-even model. |
| `e2_deepconf_sampling.py` | E2 | Confidence-gated parallel sampling (DeepConf): KV generated, KV aborted, pool overflow. |
| `e3_beam_search_prm.py` | E3 | PRM beam search: KV pruned, how long dead KV waits for the verdict, overflow. |
| `e6_tree_search.py` | E6 | Step-level tree search (MCTS, best-first, DFS, beam, best-of-N) with exact token-id continuation; logs the controller state. |
| `run_status.py` | — | Progress and accuracy of run folders. |

### scripts/

| Script | Purpose |
|---|---|
| `serve_vllm.sh` | Controls the vLLM server: download, tokcheck, tokfix, start, status, log, stop. It runs with an edge-sized KV pool (`KV_GB`). |
| `run_tree_search_batch.sh` | Runs a batch of E6 tree-search jobs, one policy model at a time. For each job: tokenizer check → server swap → 2-problem smoke test → full run. Jobs are resumable and stop at a deadline. |
| `run_beam_sweep.sh` | Runs E3 across several policy models with the same flow: tokenizer check, server swap, smoke test, full sets. |

### analysis/

Run all analysis scripts from inside `analysis/`. The modules import each other by name.

| Group | Scripts | What they do |
|---|---|---|
| Census | `census_prefix_replay.py` | Exact-prefix replay: 16-token block hashes go through an LRU pool. It reports which evicted KV comes back and after how long. |
| | `census_prefix_replay_chains.py` | The same replay, plus each request's prefix chains. |
| | `census_prefix_replay_window.py` | The same replay, aware of sliding-window layers (gemma-4). |
| | `census_adapt_beam_deepconf.py` | Converts E2/E3 logs into the census span format. |
| | `census_prefix_validity.py` | Checks that a stored span is useful only if every span before it in the prefix is available. |
| | `census_dead_kv_join.py` | Joins census spans with the search's own view: level, PRM score, how the node died. |
| Lifecycle | `lifecycle_beam_deepconf.py` | A1: lifecycle of E2/E3 runs. Covers dead share, dead-held time, live KV vs budget, and write-on-evict replay. |
| | `lifecycle_chat_trace_contrast.py` | A2: the same replay on a public chat/agent block trace, for contrast. |
| | `replay_vllm_scheduler.py` | Models vLLM's scheduler on E2 traces: preemptions and recompute at a chosen pool size. |
| Break-even | `breakeven_reload_vs_recompute.py` | RQ2: the reload-vs-recompute crossover and admission rules under a drive-writes-per-day (DWPD) budget. |
| | `breakeven_fundamentals.py` | Economics of a flash write: p* and KV compute density. |
| | `breakeven_sliding_window_split.py` | Splits KV into full-attention and sliding-window layers. |
| Gates | `features_engine_only.py` | Features a serving engine can see without hints from the search framework. Also tests transfer to unseen models. |
| | `router_lookahead_replay.py` | Replays the search controller (UCT / value heap) as a router look-ahead (the MoE analogy). |
| | `router_moe_tree.py` | Policies built on the MoE analogy, scored by SSD endurance. |
| | `gate_keep_router_hint.py` | Keep gate that uses the search router as an oracle-style hint. |
| | `gate_keep_learned.py` | Learned keep gate trained by imitation of Belady, using engine signals only. Reports keep-only recompute. |
| | `gate_three_tier.py` | Three tiers: the keep gate (P_soon) plus the write gate (P_ever ≥ θ). Gives writes, recompute and per-level fate. |
| | `gate_level_features.py` | Adds features that rank each node within its tree level and among its siblings. |
| | `gate_online_adapt.py` | Frozen gate vs a gate retrained online. |
| | `reuse_prediction.py` | Used-once census and reuse predictors. |
| Admission | `admission_buffer_sim.py` | Memory buffer → SSD admission driven by P(ever reused). |
| | `admission_no_recompute.py` | SSD writes forced when nothing may be recomputed, at three levels of lifecycle knowledge. |
| | `admission_pareto.py` | Write-vs-recompute Pareto curves against KVLearn-style baselines. |
| | `admission_robustness.py` | Ablations and fair baselines. |
| RL | `rl_admission.py`, `rl_three_tier.py`, `rl_cost_regimes.py` | RL admission policies (PPO, GRPO, DQN, RLCache, Parrot, Cacheus, bandit) under different cost regimes. |
| Flash | `flash_ftl_sim.py` | Trace-driven FTL: WAF with lifetime-separated erase blocks. |
| | `flash_slc_sim.py` | Dynamic SLC cache plus folding into TLC. |
| | `flash_pipeline.py` | The end-to-end policy pipeline on a fixed SSD region. |
| | `flash_search_shapes.py` | The pipeline across search shapes and models. |
| | `flash_final_checks.py` | Lifetime distributions, NAND-mode stack, bootstrap confidence intervals. |
| Output | `endurance_calculator_sheet.py` | Adds simulated rows to the endurance workbook. |
| | `plot_main_charts.py`, `plot_pipeline_charts.py`, `plot_stack_chart.py` | Charts. These scripts make no new numbers. |
| Batch | `run_census_*.sh`, `run_router_transfer.sh`, `run_rl_*.sh` | Launch the census, router and RL runs over the E6 traces. |

### got/

| Folder | Contents |
|---|---|
| `got/tiering_got/` | Static Graph of Thoughts runners on vLLM. Includes a 16-token block-hash parity check and PRM/LM endpoint wrappers. |
| `got/phase3_rl/` | The constrained-RL GoT environment (`got_prm_rl.py`) and a trainer comparing GRPO, PPO-, RLOO- and DAPO-Lagrangian (`train_compare_gsm8k.py`). Also the benchmark, the endurance evaluator and the plotting script. |
| `got/checkpoints/` | Trained policy weights (about 80 KB each). |
| `got/figures/` | Result plots. |

Instructions for running it are in `got/README.md`.

Output file names under `runs/e6/` keep the original short names (for example `tiered.json`, `keep_learn*.json`,
`pipeline.json`, `reduce_sim.json`, `rq1_*.json`). That way the existing results and `paper/figs.py` still load.

## Models

| Model | Hugging Face ID |
|---|---|
| Llama-3.2-3B / Llama-3.1-8B-Instruct | `unsloth/Llama-3.2-3B-Instruct`, `unsloth/Meta-Llama-3.1-8B-Instruct` |
| Gemma 4 E4B, 12B (instruct) | `google/gemma-4-E4B-it`, `google/gemma-4-12B-it` |
| DeepSeek-R1-Distill-Llama-8B | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` |
| PRM | `RLHFlow/Llama3.1-8B-PRM-Deepseek-Data` |

## Running

The commands below use two environments on the Spark and one on the laptop:
- `VV` is a vLLM environment;
- `PY` is a client environment with `openai` and `datasets`;
- the analysis needs numpy, scikit-learn and matplotlib.

The requirements are listed in `requirements-*.txt`.

1. Serve the PRM on port 8101, then the policy model on port 8100:
   ```bash
   MODEL=RLHFlow/Llama3.1-8B-PRM-Deepseek-Data PORT=8101 KV_GB=8 bash scripts/serve_vllm.sh start
   MODEL=google/gemma-4-E4B-it PORT=8100 KV_GB=20 bash scripts/serve_vllm.sh start
   ```
2. Record a tree-search trace:
   ```bash
   $PY experiments/e6_tree_search.py --model google/gemma-4-E4B-it --algo mcts \
       --problems math500_l5 --n 40 --par 8 --expansions 128 --expand 3 --solutions 32
   ```
   Alternatively, run a batch of jobs: `HOURS=7.5 bash scripts/run_tree_search_batch.sh`.
3. Replay and analyse the trace on the laptop:
   ```bash
   cd analysis
   python census_prefix_replay.py ../runs/e6/<run> --pools 18720 --bpt 22184 --out ../runs/e6/rq1_<name>.json
   python gate_keep_learned.py
   python gate_three_tier.py
   ```

Each run writes `runs/<exp>/<run>/` with three files:
- `config.json`;
- `events.jsonl`: one row per orchestrator event, with epoch times;
- `metrics.jsonl`: the server's KV usage, preemptions and prefix-cache hits, sampled every second.

These raw traces and the `*_spans.csv` tables are large (about 0.8 GB), so they are kept out of git. Only the
summaries are committed.

## Conventions
- Every number comes from a log. Values derived from configs, assumed, or simulated are labelled as such.
- There is one run folder per configuration. Rerunning the same command resumes at problem granularity.
- Run E0 for every model before its first GPU run, and again after any vLLM or transformers upgrade.
