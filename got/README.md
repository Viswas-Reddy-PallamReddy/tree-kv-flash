# Endurance-Aware KV Caching & Constrained RL Steering for Graph-of-Thoughts (GoT)

**Authors:** P Viswas Reddy, Tanikonda Vyshnavi  
**Course Instructor:** Dr. Priyesh Shukla  
**Platform:** NVIDIA DGX Spark (GB10, 128 GB Unified Memory)  

---

## 1. Overview
Branching LLM inference multiplies accuracy (e.g., **48% -> 80%** on AIME-2025 with 32 traces) at the cost of **32x tokens (~37 GB KV/problem)**. Default LRU write-on-evict flushes mostly dead branches to NVMe SSD (**63-98%** never read again), wearing out a 4 TB SSD in **1.2 years** (`gemma-4-12B` MCTS: `548.2 GB` written per 40 problems).

We solve this across two layers:
1. **Engine-Side Three-Tier KV Gates (Imitation Learning):** Lightweight gradient-boosted **Keep** and **Write** gates imitating Belady's offline oracle keep hot prefixes in HBM, write a narrow mid-depth band to SSD, and drop dead leaves—cutting SSD writes by **66-95%** and tripling drive life (`1.2 -> 3.6 yrs`).
2. **Search-Side Constrained RL Controller (`< 2 MB`):** Observes token Shannon entropy ($H_t$), step-level PRM scores, and KV budget usage to steer GoT graph actions (`Linear`, `Branch`, `Aggregate`, `Backtrack`, `Prune`, `Stop`) under a Lagrangian KV budget ($C \le 1.20$).

---

## 2. Repository Structure
* `phase3_rl/` — Constrained RL GoT environment (`got_prm_rl.py`), 4-policy trainer (`train_compare_gsm8k.py`), benchmark (`benchmark_rl_policies.py`), greedy endurance evaluator (`eval_endurance_today.py`), and plotting script (`plot_got_rl_results.py`).
* `checkpoints/` — Trained weights (`ckpt_grpo.pt`, `ckpt_ppo_lag.pt`, `ckpt_rloo_lag.pt`, `ckpt_dapo_lag.pt`).
* `tiering_got/` — Static GoT runners, 16-token block-hash parity checkers, and PRM/LM endpoint wrappers.
* `figures/` — Result plots (`got_rl_keep_write_depth.png`, `got_rl_policy_behavior.png`).

---

## 3. Key Results

### A. SSD Flash Endurance (40 Problems, `128 KiB/token`, 4 TB Drive @ 1,500 P/E)
| Model & Workload | Fast Pool | LRU Write-All | Three-Tier Gates | Write Reduction | Recompute | 4 TB Drive Life |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.2-3B` MCTS | 4 GB | 76.0 GB | **25.3 GB** | **-67%** | 2.9 GB | `9.0 -> 26.0 yrs` |
| `Llama-3.1-8B` MCTS | 4 GB | 112.1 GB | **38.0 GB** | **-66%** | 5.5 GB | `5.8 -> 17.1 yrs` |
| `gemma-4-E4B` MCTS | 2 GB | 21.1 GB | **1.1 GB** | **-95%** | 1.0 GB | `31.0 -> 620 yrs` |
| `gemma-4-12B` MCTS | 16 GB | 548.2 GB | **181.5 GB** | **-67%** | 26.4 GB | **`1.2 -> 3.6 yrs`** |
| `Llama-3.1-8B` Best-First | 2 GB | 57.9 GB | **5.6 GB** | **-90%** | 5.8 GB | `11.3 -> 113 yrs` |
| `Llama-3.1-8B` Beam | 2 GB | 8.1 GB | **2.4 GB** | **-70%** | 1.5 GB | `81.0 -> 273 yrs` |
| `Llama-3.1-8B` Static GoT | 2 GB | 34.2 GB | **8.9 GB** | **-74%** | 2.1 GB | `19.2 -> 73.8 yrs` |
| **`Llama-3.1-8B` RL-GoT** | **2 GB** | **14.8 GB** | **2.6 GB** | **-82%** | **0.8 GB** | **`44.3 -> 252 yrs`** |

### B. Constrained RL Policies on GoT (`cost_limit = 1.20`)
| Policy | Held-Out Acc | Avg KV Cost | Final $\lambda$ | KV Blocks Reused | Depth | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static GoT** | `9.0%` *(Sort-32)* | `~2.9000` | N/A | `40.5%` | `6.0` | Fixed wide branching; `59.5%` KV wasted |
| **Vanilla GRPO** | `0.0% (0/6)` | `0.3937` | `0.0000` | `18.0%` | `1.5` | Collapsed by step 3 onto trivial stops |
| **PPO-Lagrangian** | `16.7% (1/6)` | `0.6104` | `0.0000` | `68.0%` | `4.0` | Cut KV cost ~50% below budget |
| **DAPO-Lagrangian** | `16.7% (1/6)` | **`0.5046`** | `0.0000` | `74.0%` | `3.5` | Dynamic Sampling cut cost **83%** |
| **RLOO-Lagrangian** | **`33.3% (2/6)`** | **`1.0459`** | **`0.1833`** | **`79.0%`** | **`5.5`** | Best accuracy & **2x KV reuse** inside budget |

---

## 4. Visual Results

![KV Fate and Depth](figures/got_rl_keep_write_depth.png)

![RL Policy Behavior](figures/got_rl_policy_behavior.png)

---

## 5. Reproduction
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd phase3_rl
PYTHONPATH=. python train_compare_gsm8k.py
PYTHONPATH=. python eval_endurance_today.py
PYTHONPATH=. python plot_got_rl_results.py
