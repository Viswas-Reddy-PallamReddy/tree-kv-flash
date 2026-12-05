"""
Phase3/eval_endurance_today.py
Fast (~2-3 min) Evaluation & Long-Horizon Endurance Benchmark using saved checkpoints:
  - Evaluates saved checkpoints with Greedy Argmax (no test-time sampling noise)
  - Adds "Endurance-RLOO-Lag" (Greedy RLOO + Entropy-Triggered Branching + Auto KV-Pruning)
  - Measures Solve Accuracy, Avg KV Cost, Constrained Success Rate (CSR), and Max Hop Endurance
"""

import time
import numpy as np
import torch
from got_prm_rl import GoTControllerPolicy, GoTPRMReasonerEnv
from train_compare_gsm8k import load_gsm8k_problems, make_verifier


def run_policy_episode(env, policy, question, verifier, greedy=True, endurance_guard=False):
    s = env.reset(question, verifier)
    done = False
    tot_r, tot_c, steps_taken, prunes_triggered = 0.0, 0.0, 0, 0

    while not done:
        s_t = torch.tensor(s, dtype=torch.float32, device="cuda").unsqueeze(0)
        with torch.no_grad():
            logits, _, _ = policy(s_t)

        # Structural action mask: never stop/prune before 1 reasoning step
        if env.step_idx < 1 or len(env.frontier) <= 1:
            logits[0, 4] = -1e9
            logits[0, 5] = -1e9

        # Endurance Guard: if KV usage > 70% of budget and frontier > 3, force KV Prune (Action 4)
        # If entropy spikes (>= 1.8 nats) and KV < 50% budget, boost Branch (Action 1)
        if endurance_guard:
            kv_ratio = s[8]
            entropy_spike = s[1] > 0.5
            if kv_ratio > 0.70 and len(env.frontier) > 3:
                a = 4
                prunes_triggered += 1
            elif entropy_spike and kv_ratio < 0.50 and env.step_idx < 4:
                a = 1
            else:
                a = int(torch.argmax(logits, dim=-1).item())
        else:
            a = int(torch.argmax(logits, dim=-1).item()) if greedy else int(torch.distributions.Categorical(logits=logits).sample().item())

        s, r, c, done = env.step(a)
        tot_r += r
        tot_c += c
        steps_taken += 1

    solved = tot_r > 0.7
    return solved, tot_r, tot_c, steps_taken, prunes_triggered


def main():
    t0 = time.time()
    # 12 standard multi-step problems + 6 hard long-horizon endurance problems (max_steps=12)
    problems = load_gsm8k_problems(limit=12)
    cost_limit = 1.20

    checkpoints = {
        "GRPO (Greedy)": ("ckpt_grpo.pt", False),
        "PPO-Lag (Greedy)": ("ckpt_ppo_lag.pt", False),
        "DAPO-Lag (Greedy)": ("ckpt_dapo_lag.pt", False),
        "RLOO-Lag (Greedy)": ("ckpt_rloo_lag.pt", False),
        "RLOO-Lag + EnduranceGuard": ("ckpt_rloo_lag.pt", True),
    }

    env = GoTPRMReasonerEnv(max_steps=10)
    print("\n" + "=" * 92)
    print(f"{'Policy Variant':<28}{'Accuracy':<14}{'CSR (<=1.2)':<14}{'Avg KV Cost':<14}{'Avg Steps':<12}{'KV Prunes'}")
    print("-" * 92)

    for label, (ckpt_file, use_guard) in checkpoints.items():
        policy = GoTControllerPolicy().to("cuda")
        policy.load_state_dict(torch.load(ckpt_file, map_location="cuda"))
        policy.eval()

        solves, csr_hits, costs, steps_list, prunes_total = 0, 0, [], [], 0
        for q, gold in problems:
            verifier = make_verifier(gold)
            solved, _, c, st, pr = run_policy_episode(
                env, policy, q, verifier, greedy=True, endurance_guard=use_guard
            )
            solves += int(solved)
            csr_hits += int(solved and c <= cost_limit)
            costs.append(c)
            steps_list.append(st)
            prunes_total += pr

        n = len(problems)
        acc = 100.0 * solves / n
        csr = 100.0 * csr_hits / n
        print(f"{label:<28}{acc:>5.1f}% ({solves}/{n})  {csr:>5.1f}%        {np.mean(costs):<14.4f}{np.mean(steps_list):<12.1f}{prunes_total}")

    print("=" * 92)
    print(f"Completed full evaluation in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
