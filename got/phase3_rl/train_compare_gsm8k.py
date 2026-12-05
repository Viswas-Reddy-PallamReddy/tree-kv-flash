"""
Phase3/train_compare_gsm8k.py
Trains and evaluates all 4 RL policies (GRPO, PPO-Lagrangian, RLOO-Lagrangian, DAPO-Lagrangian)
independently on GSM8K multi-step reasoning problems using live vLLM ports 8100 & 8101.
"""

import re
import time
import numpy as np
import torch
from got_prm_rl import GoTControllerPolicy, GoTPRMReasonerEnv
from benchmark_rl_policies import MultiPolicyGoTBenchmark


def load_gsm8k_problems(limit=24):
    """Loads GSM8K problems via datasets library, with a built-in fallback if offline."""
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=f"train[:{limit}]")
        problems = []
        for row in ds:
            ans = row["answer"].split("####")[-1].strip().replace(",", "")
            problems.append((row["question"], ans))
        print(f"[Dataset] Loaded {len(problems)} problems from openai/gsm8k.")
        return problems
    except Exception as e:
        print(f"[Dataset] Fallback to built-in multi-step math suite ({e}):")
        base = [
            ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?", "18"),
            ("A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?", "3"),
            ("Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?", "70000"),
            ("James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?", "540"),
            ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents?", "5"),
            ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?", "10"),
        ]
        return (base * ((limit // len(base)) + 1))[:limit]


def make_verifier(gold_num_str):
    def verify(trace_text):
        # Extract numbers and check if exact gold answer appears in final reasoning step
        nums = re.findall(r"-?\d+(?:\.\d+)?", trace_text.replace(",", ""))
        return gold_num_str in nums[-3:] if nums else False
    return verify


def train_and_evaluate(num_train=16, num_eval=8, K=4, cost_limit=1.2):
    all_data = load_gsm8k_problems(limit=num_train + num_eval)
    train_set = all_data[:num_train]
    eval_set = all_data[num_train:]

    env = GoTPRMReasonerEnv(max_steps=8)
    base_policy = GoTControllerPolicy()
    bench = MultiPolicyGoTBenchmark(base_policy, lr=5e-4, lambda_lr=0.05, cost_limit=cost_limit)

    update_fns = {
        "GRPO": bench.update_grpo,
        "PPO_Lag": bench.update_ppo_lagrangian,
        "RLOO_Lag": bench.update_rloo,
        "DAPO_Lag": bench.update_dapo,
    }

    print(f"\n=== Training All 4 RL Policies ({num_train} problems x K={K} rollouts, cost_limit={cost_limit}) ===")
    t0 = time.time()

    for idx, (q, gold) in enumerate(train_set):
        verifier = make_verifier(gold)
        row_logs = []
        for name in ["GRPO", "PPO_Lag", "RLOO_Lag", "DAPO_Lag"]:
            # Each policy collects its OWN on-policy rollouts
            group = bench.collect_group_rollouts(env, bench.models[name], q, verifier, K=K)
            stats = update_fns[name](group)
            solved = sum(1 for g in group if g["R"] > 0.7)
            row_logs.append(f"{name}: {solved}/{K} solved (C={stats['mean_cost']:.2f}, λ={stats['lambda']:.2f})")
        print(f"[Train {idx+1:02d}/{num_train}] " + " | ".join(row_logs))

    print(f"\nTraining finished in {time.time() - t0:.1f}s. Running Held-Out Evaluation ({num_eval} problems)...")
    print("=" * 78)
    print(f"{'RL Policy':<16}{'Eval Accuracy':<18}{'Avg KV/Lat Cost':<20}{'Final Lambda (λ)'}")
    print("-" * 78)

    for name in ["GRPO", "PPO_Lag", "RLOO_Lag", "DAPO_Lag"]:
        correct, costs = 0, []
        for q, gold in eval_set:
            verifier = make_verifier(gold)
            group = bench.collect_group_rollouts(env, bench.models[name], q, verifier, K=1)
            if group[0]["R"] > 0.7:
                correct += 1
            costs.append(group[0]["C"])
        acc = (correct / len(eval_set)) * 100.0
        print(f"{name:<16}{acc:>6.1f}% ({correct}/{len(eval_set)})   {np.mean(costs):<20.4f}{bench.lambdas[name]:.4f}")
        torch.save(bench.models[name].state_dict(), f"ckpt_{name.lower()}.pt")
    print("=" * 78)


if __name__ == "__main__":
    # Start with 12 train + 6 eval problems (~3-5 mins on your GB10)
    train_and_evaluate(num_train=12, num_eval=6, K=4, cost_limit=1.2)
