"""
Phase3/benchmark_rl_policies.py
Compares 4 Constrained RL Policies on the exact same GoT + PRM Environment:
  1. GRPO-Lagrangian
  2. PPO-Lagrangian (Dual-Critic GAE)
  3. RLOO-Lagrangian (Leave-One-Out Baseline)
  4. DAPO-Lagrangian (Asymmetric Clipping + Step-Level Normalization + Dynamic Filter)
"""

import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from got_prm_rl import GoTControllerPolicy, GoTPRMReasonerEnv


class MultiPolicyGoTBenchmark:
    def __init__(self, base_policy, lr=3e-4, lambda_lr=0.05, cost_limit=0.65, device="cuda"):
        self.device = device
        self.lr = lr
        self.lambda_lr = lambda_lr
        self.cost_limit = cost_limit

        # Create 4 identical clones of the initial policy weights for a fair apples-to-apples test
        self.models = {
            name: copy.deepcopy(base_policy).to(device)
            for name in ["GRPO", "PPO_Lag", "RLOO_Lag", "DAPO_Lag"]
        }
        self.optimizers = {
            name: torch.optim.AdamW(m.parameters(), lr=lr)
            for name, m in self.models.items()
        }
        self.lambdas = {name: 0.1 for name in self.models}

    def _masked_sample(self, policy, state_np, step_idx, frontier_len):
        """Prevents trivial 0-token premature stops before at least 1 reasoning step."""
        s = torch.tensor(state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, vr, vc = policy(s)
        mask = torch.zeros_like(logits)
        if step_idx < 1 or frontier_len <= 1:
            mask[0, 4] = -1e9  # Mask Prune when nothing to prune
            mask[0, 5] = -1e9  # Mask Stop before generating any thought
        dist = Categorical(logits=logits + mask)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(vr.item()), float(vc.item())

    def collect_group_rollouts(self, env, policy, question, verifier_fn, K=4):
        """Collects K trajectories on the same prompt with full step-level reward/cost traces."""
        group = []
        for _ in range(K):
            s = env.reset(question, verifier_fn)
            steps = []
            done = False
            while not done:
                a, lp, vr, vc = self._masked_sample(policy, s, env.step_idx, len(env.frontier))
                ns, r, c, done = env.step(a)
                steps.append({"s": s, "a": a, "logp": lp, "r": r, "c": c, "vr": vr, "vc": vc})
                s = ns
            tot_r = sum(st["r"] for st in steps)
            tot_c = sum(st["c"] for st in steps)
            group.append({"steps": steps, "R": tot_r, "C": tot_c})
        return group

    def _update_dual_lambda(self, name, mean_cost):
        self.lambdas[name] = max(0.0, self.lambdas[name] + self.lambda_lr * (mean_cost - self.cost_limit))

    # -----------------------------------------------------------------------
    # Policy 1: GRPO-Lagrangian
    # -----------------------------------------------------------------------
    def update_grpo(self, group, clip_eps=0.2, epochs=4):
        name = "GRPO"
        lam = self.lambdas[name]
        scores = np.array([g["R"] - lam * g["C"] for g in group], dtype=np.float32)
        advs_k = (scores - scores.mean()) / (scores.std() + 1e-8)

        S, A, OLD_LP, ADV = [], [], [], []
        for g, adv in zip(group, advs_k):
            for st in g["steps"]:
                S.append(st["s"]); A.append(st["a"]); OLD_LP.append(st["logp"]); ADV.append(adv)

        S_t = torch.tensor(np.array(S), dtype=torch.float32, device=self.device)
        A_t = torch.tensor(A, dtype=torch.long, device=self.device)
        OLD_LP_t = torch.tensor(OLD_LP, dtype=torch.float32, device=self.device)
        ADV_t = torch.tensor(ADV, dtype=torch.float32, device=self.device)

        for _ in range(epochs):
            logits, _, _ = self.models[name](S_t)
            dist = Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(A_t) - OLD_LP_t)
            loss = -torch.min(ratio * ADV_t, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * ADV_t).mean()
            loss -= 0.01 * dist.entropy().mean()
            self.optimizers[name].zero_grad(); loss.backward(); self.optimizers[name].step()

        mean_c = float(np.mean([g["C"] for g in group]))
        self._update_dual_lambda(name, mean_c)
        return {"loss": float(loss.item()), "lambda": self.lambdas[name], "mean_cost": mean_c}

    # -----------------------------------------------------------------------
    # Policy 2: PPO-Lagrangian (Dual-Critic with Stepwise GAE)
    # -----------------------------------------------------------------------
    def update_ppo_lagrangian(self, group, gamma=0.99, gae_lam=0.95, clip_eps=0.2, epochs=4):
        name = "PPO_Lag"
        lam = self.lambdas[name]
        S, A, OLD_LP, RET_R, RET_C, ADV = [], [], [], [], [], []

        for g in group:
            steps = g["steps"]
            T = len(steps)
            gae_r, gae_c = 0.0, 0.0
            adv_r_list, adv_c_list = [0.0] * T, [0.0] * T
            for t in reversed(range(T)):
                next_vr = steps[t + 1]["vr"] if t + 1 < T else 0.0
                next_vc = steps[t + 1]["vc"] if t + 1 < T else 0.0
                delta_r = steps[t]["r"] + gamma * next_vr - steps[t]["vr"]
                delta_c = steps[t]["c"] + gamma * next_vc - steps[t]["vc"]
                gae_r = delta_r + gamma * gae_lam * gae_r
                gae_c = delta_c + gamma * gae_lam * gae_c
                adv_r_list[t] = gae_r
                adv_c_list[t] = gae_c

            for t in range(T):
                S.append(steps[t]["s"])
                A.append(steps[t]["a"])
                OLD_LP.append(steps[t]["logp"])
                RET_R.append(adv_r_list[t] + steps[t]["vr"])
                RET_C.append(adv_c_list[t] + steps[t]["vc"])
                ADV.append(adv_r_list[t] - lam * adv_c_list[t])

        S_t = torch.tensor(np.array(S), dtype=torch.float32, device=self.device)
        A_t = torch.tensor(A, dtype=torch.long, device=self.device)
        OLD_LP_t = torch.tensor(OLD_LP, dtype=torch.float32, device=self.device)
        RET_R_t = torch.tensor(RET_R, dtype=torch.float32, device=self.device)
        RET_C_t = torch.tensor(RET_C, dtype=torch.float32, device=self.device)
        ADV_t = torch.tensor(ADV, dtype=torch.float32, device=self.device)
        ADV_t = (ADV_t - ADV_t.mean()) / (ADV_t.std() + 1e-8)

        for _ in range(epochs):
            logits, vr_pred, vc_pred = self.models[name](S_t)
            dist = Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(A_t) - OLD_LP_t)
            p_loss = -torch.min(ratio * ADV_t, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * ADV_t).mean()
            v_loss = F.mse_loss(vr_pred, RET_R_t) + F.mse_loss(vc_pred, RET_C_t)
            loss = p_loss + 0.5 * v_loss - 0.01 * dist.entropy().mean()
            self.optimizers[name].zero_grad(); loss.backward(); self.optimizers[name].step()

        mean_c = float(np.mean([g["C"] for g in group]))
        self._update_dual_lambda(name, mean_c)
        return {"loss": float(loss.item()), "lambda": self.lambdas[name], "mean_cost": mean_c}

    # -----------------------------------------------------------------------
    # Policy 3: RLOO-Lagrangian (REINFORCE Leave-One-Out, Unbiased Baseline)
    # -----------------------------------------------------------------------
    def update_rloo(self, group, epochs=2):
        name = "RLOO_Lag"
        lam = self.lambdas[name]
        K = len(group)
        scores = np.array([g["R"] - lam * g["C"] for g in group], dtype=np.float32)
        total_score = scores.sum()
        # Leave-one-out baseline avoids std-division blowup when rewards are close
        advs_k = np.array([scores[k] - (total_score - scores[k]) / max(1, K - 1) for k in range(K)])

        S, A, ADV = [], [], []
        for g, adv in zip(group, advs_k):
            for st in g["steps"]:
                S.append(st["s"]); A.append(st["a"]); ADV.append(adv)

        S_t = torch.tensor(np.array(S), dtype=torch.float32, device=self.device)
        A_t = torch.tensor(A, dtype=torch.long, device=self.device)
        ADV_t = torch.tensor(ADV, dtype=torch.float32, device=self.device)

        for _ in range(epochs):
            logits, _, _ = self.models[name](S_t)
            dist = Categorical(logits=logits)
            loss = -(dist.log_prob(A_t) * ADV_t).mean() - 0.01 * dist.entropy().mean()
            self.optimizers[name].zero_grad(); loss.backward(); self.optimizers[name].step()

        mean_c = float(np.mean([g["C"] for g in group]))
        self._update_dual_lambda(name, mean_c)
        return {"loss": float(loss.item()), "lambda": self.lambdas[name], "mean_cost": mean_c}

    # -----------------------------------------------------------------------
    # Policy 4: DAPO-Lagrangian (Asymmetric Clipping + Dynamic Zero-Variance Filter)
    # -----------------------------------------------------------------------
    def update_dapo(self, group, eps_low=0.2, eps_high=0.28, epochs=4):
        name = "DAPO_Lag"
        lam = self.lambdas[name]
        scores = np.array([g["R"] - lam * g["C"] for g in group], dtype=np.float32)

        # Dynamic Sampling Filter: skip degenerate groups where all rollouts have identical outcomes
        if scores.std() < 1e-4:
            return {"loss": 0.0, "lambda": lam, "mean_cost": float(np.mean([g["C"] for g in group])), "skipped": True}

        advs_k = (scores - scores.mean()) / (scores.std() + 1e-8)
        S, A, OLD_LP, ADV = [], [], [], []
        for g, adv in zip(group, advs_k):
            for st in g["steps"]:
                S.append(st["s"]); A.append(st["a"]); OLD_LP.append(st["logp"]); ADV.append(adv)

        S_t = torch.tensor(np.array(S), dtype=torch.float32, device=self.device)
        A_t = torch.tensor(A, dtype=torch.long, device=self.device)
        OLD_LP_t = torch.tensor(OLD_LP, dtype=torch.float32, device=self.device)
        ADV_t = torch.tensor(ADV, dtype=torch.float32, device=self.device)

        for _ in range(epochs):
            logits, _, _ = self.models[name](S_t)
            dist = Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(A_t) - OLD_LP_t)
            # Asymmetric Clip-Higher (eps_high=0.28) encourages rare exploratory GoT merges
            clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            loss = -torch.min(ratio * ADV_t, clipped * ADV_t).mean()
            self.optimizers[name].zero_grad(); loss.backward(); self.optimizers[name].step()

        mean_c = float(np.mean([g["C"] for g in group]))
        self._update_dual_lambda(name, mean_c)
        return {"loss": float(loss.item()), "lambda": self.lambdas[name], "mean_cost": mean_c}


if __name__ == "__main__":
    env = GoTPRMReasonerEnv()
    base = GoTControllerPolicy()
    bench = MultiPolicyGoTBenchmark(base, cost_limit=0.65)

    q = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"
    verifier = lambda txt: "0.05" in txt or "5 cents" in txt

    # Collect one shared group of K=4 rollouts so all 4 policies update on the exact same trajectories
    shared_group = bench.collect_group_rollouts(env, bench.models["GRPO"], q, verifier, K=4)
    for i, g in enumerate(shared_group):
        print(f"Shared Rollout {i}: steps={len(g['steps'])}, R={g['R']:.3f}, KV_cost={g['C']:.4f}")

    print("\n--- Policy Comparison on Identical Trajectory Batch ---")
    print("1. GRPO-Lagrangian :", bench.update_grpo(shared_group))
    print("2. PPO-Lagrangian  :", bench.update_ppo_lagrangian(shared_group))
    print("3. RLOO-Lagrangian :", bench.update_rloo(shared_group))
    print("4. DAPO-Lagrangian :", bench.update_dapo(shared_group))
