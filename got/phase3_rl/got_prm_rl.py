"""
Phase3/got_prm_rl.py
PPO-Lagrangian & GRPO Controller for Graph of Thoughts
Wired directly to:
  - Port 8100: deepseek-ai/DeepSeek-R1-Distill-Llama-8B (Policy/Generator, 32GB KV cache)
  - Port 8101: RLHFlow/Llama3.1-8B-PRM-Deepseek-Data (Process Reward Verifier, 8GB KV cache)
"""

import math
import time
import requests
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

GEN_URL = "http://localhost:8100/v1/completions"
PRM_URL = "http://localhost:8101/v1/completions"
def _get_live_model(url, fallback):
    try:
        return requests.get(url.replace("/completions", "/models"), timeout=5).json()["data"][0]["id"]
    except Exception:
        return fallback

GEN_MODEL = _get_live_model(GEN_URL, "unsloth/Llama-3.2-3B-Instruct")
PRM_MODEL = _get_live_model(PRM_URL, "RLHFlow/Llama3.1-8B-PRM-Deepseek-Data")


# ---------------------------------------------------------------------------
# 1. Lightweight Actor-Critic Policy Network (< 2 MB VRAM)
# ---------------------------------------------------------------------------
class GoTControllerPolicy(nn.Module):
    """
    Actions:
      0: Linear step (1 thought continuation)
      1: Branch (k=3 parallel thoughts at high entropy / curvature pivot)
      2: Aggregate (merge top-2 sibling thoughts)
      3: Refine / Backtrack (re-generate from highest-PRM node)
      4: Prune frontier (evict low-PRM branches to save KV budget)
      5: Terminate & emit final answer
    """
    def __init__(self, state_dim=10, action_dim=6, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic_r = nn.Linear(hidden_dim, 1)  # Expected PRM + terminal reward
        self.critic_c = nn.Linear(hidden_dim, 1)  # Expected KV + latency cost

    def forward(self, s):
        h = self.net(s)
        return self.actor(h), self.critic_r(h).squeeze(-1), self.critic_c(h).squeeze(-1)

    def sample_action(self, s_np, device="cuda"):
        s = torch.tensor(s_np, dtype=torch.float32, device=device).unsqueeze(0)
        logits, vr, vc = self.forward(s)
        dist = Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(vr.item()), float(vc.item())


# ---------------------------------------------------------------------------
# 2. GoT Environment Connected to Ports 8100 (Generator) & 8101 (PRM)
# ---------------------------------------------------------------------------
class GoTPRMReasonerEnv:
    def __init__(
        self,
        kv_budget_gb=24.0,       # Stay safely inside your 32GB (34.36GB) KV allocation on 8100
        kv_bytes_per_tok=131072, # Llama-3.1-8B GQA (8 KV heads, 32 layers, bf16 = 128 KB/tok)
        max_steps=10,
    ):
        self.kv_budget_gb = kv_budget_gb
        self.kv_bytes_per_tok = kv_bytes_per_tok
        self.max_steps = max_steps

    def generate_thought(self, prompt, max_tokens=192, temperature=0.6):
        """Calls Port 8100 with logprobs=20 to get text + top-20 entropy & varentropy."""
        t0 = time.time()
        payload = {
            "model": GEN_MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": 20,  # Matches your --max-logprobs 20 flag
            "stop": ["\n\n", "</think>"],
        }
        r = requests.post(GEN_URL, json=payload, timeout=90)
        resp = r.json()
        if "choices" not in resp:
            print(f"[vLLM 8100 Error {r.status_code}]: {resp}")
            return "", 1.0, 1.5, 0.3, 0.0, time.time() - t0
        choice = resp["choices"][0]
        text = choice["text"].strip()
        usage = resp.get("usage", {})
        prompt_toks = usage.get("prompt_tokens", 0)
        comp_toks = usage.get("completion_tokens", 1)

        top_lps = choice.get("logprobs", {}).get("top_logprobs", [])
        entropies, varentropies = [], []
        for pos_dict in top_lps:
            if not pos_dict:
                continue
            lps = np.array(list(pos_dict.values()), dtype=np.float32)
            probs = np.exp(lps)
            probs /= np.sum(probs)
            h = -np.sum(probs * np.log(probs + 1e-12))
            v = np.sum(probs * ((np.log(probs + 1e-12) + h) ** 2))
            entropies.append(h)
            varentropies.append(v)

        mean_h = float(np.mean(entropies)) if entropies else 0.8
        max_h = float(np.max(entropies)) if entropies else 1.2
        mean_v = float(np.mean(varentropies)) if varentropies else 0.3
        # Prefix caching is active on 8100, so new KV cost is dominated by newly generated tokens
        new_kv_gb = (comp_toks * self.kv_bytes_per_tok) / 1e9
        latency = time.time() - t0
        return text, mean_h, max_h, mean_v, new_kv_gb, latency

    def score_with_prm(self, question, steps_list):
        """
        Queries RLHFlow/Llama3.1-8B-PRM-Deepseek-Data on Port 8101.
        Formats the trajectory with 'ки' step markers and reads P('+') vs P('-') at the end.
        """
        formatted_steps = "\n\n".join([f"{st} ки" for st in steps_list])
        prm_prompt = (
            f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{formatted_steps}"
        )
        payload = {
            "model": PRM_MODEL,
            "prompt": prm_prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 20,  # Matches your --max-logprobs 20 flag on 8101
        }
        r = requests.post(PRM_URL, json=payload, timeout=30)
        resp = r.json()
        if "choices" not in resp:
            print(f"[vLLM 8101 Error {r.status_code}]: {resp}")
            return 0.5
        top_lps = resp["choices"][0].get("logprobs", {}).get("top_logprobs", [{}])[0]

        lp_plus = top_lps.get("+", top_lps.get(" +", -10.0))
        lp_minus = top_lps.get("-", top_lps.get(" -", -10.0))
        # Softmax over '+' and '-' tokens
        max_lp = max(lp_plus, lp_minus)
        p_plus = math.exp(lp_plus - max_lp) / (math.exp(lp_plus - max_lp) + math.exp(lp_minus - max_lp))
        return float(p_plus)

    def reset(self, question, final_verifier_fn):
        self.question = question
        self.final_verifier_fn = final_verifier_fn
        # Each frontier node is a tuple: (list_of_reasoning_steps, prm_score)
        self.frontier = [([], 0.5)]
        self.step_idx = 0
        self.cum_kv_gb = 0.0
        self.prev_h = 0.8
        self.curv_proxy = 0.0
        return self._state()

    def _state(self):
        scores = [sc for _, sc in self.frontier]
        depths = [len(steps) for steps, _ in self.frontier]
        return np.array([
            self.prev_h / 3.0,                      # Normalized Shannon entropy (exp1)
            float(self.prev_h >= 1.8),              # Entropy spike indicator (exp1)
            self.curv_proxy,                        # Semantic deflection proxy (exp2)
            float(self.curv_proxy >= 0.65),         # Pivot threshold flag (exp2)
            max(depths) / 8.0,                      # Max graph depth
            len(self.frontier) / 12.0,              # Active GoT nodes
            max(scores),                            # Best PRM step score
            float(np.mean(scores)),                 # Mean frontier PRM score
            self.cum_kv_gb / self.kv_budget_gb,     # Fraction of 24GB KV budget used
            self.step_idx / self.max_steps,         # Episode step ratio
        ], dtype=np.float32)

    def step(self, action):
        self.step_idx += 1
        prev_best_prm = max(sc for _, sc in self.frontier)
        step_kv_gb = 0.0
        step_latency = 0.0
        done = False

        # Sort frontier by PRM score descending
        self.frontier.sort(key=lambda x: x[1], reverse=True)
        best_steps, best_prm = self.frontier[0]

        if action in (0, 1):
            # Action 0: 1 continuation | Action 1: Branch k=3 parallel thoughts
            k = 3 if action == 1 else 1
            context = f"Problem: {self.question}\n" + "\n".join(best_steps) + "\nNext reasoning step:"
            for _ in range(k):
                txt, mean_h, max_h, _, kv_gb, lat = self.generate_thought(context)
                new_steps = best_steps + [txt]
                prm_sc = self.score_with_prm(self.question, new_steps)
                self.frontier.append((new_steps, prm_sc))
                step_kv_gb += kv_gb
                step_latency += lat
                self.curv_proxy = min(2.0, abs(max_h - self.prev_h))
                self.prev_h = mean_h

        elif action == 2 and len(self.frontier) >= 2:
            # Action 2: Aggregate top-2 GoT branches
            s1, _ = self.frontier[0]
            s2, _ = self.frontier[1]
            merge_prompt = (
                f"Problem: {self.question}\n"
                f"Path A: {' '.join(s1[-2:])}\n"
                f"Path B: {' '.join(s2[-2:])}\n"
                f"Synthesize the most accurate combined reasoning step:"
            )
            txt, mean_h, max_h, _, kv_gb, lat = self.generate_thought(merge_prompt)
            merged_steps = s1 + [txt]
            prm_sc = self.score_with_prm(self.question, merged_steps)
            self.frontier.append((merged_steps, prm_sc))
            step_kv_gb += kv_gb
            step_latency += lat
            self.prev_h = mean_h

        elif action == 3 and len(best_steps) >= 1:
            # Action 3: Backtrack & improve last step of best node
            trimmed = best_steps[:-1]
            context = f"Problem: {self.question}\n" + "\n".join(trimmed) + "\nRe-evaluate carefully:"
            txt, mean_h, max_h, _, kv_gb, lat = self.generate_thought(context, temperature=0.75)
            new_steps = trimmed + [txt]
            prm_sc = self.score_with_prm(self.question, new_steps)
            self.frontier.append((new_steps, prm_sc))
            step_kv_gb += kv_gb
            step_latency += lat
            self.prev_h = mean_h

        elif action == 4 and len(self.frontier) > 2:
            # Action 4: Prune bottom half of frontier to stay within KV budget
            keep = max(2, len(self.frontier) // 2)
            self.frontier = self.frontier[:keep]

        elif action == 5 or self.step_idx >= self.max_steps:
            done = True

        self.cum_kv_gb += step_kv_gb
        new_best_prm = max(sc for _, sc in self.frontier)

        # Dense PRM shaping reward + terminal ground-truth verification reward
        reward = 0.5 * (new_best_prm - prev_best_prm)
        if done:
            best_final_trace = "\n".join(max(self.frontier, key=lambda x: x[1])[0])
            is_correct = self.final_verifier_fn(best_final_trace)
            reward += 1.0 if is_correct else -0.2

        # Lagrangian cost: KV cache footprint (GB) + latency penalty
        cost = step_kv_gb + 0.05 * step_latency
        return self._state(), reward, cost, done


# ---------------------------------------------------------------------------
# 3. PPO-Lagrangian + GRPO Dual Optimizer
# ---------------------------------------------------------------------------
class LagrangianGoTOptimizer:
    def __init__(self, policy, lr=3e-4, lambda_lr=0.05, kv_cost_limit=12.0, device="cuda"):
        self.device = device
        self.policy = policy.to(device)
        self.opt = torch.optim.AdamW(self.policy.parameters(), lr=lr)
        self.lam = 0.1
        self.lambda_lr = lambda_lr
        self.cost_limit = kv_cost_limit

    def step_grpo_lagrangian(self, group_rollouts, clip_eps=0.2, epochs=4):
        """
        group_rollouts: list of K rollouts for the SAME prompt.
        Each rollout is {'steps': [(s, a, logp), ...], 'R': float, 'C': float}.
        """
        penalized = np.array([r["R"] - self.lam * r["C"] for r in group_rollouts], dtype=np.float32)
        adv_k = (penalized - penalized.mean()) / (penalized.std() + 1e-8)

        S, A, OLD_LP, ADV = [], [], [], []
        for r, adv in zip(group_rollouts, adv_k):
            for (s, a, lp) in r["steps"]:
                S.append(s)
                A.append(a)
                OLD_LP.append(lp)
                ADV.append(adv)

        S_t = torch.tensor(np.array(S), dtype=torch.float32, device=self.device)
        A_t = torch.tensor(A, dtype=torch.long, device=self.device)
        OLD_LP_t = torch.tensor(OLD_LP, dtype=torch.float32, device=self.device)
        ADV_t = torch.tensor(ADV, dtype=torch.float32, device=self.device)

        for _ in range(epochs):
            logits, _, _ = self.policy(S_t)
            dist = Categorical(logits=logits)
            lp = dist.log_prob(A_t)
            ratio = torch.exp(lp - OLD_LP_t)
            loss = -torch.min(ratio * ADV_t, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * ADV_t).mean()
            loss -= 0.01 * dist.entropy().mean()

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

        mean_cost = float(np.mean([r["C"] for r in group_rollouts]))
        self.lam = max(0.0, self.lam + self.lambda_lr * (mean_cost - self.cost_limit))
        return {"loss": float(loss.item()), "lambda": self.lam, "mean_kv_cost": mean_cost}
