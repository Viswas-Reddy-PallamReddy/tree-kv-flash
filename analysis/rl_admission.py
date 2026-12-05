"""RL flash-admission study on our traces: at every KV eviction, WRITE the span to flash or DROP it.

Input: spans csvs from census_prefix_replay.py (one row per evicted span, with what the controller knew at eviction time and
whether the span came back). Any workload works: e6 tree search, and E3 beam / E2 DeepConf via census_adapt_beam_deepconf.py.

Decision: at each eviction (time order within one problem = one episode), action 1 = write once to flash,
0 = drop (recompute if it ever comes back). Flash admission does not change which blocks the GPU pool evicts, so the
only state coupling is the flash write budget: a drive-writes-per-day budget (--dwpd x --drive-tb, scaled to the
episode's duration); writes beyond it are refused (forced drop).

Reward (endurance first): r = lambda * seconds_saved - GB_written
  GB_written    bytes the action writes to flash (the endurance cost), in GB
  seconds_saved if written AND it comes back: back_tokens x (recompute s/token - reload s/token)
  lambda        GB of flash writes one GPU-second of recompute is worth. Default from prices (assumed):
                device $/s / wear $/GB. Sweep --lams to trace the endurance-vs-recompute Pareto front.
  Pure endurance (lambda = 0) is maximised by never writing; lambda is what makes the problem non-trivial.

Policies
  baselines   never (endurance max), always (write-through / write-on-evict), hit>=2, idle-age hazard (Gandalf-style
              history estimate fitted on train), oracle (knows the future; greedy by saving/byte under the budget)
  caching-literature (learned, adapted to admission)
    cacheus   LeCaR/Cacheus-style online regret learner: Hedge over experts {always, never, hit>=2, value-top-half},
              weights updated from each span's realised reward (as cited in 2609.07566)
    parrot    imitation of the oracle (Parrot, 2006.16239): MLP trained on oracle actions, acts greedily
    rlcache   RLCache-style (1909.13839) tabular Q-learning over discretised state, epsilon-greedy
  general RL (MLP on the same features)
    dqn       double DQN with replay and a target network
    ppo       actor-critic PPO with GAE
    grpo      Group Relative Policy Optimization (2402.03300): no critic; G sampled action sequences per episode,
              advantage = (return - group mean) / group std, PPO-clip + KL to a reference policy
Train/test: split by problem (hash), --test-frac held out. Reported on test: GB written (and drive life at that
rate), recompute seconds saved, share of the oracle's saving, reward, refused writes.

Usage: python rl_admission.py runs/adapted/rq1_e3_llama_spans.csv runs/e6/rq1_w1_spans.csv
       [--pool 8192] [--lams 0.1,0.34,1,3] [--dwpd 1 --drive-tb 2] [--prefill-tok-s 4000 --reload-gbps 3]
       [--policies all] [--iters 150] [--out rl.json]
"""
import argparse
import csv
import json
import math
import random
import zlib
from collections import defaultdict

import numpy as np

BPT = {"llama_3_2_3b": 114688, "gemma_4_e4b": 22184, "r1_distill_llama_8b": 131072, "deepseek_r1": 131072,
       "llama_3_1_8b": 131072}
FEATS = ["log_tokens", "depth_k", "log_idle", "hit", "N", "Q", "closed", "rank_frac", "log_open", "budget_left",
         "time_frac"]


def bpt_of(run):
    r = run.lower()
    for k, v in BPT.items():
        if k in r:
            return v
    raise SystemExit(f"unknown bytes/token for run {run}; add it to BPT")


def fnum(x, d=0.0):
    try:
        return float(x) if x not in ("", None, "None") else d
    except ValueError:
        return d


def load_episodes(paths, pool, rc_tok_s, reload_gbps):
    eps = defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            if pool and int(r["pool_tokens"]) != pool:
                continue
            b = bpt_of(r["run"])
            tok = int(r["tokens"])
            back = int(r["back_tokens"]) if int(r["came_back"]) else 0
            rc, ld = 1.0 / rc_tok_s, b / (reload_gbps * 1e9)
            n_open = fnum(r["n_open"], 1)
            eps[(r["run"], r["pool_tokens"], r["problem"])].append({
                "t": fnum(r["t_evict"]), "t_res": fnum(r["t_evict"]) + fnum(r["pause_s"], 1e9),
                "gb": tok * b / 1e9, "save_s": back * max(0.0, rc - ld),
                "back": back > 0,
                "x": [math.log1p(tok), fnum(r["depth_tokens"]) / 1e4, math.log1p(fnum(r["idle_age_s"])),
                      fnum(r["hit_count"]), math.log1p(fnum(r["N"])), fnum(r["Q"], fnum(r["value"])),
                      1.0 if r["closed"] in ("True", "1") else 0.0,
                      fnum(r["open_value_rank"], n_open) / max(1.0, n_open), math.log1p(n_open)]})
    out = []
    for k, v in eps.items():
        v.sort(key=lambda s: s["t"])
        dur = max(1.0, v[-1]["t"] - v[0]["t"])
        out.append({"key": k, "spans": v, "dur": dur, "t0": v[0]["t"]})
    return out


class Env:
    def __init__(self, ep, lam, budget_gb):
        self.ep, self.lam, self.budget = ep, lam, budget_gb

    def reset(self):
        self.i, self.used = 0, 0.0
        return self.obs()

    def obs(self):
        s = self.ep["spans"][self.i]
        bl = 1.0 - self.used / self.budget if self.budget > 0 else 0.0
        return np.array(s["x"] + [bl, (s["t"] - self.ep["t0"]) / self.ep["dur"]], dtype=np.float32)

    def step(self, a):
        s = self.ep["spans"][self.i]
        refused = False
        if a == 1 and self.used + s["gb"] > self.budget:
            a, refused = 0, True
        r = (self.lam * s["save_s"] - s["gb"]) if a == 1 else 0.0
        if a == 1:
            self.used += s["gb"]
        self.i += 1
        done = self.i >= len(self.ep["spans"])
        return (None if done else self.obs()), r, done, {"a": a, "refused": refused, "gb": s["gb"] if a else 0.0,
                                                          "save": s["save_s"] if a else 0.0}


def run_policy(act, ep, lam, budget):
    env = Env(ep, lam, budget)
    o, tot = env.reset(), {"R": 0.0, "gb": 0.0, "save": 0.0, "refused": 0}
    done = False
    while not done:
        s = ep["spans"][env.i]
        a = act(o, s)
        o, r, done, inf = env.step(a)
        tot["R"] += r
        tot["gb"] += inf["gb"]
        tot["save"] += inf["save"]
        tot["refused"] += inf["refused"]
    return tot


def oracle_actions(ep, lam, budget):
    order = sorted(range(len(ep["spans"])), key=lambda i: -(ep["spans"][i]["save_s"] / max(1e-12, ep["spans"][i]["gb"])))
    acts, used = [0] * len(ep["spans"]), 0.0
    for i in order:
        s = ep["spans"][i]
        if lam * s["save_s"] > s["gb"] and used + s["gb"] <= budget:
            acts[i], used = 1, used + s["gb"]
    return acts


# ----------------------------------------------------------------------------------------------- learned policies
def mlp(nin, nout, h=64):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(nin, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, nout))


def norm_stats(train):
    X = np.array([s["x"] + [0.5, 0.5] for ep in train for s in ep["spans"]], dtype=np.float32)
    return X.mean(0), X.std(0) + 1e-6


def train_parrot(train, lam, budget_of, mu, sd, iters):
    import torch
    X, Y = [], []
    for ep in train:
        acts = oracle_actions(ep, lam, budget_of(ep))
        env = Env(ep, lam, budget_of(ep))
        o = env.reset()
        for a in acts:
            X.append((o - mu) / sd)
            Y.append(a)
            o, _, done, _ = env.step(a)
            if done:
                break
    X, Y = torch.tensor(np.array(X)), torch.tensor(Y, dtype=torch.float32)
    net = mlp(X.shape[1], 1)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    pw = torch.tensor(max(1.0, float((Y == 0).sum()) / max(1.0, float(Y.sum()))))
    for _ in range(iters):
        idx = torch.randint(0, len(X), (min(4096, len(X)),))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[idx]).squeeze(-1), Y[idx], pos_weight=pw)
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda o, s: int(net(torch.tensor((o - mu) / sd)).item() > 0)


def train_rlcache(train, lam, budget_of, iters, rng):
    def disc(o):
        return (min(4, int(o[2])), min(3, int(o[3])), min(3, int(o[7] * 4)), min(3, int(max(0.0, o[9]) * 4)),
                int(o[6]))
    Q = defaultdict(lambda: [0.0, 0.0])
    eps, alpha, gamma = 0.3, 0.1, 0.9
    for it in range(iters):
        ep = rng.choice(train)
        env = Env(ep, lam, budget_of(ep))
        o, done = env.reset(), False
        while not done:
            k = disc(o)
            a = rng.randrange(2) if rng.random() < eps else int(Q[k][1] > Q[k][0])
            o2, r, done, inf = env.step(a)
            a = inf["a"]
            tgt = r + (0.0 if done else gamma * max(Q[disc(o2)]))
            Q[k][a] += alpha * (tgt - Q[k][a])
            o = o2
        eps = max(0.02, eps * 0.99)
    return lambda o, s: int(Q[disc(o)][1] > Q[disc(o)][0])


def train_dqn(train, lam, budget_of, mu, sd, iters, rng):
    import torch
    q, tq = mlp(len(FEATS), 2), mlp(len(FEATS), 2)
    tq.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), 1e-3)
    buf, eps, gamma = [], 1.0, 0.9
    for it in range(iters):
        ep = rng.choice(train)
        env = Env(ep, lam, budget_of(ep))
        o, done = env.reset(), False
        while not done:
            x = (o - mu) / sd
            a = rng.randrange(2) if rng.random() < eps else int(q(torch.tensor(x)).argmax())
            o2, r, done, inf = env.step(a)
            buf.append((x, inf["a"], r, None if done else (o2 - mu) / sd))
            o = o2
        buf = buf[-50000:]
        for _ in range(8):
            b = rng.sample(buf, min(256, len(buf)))
            X = torch.tensor(np.array([t[0] for t in b]))
            A = torch.tensor([t[1] for t in b])
            R = torch.tensor([t[2] for t in b], dtype=torch.float32)
            nd = [i for i, t in enumerate(b) if t[3] is not None]
            tgt = R.clone()
            if nd:
                X2 = torch.tensor(np.array([b[i][3] for i in nd]))
                with torch.no_grad():
                    a2 = q(X2).argmax(1)                               # double DQN: online picks, target evaluates
                    tgt[nd] += gamma * tq(X2).gather(1, a2[:, None]).squeeze(1)
            loss = torch.nn.functional.smooth_l1_loss(q(X).gather(1, A[:, None]).squeeze(1), tgt)
            opt.zero_grad(); loss.backward(); opt.step()
        if it % 10 == 0:
            tq.load_state_dict(q.state_dict())
        eps = max(0.05, eps * 0.97)
    return lambda o, s: int(q(torch.tensor((o - mu) / sd)).argmax())


def rollout(pi, ep, lam, budget, mu, sd, greedy=False):
    import torch
    env = Env(ep, lam, budget)
    o, done = env.reset(), False
    X, A, R, LP = [], [], [], []
    while not done:
        x = torch.tensor((o - mu) / sd)
        with torch.no_grad():
            logits = pi(x)
        dist = torch.distributions.Categorical(logits=logits)
        a = int(logits.argmax()) if greedy else int(dist.sample())
        o, r, done, inf = env.step(a)
        X.append(x); A.append(inf["a"]); R.append(r); LP.append(float(dist.log_prob(torch.tensor(inf["a"]))))
    return X, A, R, LP


def train_ppo(train, lam, budget_of, mu, sd, iters, rng, gamma=0.95, lamg=0.9):
    import torch
    pi, v = mlp(len(FEATS), 2), mlp(len(FEATS), 1)
    opt = torch.optim.Adam(list(pi.parameters()) + list(v.parameters()), 1e-3)
    for it in range(iters):
        batch = []
        for ep in rng.sample(train, min(8, len(train))):
            X, A, R, LP = rollout(pi, ep, lam, budget_of(ep), mu, sd)
            Xs = torch.stack(X)
            with torch.no_grad():
                V = v(Xs).squeeze(-1).tolist() + [0.0]
            adv, g = [0.0] * len(R), 0.0
            for t in reversed(range(len(R))):
                d = R[t] + gamma * V[t + 1] - V[t]
                g = d + gamma * lamg * g
                adv[t] = g
            ret = [a + vv for a, vv in zip(adv, V[:-1])]
            batch.append((Xs, torch.tensor(A), torch.tensor(LP), torch.tensor(adv), torch.tensor(ret)))
        X = torch.cat([b[0] for b in batch]); A = torch.cat([b[1] for b in batch]); LP = torch.cat([b[2] for b in batch])
        ADV = torch.cat([b[3] for b in batch]).float(); RET = torch.cat([b[4] for b in batch]).float()
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(4):
            lp = torch.distributions.Categorical(logits=pi(X)).log_prob(A)
            ratio = torch.exp(lp - LP)
            loss = -torch.min(ratio * ADV, ratio.clamp(0.8, 1.2) * ADV).mean() \
                + 0.5 * ((v(X).squeeze(-1) - RET) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda o, s: int(pi(torch.tensor((o - mu) / sd)).argmax())


def train_grpo(train, lam, budget_of, mu, sd, iters, rng, G=8, beta=0.02):
    import copy
    import torch
    pi = mlp(len(FEATS), 2)
    ref = copy.deepcopy(pi)
    opt = torch.optim.Adam(pi.parameters(), 1e-3)
    for it in range(iters):
        X_all, A_all, LP_all, ADV_all = [], [], [], []
        for ep in rng.sample(train, min(4, len(train))):
            group = [rollout(pi, ep, lam, budget_of(ep), mu, sd) for _ in range(G)]   # same episode, G samples
            rets = np.array([sum(g[2]) for g in group])
            adv = (rets - rets.mean()) / (rets.std() + 1e-8)                        # group-relative, no critic
            for (X, A, R, LP), ad in zip(group, adv):
                X_all.append(torch.stack(X)); A_all.append(torch.tensor(A)); LP_all.append(torch.tensor(LP))
                ADV_all.append(torch.full((len(A),), float(ad)))
        X = torch.cat(X_all); A = torch.cat(A_all); LP = torch.cat(LP_all); ADV = torch.cat(ADV_all)
        for _ in range(4):
            logits = pi(X)
            lp = torch.distributions.Categorical(logits=logits).log_prob(A)
            ratio = torch.exp(lp - LP)
            with torch.no_grad():
                rlog = torch.log_softmax(ref(X), -1)
            kl = (torch.softmax(logits, -1) * (torch.log_softmax(logits, -1) - rlog)).sum(-1).mean()
            loss = -torch.min(ratio * ADV, ratio.clamp(0.8, 1.2) * ADV).mean() + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
        if it % 20 == 19:
            ref.load_state_dict(pi.state_dict())
    return lambda o, s: int(pi(torch.tensor((o - mu) / sd)).argmax())


class Cacheus:
    """LeCaR/Cacheus-style Hedge over admission experts; online: the weights keep updating on the test stream."""
    EXPERTS = {"always": lambda o, s: 1, "never": lambda o, s: 0, "hit2": lambda o, s: int(s["x"][3] >= 2),
               "value_top": lambda o, s: int(s["x"][7] <= 0.5)}

    def __init__(self, lam, eta=0.5):
        self.w = {k: 1.0 for k in self.EXPERTS}
        self.lam, self.eta = lam, eta
        self.rng = random.Random(1)
        self.pending = []                                      # (time the outcome is known, per-expert reward)

    def act(self, o, s):
        # apply only outcomes already revealed by now: a span's fate is known when it comes back, else at problem end
        now, keep = s["t"], []
        for t_res, rs in self.pending:
            if t_res <= now:
                for k, r in rs.items():
                    self.w[k] *= math.exp(self.eta * max(-5.0, min(5.0, r)))
            else:
                keep.append((t_res, rs))
        self.pending = keep
        z = max(self.w.values())
        self.w = {k: max(1e-6, v / z) for k, v in self.w.items()}
        tot = sum(self.w.values())
        pick = self.rng.choices(list(self.w), weights=[self.w[k] / tot for k in self.w])[0]
        self.pending.append((s["t_res"], {k: ((self.lam * s["save_s"] - s["gb"]) if f(o, s) else 0.0)
                                          for k, f in self.EXPERTS.items()}))
        return self.EXPERTS[pick](o, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spans", nargs="+")
    ap.add_argument("--pool", type=int, default=0, help="only spans from this pool size (tokens); 0 = all")
    ap.add_argument("--lams", default="0.34", help="GB of writes one GPU-second is worth; default from prices")
    ap.add_argument("--dwpd", type=float, default=1.0)
    ap.add_argument("--drive-tb", type=float, default=2.0)
    ap.add_argument("--prefill-tok-s", type=float, default=4000.0, help="assumed until E1 measures it")
    ap.add_argument("--reload-gbps", type=float, default=3.0, help="assumed until E1 measures it")
    ap.add_argument("--policies", default="all")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    import torch
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    eps = load_episodes(a.spans, a.pool, a.prefill_tok_s, a.reload_gbps)
    test = [e for e in eps if (zlib.crc32(e["key"][2].encode()) % 1000) / 1000 < a.test_frac]
    train = [e for e in eps if e not in test]
    budget_of = lambda ep: a.dwpd * a.drive_tb * 1e3 * ep["dur"] / 86400      # GB allowed in this episode
    mu, sd = norm_stats(train)
    n_sp = sum(len(e["spans"]) for e in test)
    back = sum(s["back"] for e in test for s in e["spans"])
    print(f"{len(train)} train / {len(test)} test episodes; test spans {n_sp}, came back {back} ({back / max(1, n_sp):.2%}); "
          f"budget {a.dwpd} DWPD x {a.drive_tb} TB; recompute {a.prefill_tok_s:.0f} tok/s, reload {a.reload_gbps} GB/s [assumed]")
    want = None if a.policies == "all" else set(a.policies.split(","))
    results = []
    for lam in [float(x) for x in a.lams.split(",")]:
        pols = {"never": lambda o, s: 0, "always": lambda o, s: 1, "hit2": lambda o, s: int(s["x"][3] >= 2)}
        # Gandalf-style idle-age hazard: P(comes back | idle-age bin), fitted on train
        bins = defaultdict(lambda: [0, 0])
        for ep in train:
            for s in ep["spans"]:
                b = bins[int(s["x"][2] * 2)]
                b[0] += s["back"]; b[1] += 1
        mean_save = defaultdict(float)
        for ep in train:
            for s in ep["spans"]:
                if s["back"]:
                    mean_save[int(s["x"][2] * 2)] += s["save_s"] / max(1, bins[int(s["x"][2] * 2)][0])
        pols["idle_hazard"] = lambda o, s: int(
            (bins[int(s["x"][2] * 2)][0] / max(1, bins[int(s["x"][2] * 2)][1])) * lam * mean_save[int(s["x"][2] * 2)] > s["gb"])
        trainers = {
            "parrot": lambda: train_parrot(train, lam, budget_of, mu, sd, a.iters * 4),
            "rlcache": lambda: train_rlcache(train, lam, budget_of, a.iters * 10, rng),
            "dqn": lambda: train_dqn(train, lam, budget_of, mu, sd, a.iters, rng),
            "ppo": lambda: train_ppo(train, lam, budget_of, mu, sd, a.iters, rng),
            "grpo": lambda: train_grpo(train, lam, budget_of, mu, sd, a.iters, rng),
        }
        print(f"\n--- lambda = {lam} GB per GPU-second (reward = lambda*seconds_saved - GB_written) ---")
        orc = {"R": 0.0, "gb": 0.0, "save": 0.0, "refused": 0}
        for ep in test:
            acts = iter(oracle_actions(ep, lam, budget_of(ep)))
            t = run_policy(lambda o, s: next(acts), ep, lam, budget_of(ep))
            for k in orc:
                orc[k] += t[k]
        rows = [("oracle", orc)]
        for name, f in list(pols.items()) + [("cacheus", None)] + list(trainers.items()):
            if want and name not in want and name not in ("never", "always"):
                continue
            if name == "cacheus":
                c = Cacheus(lam)
                f = c.act
            elif name in trainers:
                f = trainers[name]()
            tot = {"R": 0.0, "gb": 0.0, "save": 0.0, "refused": 0}
            for ep in test:
                t = run_policy(f, ep, lam, budget_of(ep))
                for k in tot:
                    tot[k] += t[k]
            rows.append((name, tot))
        days = sum(e["dur"] for e in test) / 86400
        print(f"{'policy':12s} {'reward':>10s} {'GB written':>11s} {'TB/day':>8s} {'drive life d':>12s} "
              f"{'saved s':>9s} {'% oracle save':>13s} {'refused':>8s}")
        for name, t in rows:
            tbd = t["gb"] / 1e3 / max(1e-9, days)
            life = (a.drive_tb * 600 / tbd) if tbd > 0 else float("inf")   # ~600 P/E-equivalent TBW per TB (assumed)
            print(f"{name:12s} {t['R']:10.2f} {t['gb']:11.2f} {tbd:8.2f} {life:12.0f} {t['save']:9.2f} "
                  f"{(t['save'] / orc['save'] * 100 if orc['save'] else 0):12.1f}% {t['refused']:8d}")
            results.append({"lambda": lam, "policy": name, **t, "TB_per_day": tbd, "drive_life_days": life})
    if a.out:
        json.dump({"args": vars(a), "results": results}, open(a.out, "w"), indent=1)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
