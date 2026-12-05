"""RL placement across a KV cache hierarchy before flash, with ENDURANCE as the objective.

Tiers: T0 GPU pool (vLLM decides what leaves it; our traces) -> T1 memory buffer (host DRAM, or unified memory
outside the KV pool on the Spark; no wear, limited capacity) -> T2 SSD (wear per byte written, TRIM at death).
Two decisions per evicted span (one row of rq1_census spans.csv, now with its death time):
  D1  when it leaves the GPU pool:   0 drop | 1 memory buffer | 2 SSD
  D2  when the memory buffer must evict it (oldest first):   0 drop | 2 SSD
Events replayed in time order per problem (one episode): eviction, return (the span is needed again: free from memory,
reload from SSD, recompute if dropped), death (subtree closed / problem end: free memory, TRIM on SSD).

Objective (constrained): minimise SSD GB written (endurance) subject to restore time (recompute + reload) <= rho x
episode wall time. Trained with a Lagrangian reward  r = -SSD_GB_written - mu * restore_seconds,  where mu is NOT
hand-set: after every training round  mu <- mu * exp(eta * (restore_share / rho - 1))  (up when over budget, down
when under). Costs are credited in hindsight to the decision that fixed the span's location.

Policies
  baselines  never (drop all) | write_through (D1 -> SSD; what engine SSD tiers do when enabled) |
             buffer_drop (memory, then drop) | admission_buffer (memory, then SSD: write only what survives memory) |
             buffer_hit2 (memory, then SSD if hit count >= 2) |
             oracle (knows the future: memory if it returns else drop; SSD on buffer eviction only if it returns) |
             oracle_budget (the oracle, then drops the returning spans with the least recompute per GB until the
             restore budget is used: the endurance floor at the constraint)
  caching    cacheus (LeCaR/Cacheus-style Hedge over D2 experts, delayed outcomes) | parrot (imitates the oracle) |
             rlcache (tabular Q-learning, Lagrangian)
  general    dqn | ppo | grpo   (MLP over the same features, Lagrangian mu; GRPO: G rollouts of the same episode,
             group-relative advantage, no critic)

Usage: python rl_three_tier.py <spans.csv> [...] --pool 8192 [--dram-gb 0.25,1,4] [--rho 0.01] [--par 4]
       [--prefill-tok-s 4000 --reload-gbps 3] [--iters 40] [--policies all] [--out tiered.json]
--dram-gb is per run (shared by --par concurrent trees, so each episode gets dram/par).
"""
import argparse
import copy
import csv
import heapq
import json
import math
import random
import zlib
from collections import OrderedDict, defaultdict

import numpy as np

BPT = {"llama_3_2_3b": 114688, "gemma_4_e4b": 22184, "r1_distill_llama_8b": 131072, "llama_3_1_8b": 131072}
NF = 13


def bpt_of(run):
    for k, v in BPT.items():
        if k in run.lower():
            return v
    raise SystemExit(f"unknown bytes/token for {run}")


def fnum(x, d=0.0):
    try:
        return float(x) if x not in ("", None, "None") else d
    except ValueError:
        return d


class Costs:
    """Restore costs. Default: assumed constants (recompute = tok / --prefill-tok-s, reload = bytes / --reload-gbps,
    memory hit free). With --params (e1b_reload_recompute_params.py output, MEASURED), two views (--cost-view):
      gpu      GPU time the restore takes from everyone (the restore budget is a share of GPU wall time):
               recompute = tok x effective GPU s/token, from the measured decode slowdown while recompute requests
               arrive at the concurrency closest to --par (slowdown / recomputed tokens per second);
               SSD reload and memory hits cost no GPU time (DMA).
      latency  how long the returning branch waits: recompute = a + b*L (measured fit at that concurrency and prefix
               depth); SSD reload = c + bytes / BW (paged O_DIRECT fit); memory hit = c + bytes / BW (copy fit)."""

    def __init__(self, rc_tok_s, reload_gbps, params=None, par=4, view="gpu"):
        self.rc, self.rl, self.p, self.view = rc_tok_s, reload_gbps, None, view
        if params:
            d = json.load(open(params))
            loads = sorted({int(k.split("_")[0][4:]) for k in d["recompute"]})
            K = min(loads, key=lambda k: abs(k - par))
            self.fits = sorted(((int(k.split("_P")[1]), v["a_s"], v["b_s_per_tok"])
                                for k, v in d["recompute"].items() if k.startswith(f"load{K}_")))
            self.nv, self.mem = d["nvme"]["fit_paged"], d["memory"]["fit"]
            self.p, self.K = d, K
            # effective GPU cost per recomputed token under load K: during the churn window one request of the middle
            # span length was in flight at a time, so recomputed tok/s = L_mid / its measured latency
            lc = d.get("load_cost", {}).get(f"load{K}")
            rows = d["recompute"].get(f"load{K}_P0", {}).get("rows", [])
            self.gpu_s_per_tok = None
            if lc and rows and lc.get("decode_slowdown") is not None:
                mid = rows[len(rows) // 2]
                rate = mid["L"] / mid["mean"]
                self.gpu_s_per_tok = max(0.0, lc["decode_slowdown"]) / rate
            if view == "gpu" and self.gpu_s_per_tok is None:
                raise SystemExit("--cost-view gpu needs load_cost in the params file (run e1b with --loads 0,K)")
            print(f"MEASURED costs ({params}), view {view}, concurrency {K}: "
                  + (f"recompute {self.gpu_s_per_tok * 1e6:.1f} us GPU/token (= {1 / self.gpu_s_per_tok:.0f} tok/s "
                     f"effective); reload and memory hits cost no GPU time" if view == "gpu" else
                     ", ".join(f"recompute P={P}: {a * 1e3:.1f} ms + {b * 1e3:.4f} ms/tok" for P, a, b in self.fits)
                     + f"; SSD reload {self.nv['c_s'] * 1e3:.2f} ms + bytes/{self.nv['GBps']:.2f} GB/s; memory "
                     f"bytes/{self.mem['GBps']:.1f} GB/s"))

    def recompute(self, tok, depth):
        if tok <= 0:
            return 0.0
        if not self.p:
            return tok / self.rc
        if self.view == "gpu":
            return tok * self.gpu_s_per_tok
        fit = [f for f in self.fits if f[0] <= depth] or self.fits[:1]
        _, a, b = fit[-1]
        return max(0.0, a + b * tok)

    def reload(self, nbytes):
        if not self.p:
            return nbytes / (self.rl * 1e9)
        return 0.0 if self.view == "gpu" else max(0.0, self.nv["c_s"]) + nbytes / (self.nv["GBps"] * 1e9)

    def mem_hit(self, nbytes):
        if not self.p or self.view == "gpu":
            return 0.0
        return max(0.0, self.mem["c_s"]) + nbytes / (self.mem["GBps"] * 1e9)


def load(paths, pool, costs):
    eps = defaultdict(list)
    for p in paths:
        for r in csv.DictReader(open(p)):
            if pool and int(r["pool_tokens"]) != pool:
                continue
            if "t_dead" not in r:
                raise SystemExit(f"{p} has no t_dead column: rerun census_prefix_replay.py")
            b = bpt_of(r["run"])
            tok, back = int(r["tokens"]), (int(r["back_tokens"]) if int(r["came_back"]) else 0)
            te = fnum(r["t_evict"])
            n_open = fnum(r["n_open"], 1)
            eps[(r["run"], r["pool_tokens"], r["problem"])].append({
                "te": te, "tr": te + fnum(r["pause_s"]) if back else None, "td": max(te, fnum(r["t_dead"], te)),
                "gb": tok * b / 1e9, "rec_s": costs.recompute(back, fnum(r["depth_tokens"])),
                "rel_s": costs.reload(tok * b), "mem_s": costs.mem_hit(tok * b),
                "hit": fnum(r["hit_count"]),
                "x": [math.log1p(tok), fnum(r["depth_tokens"]) / 1e4, math.log1p(fnum(r["idle_age_s"])),
                      fnum(r["hit_count"]), math.log1p(fnum(r["N"])), fnum(r["Q"], fnum(r["value"])),
                      1.0 if r["closed"] in ("True", "1") else 0.0,
                      fnum(r["open_value_rank"], n_open) / max(1.0, n_open), math.log1p(n_open)]})
    out = []
    for k, v in eps.items():
        v.sort(key=lambda s: s["te"])
        t0 = v[0]["te"]
        t1 = max(max(s["td"] for s in v), max((s["tr"] or 0) for s in v), v[-1]["te"])
        out.append({"key": k, "spans": v, "t0": t0, "dur": max(1.0, t1 - t0)})
    return out


def simulate(ep, act, dram_gb):
    """Replay one episode. act(obs, dtype, span_idx) -> action. Returns transitions [(obs, dtype, a, gb, rs)] where gb /
    rs are the endurance / restore costs credited in hindsight to that decision, plus totals."""
    S = ep["spans"]
    loc, dram, used = {}, OrderedDict(), 0.0
    trans, last_dec = [], {}
    tot = {"ssd_gb": 0.0, "restore_s": 0.0, "recompute_s": 0.0, "reload_s": 0.0, "trims": 0, "returns": 0}
    ev = []
    for i, s in enumerate(S):
        heapq.heappush(ev, (s["te"], 1, i, "evict"))

    def obs(i, dtype, now):
        s = S[i]
        age = math.log1p(now - s["te"]) if dtype == 1 else 0.0
        return np.array(s["x"] + [float(dtype), used / dram_gb if dram_gb > 0 else 1.0, age,
                                  (now - ep["t0"]) / ep["dur"]], dtype=np.float32)

    def decide(i, dtype, now):
        o = obs(i, dtype, now)
        a = act(o, dtype, i)
        if a == 1 and (dtype == 1 or dram_gb <= 0):
            a = 0                                               # D2 (or no buffer) cannot keep it in memory
        trans.append([o, dtype, a, 0.0, 0.0])
        last_dec[i] = len(trans) - 1
        return a

    def place(i, a, now):
        nonlocal used
        if a == 2:
            loc[i] = "ssd"
            tot["ssd_gb"] += S[i]["gb"]
            trans[last_dec[i]][3] += S[i]["gb"]
        elif a == 1:
            loc[i] = "dram"
            dram[i] = S[i]["gb"]
            used += S[i]["gb"]
            while used > dram_gb and dram:
                v, g = dram.popitem(last=False)                 # oldest in the buffer leaves
                used -= g
                loc[v] = None
                place(v, decide(v, 1, now), now)
        else:
            loc[i] = "drop"

    while ev:
        now, _, i, kind = heapq.heappop(ev)
        s = S[i]
        if kind == "evict":
            place(i, decide(i, 0, now), now)
            if s["tr"] is not None and s["tr"] <= s["td"]:
                heapq.heappush(ev, (s["tr"], 0, i, "return"))
            else:
                heapq.heappush(ev, (s["td"], 0, i, "death"))
        elif kind == "return":
            tot["returns"] += 1
            where = loc.get(i)
            rs = s["mem_s"] if where == "dram" else s["rel_s"] if where == "ssd" else s["rec_s"]
            if where == "dram":
                used -= dram.pop(i, 0.0)
            tot["restore_s"] += rs
            tot["reload_s" if where == "ssd" else "recompute_s"] += rs if where != "dram" else 0.0
            trans[last_dec[i]][4] += rs
            loc[i] = "back"
        else:                                                   # death
            where = loc.get(i)
            if where == "dram":
                used -= dram.pop(i, 0.0)
            elif where == "ssd":
                tot["trims"] += 1
            loc[i] = "dead"
    return trans, tot


def oracle_act(ep):
    S = ep["spans"]
    returns = [s["tr"] is not None and s["tr"] <= s["td"] for s in S]
    return lambda o, dtype, i: (1 if returns[i] else 0) if dtype == 0 else (2 if returns[i] else 0)


def oracle_budget(ep, dram_gb, rho):
    S = ep["spans"]
    budget = rho * ep["gpu_s"]
    written, orc = [], oracle_act(ep)

    def act(o, dtype, i):
        a = orc(o, dtype, i)
        if a == 2:
            written.append(i)
        return a
    _, tot = simulate(ep, act, dram_gb)
    gb, rs = tot["ssd_gb"], tot["restore_s"]
    # dropping a span the oracle wrote saves its GB and costs (recompute - reload): cheapest-recompute-per-GB first
    cand = sorted(set(written), key=lambda i: S[i]["rec_s"] / max(1e-12, S[i]["gb"]))
    for i in cand:
        extra = S[i]["rec_s"] - S[i]["rel_s"]
        if rs + extra > budget:
            break
        rs += extra
        gb -= S[i]["gb"]
    return {"ssd_gb": max(0.0, gb), "restore_s": rs, "trims": 0, "returns": tot["returns"],
            "recompute_s": 0.0, "reload_s": 0.0}


# --------------------------------------------------------------------------------------------------- learners
def mlp(nout=3, h=64):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(NF, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, nout))


def masked(logits, dtype):
    import torch
    if dtype == 1:
        logits = logits.clone()
        logits[..., 1] = -1e9
    return logits


def policy_act(net, mu_x, sd_x, greedy=True, store=None):
    import torch

    def act(o, dtype, i):
        x = torch.tensor((o - mu_x) / sd_x)
        with torch.no_grad():
            lg = masked(net(x), dtype)
        if greedy:
            a = int(lg.argmax())
        else:
            d = torch.distributions.Categorical(logits=lg)
            a = int(d.sample())
            if store is not None:
                store.append(float(d.log_prob(torch.tensor(a))))
        return a
    return act


def update_mu(mu, share, rho, eta=0.15):
    # damped multiplicative dual step; the violation ratio is clipped so one bad batch cannot saturate mu
    g = max(-1.0, min(1.0, share / rho - 1.0)) if rho > 0 else 0.0
    return float(min(1e3, max(1e-3, mu * math.exp(eta * g))))


def ep_returns(trans, mu, gamma=1.0):
    r = [-(t[3] + mu * t[4]) for t in trans]
    g, out = 0.0, [0.0] * len(r)
    for k in reversed(range(len(r))):
        g = r[k] + gamma * g
        out[k] = g
    return r, out


def train_pg(train, dram_of, rho, mu_x, sd_x, iters, rng, grpo=False, G=6):
    import torch
    pi = mlp()
    v = None if grpo else mlp(1)
    ref = copy.deepcopy(pi)
    params = list(pi.parameters()) + ([] if grpo else list(v.parameters()))
    opt = torch.optim.Adam(params, 1e-3)
    mu = 1.0
    for it in range(iters):
        X, D, A, LP, ADV, RET = [], [], [], [], [], []
        shares = []
        for ep in rng.sample(train, min(4, len(train))):
            runs = []
            for _ in range(G if grpo else 2):
                lp = []
                trans, tot = simulate(ep, policy_act(pi, mu_x, sd_x, greedy=False, store=lp), dram_of(ep))
                runs.append((trans, tot, lp))
                shares.append(tot["restore_s"] / ep["gpu_s"])
            if grpo:
                Rs = np.array([sum(ep_returns(t, mu)[0]) for t, _, _ in runs])
                adv = (Rs - Rs.mean()) / (Rs.std() + 1e-8)
            for k, (trans, tot, lp) in enumerate(runs):
                if not trans:
                    continue
                r, ret = ep_returns(trans, mu)
                for j, t in enumerate(trans):
                    X.append((t[0] - mu_x) / sd_x); D.append(t[1]); A.append(t[2]); LP.append(lp[j])
                    ADV.append(adv[k] if grpo else ret[j]); RET.append(ret[j])
        if not X:
            continue
        Xt = torch.tensor(np.array(X)); At = torch.tensor(A); LPt = torch.tensor(LP)
        Dt = torch.tensor(D); RETt = torch.tensor(RET, dtype=torch.float32)
        ADVt = torch.tensor(ADV, dtype=torch.float32)
        if not grpo:
            with torch.no_grad():
                ADVt = RETt - v(Xt).squeeze(-1)
            ADVt = (ADVt - ADVt.mean()) / (ADVt.std() + 1e-8)
        for _ in range(4):
            lg = pi(Xt)
            lg = torch.where((Dt == 1)[:, None] & (torch.arange(3) == 1)[None, :], torch.full_like(lg, -1e9), lg)
            lp = torch.distributions.Categorical(logits=lg).log_prob(At)
            ratio = torch.exp(lp - LPt)
            loss = -torch.min(ratio * ADVt, ratio.clamp(0.8, 1.2) * ADVt).mean()
            if grpo:
                with torch.no_grad():
                    rl = torch.log_softmax(ref(Xt), -1)
                loss = loss + 0.02 * (torch.softmax(lg, -1) * (torch.log_softmax(lg, -1) - rl)).sum(-1).mean()
            else:
                rs = RETt.std() + 1e-8
                loss = loss + 0.5 * ((v(Xt).squeeze(-1) - RETt) / rs).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if grpo and it % 15 == 14:
            ref.load_state_dict(pi.state_dict())
        mu = update_mu(mu, float(np.mean(shares)), rho)
    return policy_act(pi, mu_x, sd_x), mu


def train_dqn(train, dram_of, rho, mu_x, sd_x, iters, rng):
    import torch
    q, tq = mlp(), mlp()
    tq.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), 1e-3)
    buf, eps, mu = [], 1.0, 1.0

    def act(o, dtype, i):
        if rng.random() < eps:
            return rng.choice([0, 2] if dtype == 1 else [0, 1, 2])
        with torch.no_grad():
            return int(masked(q(torch.tensor((o - mu_x) / sd_x)), dtype).argmax())
    for it in range(iters):
        shares = []
        for ep in rng.sample(train, min(2, len(train))):
            trans, tot = simulate(ep, act, dram_of(ep))
            shares.append(tot["restore_s"] / ep["gpu_s"])
            for j, t in enumerate(trans):
                nxt = trans[j + 1] if j + 1 < len(trans) else None
                buf.append(((t[0] - mu_x) / sd_x, t[2], t[3], t[4], None if nxt is None else (nxt[0] - mu_x) / sd_x,
                            None if nxt is None else nxt[1]))
        buf = buf[-60000:]
        for _ in range(8):
            b = rng.sample(buf, min(256, len(buf)))
            X = torch.tensor(np.array([t[0] for t in b])); A = torch.tensor([t[1] for t in b])
            R = torch.tensor([-(t[2] + mu * t[3]) for t in b], dtype=torch.float32)
            tgt = R.clone()
            nd = [k for k, t in enumerate(b) if t[4] is not None]
            if nd:
                X2 = torch.tensor(np.array([b[k][4] for k in nd]))
                with torch.no_grad():
                    q2 = q(X2)
                    for j, k in enumerate(nd):
                        if b[k][5] == 1:
                            q2[j, 1] = -1e9
                    a2 = q2.argmax(1)
                    tgt[nd] += 0.98 * tq(X2).gather(1, a2[:, None]).squeeze(1)
            loss = torch.nn.functional.smooth_l1_loss(q(X).gather(1, A[:, None]).squeeze(1), tgt)
            opt.zero_grad(); loss.backward(); opt.step()
        if it % 5 == 0:
            tq.load_state_dict(q.state_dict())
        eps = max(0.05, eps * 0.93)
        mu = update_mu(mu, float(np.mean(shares)), rho)
    return (lambda o, dtype, i: int(masked(q(torch.tensor((o - mu_x) / sd_x)), dtype).argmax().item())), mu


def train_rlcache(train, dram_of, rho, iters, rng):
    def disc(o):
        return (int(o[9]), min(4, int(o[2])), min(3, int(o[3])), min(3, int(o[7] * 4)), min(3, int(o[10] * 4)),
                min(3, int(o[11])))
    Q = defaultdict(lambda: [0.0, 0.0, 0.0])
    eps, mu = 0.3, 1.0

    def act(o, dtype, i):
        k = disc(o)
        acts = [0, 2] if dtype == 1 else [0, 1, 2]
        return rng.choice(acts) if rng.random() < eps else max(acts, key=lambda a: Q[k][a])
    for it in range(iters):
        ep = rng.choice(train)
        trans, tot = simulate(ep, act, dram_of(ep))
        r, ret = ep_returns(trans, mu)
        for t, g in zip(trans, ret):                            # Monte-Carlo Q update with hindsight returns
            k = disc(t[0])
            Q[k][t[2]] += 0.1 * (g - Q[k][t[2]])
        eps = max(0.02, eps * 0.97)
        mu = update_mu(mu, tot["restore_s"] / ep["gpu_s"], rho)
    return (lambda o, dtype, i: max([0, 2] if dtype == 1 else [0, 1, 2], key=lambda a: Q[disc(o)][a])), mu


def train_parrot(train, dram_of, mu_x, sd_x, iters):
    import torch
    X, D, Y = [], [], []
    for ep in train:
        trans, _ = simulate(ep, oracle_act(ep), dram_of(ep))
        for t in trans:
            X.append((t[0] - mu_x) / sd_x); D.append(t[1]); Y.append(t[2])
    if not X:
        return lambda o, dtype, i: 0
    X, Y, D = torch.tensor(np.array(X)), torch.tensor(Y), torch.tensor(D)
    net = mlp()
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    cnt = torch.bincount(Y, minlength=3).float() + 1
    w = (cnt.sum() / cnt) / (cnt.sum() / cnt).mean()
    for _ in range(iters):
        idx = torch.randint(0, len(X), (min(4096, len(X)),))
        lg = net(X[idx])
        lg = torch.where((D[idx] == 1)[:, None] & (torch.arange(3) == 1)[None, :], torch.full_like(lg, -1e9), lg)
        loss = torch.nn.functional.cross_entropy(lg, Y[idx], weight=w)
        opt.zero_grad(); loss.backward(); opt.step()
    return policy_act(net, mu_x, sd_x)


class Cacheus:
    """LeCaR/Cacheus-style Hedge over D2 experts (D1 always -> memory); weights move only when outcomes are known."""
    EXPERTS = {"ssd": lambda s: 2, "drop": lambda s: 0, "hit2": lambda s: 2 if s["hit"] >= 2 else 0,
               "value_top": lambda s: 2 if s["x"][7] <= 0.5 else 0}

    def __init__(self, mu, eta=2.0):
        self.mu, self.eta, self.rng = mu, eta, random.Random(1)
        self.w = {k: 1.0 for k in self.EXPERTS}

    def for_episode(self, ep):
        S, pend = ep["spans"], []

        def act(o, dtype, i):
            if dtype == 0:
                return 1
            now = ep["t0"] + o[12] * ep["dur"]
            keep = []
            for tres, cost in pend:
                if tres <= now:
                    for k, c in cost.items():
                        self.w[k] *= math.exp(-self.eta * min(5.0, c))
                else:
                    keep.append((tres, cost))
            pend[:] = keep
            z = max(self.w.values())
            self.w = {k: max(1e-6, v / z) for k, v in self.w.items()}
            pick = self.rng.choices(list(self.w), weights=list(self.w.values()))[0]
            s = S[i]
            ret = s["tr"] is not None and s["tr"] <= s["td"]
            cost = {k: (s["gb"] + self.mu * s["rel_s"] * ret) if f(s) == 2 else (self.mu * s["rec_s"] * ret)
                    for k, f in self.EXPERTS.items()}
            pend.append((s["tr"] if ret else s["td"], cost))
            return self.EXPERTS[pick](s)
        return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spans", nargs="+")
    ap.add_argument("--pool", type=int, default=8192)
    ap.add_argument("--dram-gb", default="0.25,1,4", help="memory buffer per run, GB (shared by --par trees)")
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--rho", type=float, default=0.01, help="restore-time budget as a share of wall time")
    ap.add_argument("--prefill-tok-s", type=float, default=4000.0)
    ap.add_argument("--reload-gbps", type=float, default=3.0)
    ap.add_argument("--params", default=None, help="e1b_reload_recompute_params.py json: MEASURED recompute / reload / memory costs")
    ap.add_argument("--cost-view", choices=["gpu", "latency"], default="gpu")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--policies", default="all")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drive-tb", type=float, default=2.0)
    ap.add_argument("--tbw-per-tb", type=float, default=600.0, help="consumer TLC ~600 TB written per TB (assumed)")
    ap.add_argument("--out")
    a = ap.parse_args()
    import torch
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = random.Random(a.seed)
    eps = load(a.spans, a.pool, Costs(a.prefill_tok_s, a.reload_gbps, a.params, a.par, a.cost_view))
    for e in eps:
        # gpu view: --par trees share one GPU, so a tree's share of GPU wall time is dur / par.
        # latency view: the budget is the tree's own stall time as a share of its own duration.
        e["gpu_s"] = e["dur"] / a.par if (a.cost_view == "gpu" or not a.params) else e["dur"]
    test = [e for e in eps if (zlib.crc32(e["key"][2].encode()) % 1000) / 1000 < a.test_frac]
    train = [e for e in eps if e not in test]
    X = np.array([s["x"] + [0.5, 0.5, 0.5, 0.5] for e in train for s in e["spans"]], dtype=np.float32)
    mu_x, sd_x = X.mean(0), X.std(0) + 1e-6
    days = sum(e["dur"] for e in test) / 86400
    wall = sum(e["gpu_s"] for e in test)   # GPU wall: --par trees share one GPU
    nsp = sum(len(e["spans"]) for e in test)
    nret = sum(1 for e in test for s in e["spans"] if s["tr"] is not None and s["tr"] <= s["td"])
    print(f"{len(train)} train / {len(test)} test episodes; test spans {nsp}, return before death {nret} "
          f"({nret / max(1, nsp):.1%}); restore budget rho = {a.rho:.1%} of wall; "
          + ("costs MEASURED (--params)" if a.params else
             f"recompute {a.prefill_tok_s:.0f} tok/s, reload {a.reload_gbps} GB/s [assumed]")
          + f"; {a.par} trees share the memory buffer")
    want = None if a.policies == "all" else set(a.policies.split(","))
    out = []
    for dram in [float(x) for x in a.dram_gb.split(",")]:
        dram_of = lambda ep, d=dram: d / a.par
        base = {
            "never": lambda o, dt, i: 0,
            "write_through": lambda o, dt, i: 2,
            "buffer_drop": lambda o, dt, i: 1 if dt == 0 else 0,
            "admission_buffer": lambda o, dt, i: 1 if dt == 0 else 2,
        }
        rows = []

        def evaluate(name, make, mu=None):
            tot = defaultdict(float)
            for ep in test:
                f = make(ep)
                _, t = simulate(ep, f, dram_of(ep))
                for k, v in t.items():
                    tot[k] += v
            rows.append((name, dict(tot), mu))

        for name, f in base.items():
            if want is None or name in want or name in ("never", "admission_buffer"):
                evaluate(name, lambda ep, f=f: f)

        def hit2_for(ep):
            S = ep["spans"]
            return lambda o, dt, i: 1 if dt == 0 else (2 if S[i]["hit"] >= 2 else 0)
        evaluate("buffer_hit2", hit2_for)
        evaluate("oracle", oracle_act)
        ob = defaultdict(float)
        for ep in test:
            for k, v in oracle_budget(ep, dram_of(ep), a.rho).items():
                ob[k] += v
        rows.append(("oracle_budget", dict(ob), None))
        learned = {
            "parrot": lambda: (train_parrot(train, dram_of, mu_x, sd_x, a.iters * 10), None),
            "rlcache": lambda: train_rlcache(train, dram_of, a.rho, a.iters * 5, rng),
            "dqn": lambda: train_dqn(train, dram_of, a.rho, mu_x, sd_x, a.iters, rng),
            "ppo": lambda: train_pg(train, dram_of, a.rho, mu_x, sd_x, a.iters, rng),
            "grpo": lambda: train_pg(train, dram_of, a.rho, mu_x, sd_x, a.iters, rng, grpo=True),
        }
        mu_ref = 1.0
        for name, mk in learned.items():
            if want and name not in want:
                continue
            f, mu = mk()
            if name == "ppo" and mu:
                mu_ref = mu
            evaluate(name, lambda ep, f=f: f, mu)
        if want is None or "cacheus" in want:
            c = Cacheus(mu_ref)
            evaluate("cacheus", c.for_episode, mu_ref)
        print(f"\n--- memory buffer {dram} GB ({dram / a.par:.3f} GB per tree) ---")
        print(f"{'policy':16s} {'SSD GB':>8s} {'TB/day':>7s} {'drive life d':>12s} {'restore % wall':>14s} "
              f"{'meets rho':>9s} {'recompute s':>11s} {'reload s':>9s} {'TRIMs':>6s} {'mu':>8s}")
        for name, t, mu in rows:
            tbd = t["ssd_gb"] / 1e3 / max(1e-9, days)
            life = a.drive_tb * a.tbw_per_tb / tbd if tbd > 1e-9 else float("inf")
            share = t["restore_s"] / wall
            print(f"{name:16s} {t['ssd_gb']:8.2f} {tbd:7.3f} {life:12.0f} {share * 100:13.2f}% "
                  f"{'yes' if share <= a.rho + 1e-9 else 'NO':>9s} {t.get('recompute_s', 0):11.2f} "
                  f"{t.get('reload_s', 0):9.2f} {int(t.get('trims', 0)):6d} {mu if mu else float('nan'):8.3g}")
            out.append({"dram_gb": dram, "policy": name, **t, "TB_per_day": tbd, "drive_life_days": life,
                        "restore_share": share, "meets_rho": share <= a.rho + 1e-9, "mu": mu})
    if a.out:
        json.dump({"args": vars(a), "results": out}, open(a.out, "w"), indent=1)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
