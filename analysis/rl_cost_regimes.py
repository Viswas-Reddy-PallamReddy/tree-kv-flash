"""RL placement of evicted branch KV under two cost regimes, with algorithm-AGNOSTIC features (rl_three_tier.py environment).

Environment (rl_tiered.simulate): GPU pool -> memory buffer -> SSD. Per evicted span (rq1_census spans.csv):
D1 when it leaves the GPU pool: drop | memory | SSD;  D2 when the memory buffer evicts it (oldest first): drop | SSD.
A span that comes back costs: memory hit ~0, SSD reload = bytes / reload rate, dropped = recompute tokens x s/token.
Objective: minimise SSD bytes written subject to restore time <= rho x GPU wall (Lagrangian penalty mu, dual ascent).

Regimes (recompute measured on the Spark for Llama-3.2-3B, E1b: 18.2 us GPU/token at K=4):
  A  recompute cheaper:  SSD reload 1.54 GB/s (measured paged 64 KiB QD8 reads)      -> reload ~4x slower per token
  B  reload cheaper:     SSD reload 25 GB/s (ASSUMED GPU-direct/fast NVMe path)       -> reload ~4x faster per token
  X  crossover:          SSD reload 6.3 GB/s (ASSUMED; = KV bytes per token / 18.2 us for Llama-3B)

Features: the agnostic ones (agnostic.Tracker: tree shape + access history, at the iteration current at eviction)
plus the blind model's P(ever reused), trained only on OTHER models' runs. No visit counts, PRM scores or ranks.

RL policies
  cacheus  LeCaR/Cacheus-style Hedge over D2 rules (drop, SSD, hit>=2, blind p>=0.1); D1 -> memory. Online, regret.
  ppo      PPO, Lagrangian mu (rl_tiered.train_pg) over the agnostic features + buffer state + time.
  bandit   constrained contextual bandit: online logistic P(return) (initialised at the blind p, updated as outcomes
           resolve), action = argmin expected cost {drop: mu*p*recompute_s, SSD: GB + mu*p*reload_s}; D1 -> memory
           when p >= 0.02, else the same argmin; mu by dual ascent on the training problems.
Baselines: never (drop all), write_through, buffer_drop, admission_buffer (memory then SSD), buffer_hit2,
           blind_static (memory, then SSD iff p >= 0.1), oracle, oracle_budget.
Usage (from analysis/): ~/pkvenv/bin/python rl_cost_regimes.py [--rho 0.01] [--dram-gb 1,4] [--iters 40]
"""
import argparse
import bisect
import csv
import json
import math
import random
import pickle
import time
import zlib
from collections import defaultdict

import numpy as np

import rl_three_tier as T
from features_engine_only import AGN, RUNS as L3B_RUNS, Tracker, born_at, load as load_tree
from admission_buffer_sim import E6, NEW_RUNS, select_times, train

RC_S_PER_TOK = 18.2e-6        # measured, Llama-3.2-3B, Spark (E1b, K=4)
REGIMES = {"A_recompute_cheaper": 1.54, "X_crossover": 6.3, "B_reload_cheaper": 25.0}
TESTS = [("L3B hard MCTS", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard", "rq1_s4h_spans.csv", 18720, 114695),
         ("Llama-8B MCTS", "meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard", "rq1_llama8b_spans.csv", 16384, 131072)]
LOG_COLS = {"ctx_tok", "tok", "hits", "idle", "age", "n_kids", "kids_hit", "n_sib", "sib_hit", "parent_idle",
            "tree_it", "tree_nodes"}


_FCACHE = {}


def span_feats(run, spans):
    key = (run, len(spans))
    if key not in _FCACHE:
        f = E6 / "cache" / f"feats_{run}_{len(spans)}.npy"
        if f.exists():
            _FCACHE[key] = np.load(f)
        else:
            _FCACHE[key] = _span_feats(run, spans)
            f.parent.mkdir(exist_ok=True)
            np.save(f, _FCACHE[key])
    return _FCACHE[key]


def _span_feats(run, spans):
    """Agnostic features of each span's creator node at the iteration current at its eviction time."""
    _, trees = load_tree(run)
    st = select_times(run)
    byp = defaultdict(list)
    for k, s in enumerate(spans):
        byp[s["problem"]].append(k)
    F = np.zeros((len(spans), len(AGN)))
    for prob, ks in byp.items():
        t = trees.get(prob)
        if t is None:
            continue
        times = st[prob]
        it_of = {k: max(0, bisect.bisect_right(times, spans[k]["te"]) - 1) for k in ks}
        ks.sort(key=lambda k: it_of[k])
        tr, bat, done = Tracker(t), born_at(t), -1
        for k in ks:
            i = min(it_of[k], len(t["paths"]) - 1)
            while done < i:
                done += 1
                tr.step(done, bat.get(done + 1, []))
            n = spans[k]["node"] if spans[k]["node"] in t["parent"] else "n0"
            F[k] = tr.feats(n, i)
    return F


def episodes(lab, run, csvf, pool, bpt, model, reload_gbps):
    rows = []
    for r in csv.DictReader(open(E6 / csvf)):
        if r["run"] != run or int(r["pool_tokens"]) != pool:
            continue
        tok, back = int(r["tokens"]), (int(r["back_tokens"]) if int(r["came_back"]) else 0)
        te = float(r["t_evict"])
        rows.append({"problem": r["problem"], "node": r["node"], "te": te,
                     "tr": te + float(r["pause_s"] or 0) if back else None, "td": max(te, float(r["t_dead"])),
                     "gb": tok * bpt / 1e9, "rec_s": back * RC_S_PER_TOK, "rel_s": tok * bpt / (reload_gbps * 1e9),
                     "mem_s": 0.0, "hit": float(r["hit_count"] or 0), "tok": tok})
    F = span_feats(run, rows)
    p = model.predict_proba(F)[:, 1]
    for s, f, q in zip(rows, F, p):
        x = [math.copysign(math.log1p(abs(v)), v) if AGN[j] in LOG_COLS else float(v) for j, v in enumerate(f)]
        s["p"] = float(q)
        s["x"] = x + [float(q)]
    eps = defaultdict(list)
    for s in rows:
        eps[s["problem"]].append(s)
    out = []
    for prob, v in eps.items():
        v.sort(key=lambda s: s["te"])
        t0 = v[0]["te"]
        t1 = max(max(s["td"] for s in v), max((s["tr"] or 0) for s in v), v[-1]["te"])
        out.append({"key": (run, pool, prob), "spans": v, "t0": t0, "dur": max(1.0, t1 - t0)})
    return out


class Hedge(T.Cacheus):
    """Cacheus/LeCaR-style Hedge over D2 rules; D1 -> memory. Expert weights move only when outcomes are known."""
    EXPERTS = {"ssd": lambda s: 2, "drop": lambda s: 0, "hit2": lambda s: 2 if s["hit"] >= 2 else 0,
               "blind": lambda s: 2 if s["p"] >= 0.1 else 0}

    def for_episode(self, ep):
        S, pend = ep["spans"], []

        def act(o, dtype, i):
            if dtype == 0:
                return 1
            now = ep["t0"] + float(o[-1]) * ep["dur"]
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


class Bandit:
    """Constrained contextual bandit with an online logistic model of P(return before death)."""

    def __init__(self, mu=1.0, lr=0.05, eps=0.05, seed=0):
        self.w = np.array([0.0, 1.0, 0.0, 0.0, 0.0])     # starts at the blind model's p
        self.mu, self.lr, self.eps, self.rng = mu, lr, eps, random.Random(seed)

    @staticmethod
    def z(s):
        p = min(max(s["p"], 1e-4), 1 - 1e-4)
        return np.array([1.0, math.log(p / (1 - p)), math.log1p(s["tok"]) / 8, min(s["hit"], 10) / 10, s["x"][0] / 5])

    def prob(self, s):
        return 1 / (1 + math.exp(-float(self.w @ self.z(s))))

    def for_episode(self, ep, explore=False):
        S, pend = ep["spans"], []

        def learn(now):
            keep = []
            for t_res, i, y in pend:
                if t_res <= now:
                    zi = self.z(S[i])
                    self.w -= self.lr * (self.prob(S[i]) - y) * zi
                else:
                    keep.append((t_res, i, y))
            pend[:] = keep

        def act(o, dtype, i):
            s = S[i]
            now = ep["t0"] + float(o[-1]) * ep["dur"]
            learn(now)
            ret = s["tr"] is not None and s["tr"] <= s["td"]
            if dtype == 0:
                pend.append((s["tr"] if ret else s["td"], i, 1.0 if ret else 0.0))
            p = self.prob(s)
            c_drop = self.mu * p * s["tok"] * RC_S_PER_TOK         # expected recompute if it returns (no hindsight)
            c_ssd = s["gb"] + self.mu * p * s["rel_s"]
            a = 2 if c_ssd < c_drop else 0
            if dtype == 0 and p >= 0.02:
                a = 1
            if explore and self.rng.random() < self.eps:
                a = self.rng.choice([0, 2] if dtype == 1 else [0, 1, 2])
            return a
        return act


class PIDMu:
    """PID-Lagrangian dual update (Stooke et al. 2020), a drop-in for rl_tiered.update_mu inside train_pg:
    mu = mu0 + Kp*e + Ki*sum(e) + Kd*(e - e_prev), e = restore share / rho - 1 (clipped), mu clipped to [1e-3, 1e3]."""

    def __init__(self, kp=1.0, ki=0.2, kd=0.5, mu0=1.0):
        self.kp, self.ki, self.kd, self.mu0, self.I, self.prev = kp, ki, kd, mu0, 0.0, 0.0

    def __call__(self, mu, share, rho, eta=None):
        e = max(-1.0, min(5.0, share / rho - 1.0)) if rho > 0 else 0.0
        self.I = max(-5.0, min(50.0, self.I + e))
        d, self.prev = e - self.prev, e
        return float(min(1e3, max(1e-3, self.mu0 + self.kp * e + self.ki * self.I + self.kd * d)))


def train_rlcache(train, dram_of, rho, iters, rng):
    """RLCache-style tabular Q-learning (Monte-Carlo, hindsight returns, Lagrangian mu) over coarse agnostic buckets:
    decision type, buffer fullness, blind p, hit count, tree depth."""
    nx = len(AGN) + 1
    di = AGN.index("depth")

    def disc(o):
        return (int(o[nx]), min(3, int(o[nx + 1] * 4)), min(4, int(o[nx - 1] * 10)), min(3, int(round(math.expm1(abs(o[AGN.index('hits')]))))),
                min(6, int(o[di])))
    Q = defaultdict(lambda: [0.0, 0.0, 0.0])
    eps, mu = 0.3, 1.0

    def act(o, dtype, i):
        k = disc(o)
        acts = [0, 2] if dtype == 1 else [0, 1, 2]
        return rng.choice(acts) if rng.random() < eps else max(acts, key=lambda a_: Q[k][a_])
    for _ in range(iters):
        ep = rng.choice(train)
        trans, tot = T.simulate(ep, act, dram_of(ep))
        _, ret = T.ep_returns(trans, mu)
        for t, g in zip(trans, ret):
            k = disc(t[0])
            Q[k][t[2]] += 0.1 * (g - Q[k][t[2]])
        eps = max(0.02, eps * 0.97)
        mu = T.update_mu(mu, tot["restore_s"] / ep["gpu_s"], rho)
    return (lambda o, dtype, i: max([0, 2] if dtype == 1 else [0, 1, 2], key=lambda a_: Q[disc(o)][a_])), mu


def train_bandit(train, dram_of, rho, passes, rng):
    b = Bandit()
    for _ in range(passes):
        for ep in rng.sample(train, len(train)):
            _, tot = T.simulate(ep, b.for_episode(ep, explore=True), dram_of(ep))
            b.mu = T.update_mu(b.mu, tot["restore_s"] / ep["gpu_s"], rho, eta=0.3)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=0.01, help="restore-time budget, share of GPU wall")
    ap.add_argument("--dram-gb", default="1,4")
    ap.add_argument("--par", type=int, default=8)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", default="ppo,cacheus,bandit",
                    help="any of ppo, ppo_pid, grpo, dqn, rlcache, parrot, cacheus, bandit (baselines always run)")
    ap.add_argument("--out", default=str(E6 / "rl_regimes.json"))
    a = ap.parse_args()
    import sys
    sys.stdout.reconfigure(line_buffering=True)          # progress visible when redirected to a file
    import torch
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    T.NF = len(AGN) + 1 + 4
    print("training blind P(ever reused): Llama-3B runs -> Llama-8B test; other models -> Llama-3B test")
    mc = E6 / "cache" / "blind_models.pkl"
    if mc.exists():
        m_l3b, m_new = pickle.loads(mc.read_bytes())
        print("  (blind models loaded from cache)")
    else:
        m_l3b, m_new = train(L3B_RUNS), train(NEW_RUNS)
        mc.parent.mkdir(exist_ok=True)
        mc.write_bytes(pickle.dumps((m_l3b, m_new)))
    T0 = time.time()
    out = []
    for lab, run, csvf, pool, bpt in TESTS:
        model = m_new if lab.startswith("L3B") else m_l3b
        for reg, gbps in REGIMES.items():
            rng = random.Random(a.seed)
            eps = episodes(lab, run, csvf, pool, bpt, model, gbps)
            for e in eps:
                e["gpu_s"] = e["dur"] / a.par
            test = [e for e in eps if (zlib.crc32(e["key"][2].encode()) % 1000) / 1000 < 0.3]
            train_eps = [e for e in eps if e not in test]
            X = np.array([s["x"] + [0.5, 0.5, 0.5, 0.5] for e in train_eps for s in e["spans"]], dtype=np.float32)
            mu_x, sd_x = X.mean(0), X.std(0) + 1e-6
            wall = sum(e["gpu_s"] for e in test)
            nprob = len(test)
            rel_us = bpt / (gbps * 1e9) * 1e6
            print(f"\n=== {lab} | regime {reg}: reload {gbps} GB/s = {rel_us:.1f} us/token vs recompute "
                  f"{RC_S_PER_TOK * 1e6:.1f} us/token | rho {a.rho:.1%} | {len(train_eps)} train / {nprob} test problems")
            for dram in [float(x) for x in a.dram_gb.split(",")]:
                dram_of = lambda ep, d=dram: d / a.par
                rows = []

                def evaluate(name, make, mu=None):
                    tot = defaultdict(float)
                    for ep in test:
                        _, t = T.simulate(ep, make(ep), dram_of(ep))
                        for k, v in t.items():
                            tot[k] += v
                    rows.append((name, dict(tot), mu))
                    print(f"   [{time.time() - T0:6.0f} s] {lab} {reg} {dram:g} GB: {name} done")

                evaluate("never (drop all)", lambda ep: (lambda o, d, i: 0))
                evaluate("write_through", lambda ep: (lambda o, d, i: 2))
                evaluate("buffer_drop", lambda ep: (lambda o, d, i: 1 if d == 0 else 0))
                evaluate("admission_buffer", lambda ep: (lambda o, d, i: 1 if d == 0 else 2))
                evaluate("buffer_hit2", lambda ep: (lambda o, d, i, S=ep["spans"]: 1 if d == 0 else (2 if S[i]["hit"] >= 2 else 0)))
                evaluate("blind_static", lambda ep: (lambda o, d, i, S=ep["spans"]: 1 if d == 0 else (2 if S[i]["p"] >= 0.1 else 0)))
                evaluate("oracle", T.oracle_act)
                ob = defaultdict(float)
                for ep in test:
                    for k, v in T.oracle_budget(ep, dram_of(ep), a.rho).items():
                        ob[k] += v
                rows.append(("oracle_budget", dict(ob), None))
                want = set(a.policies.split(","))
                mu_ref = 1.0
                if "ppo" in want:
                    pol, mu = T.train_pg(train_eps, dram_of, a.rho, mu_x, sd_x, a.iters, rng)
                    mu_ref = mu or 1.0
                    evaluate("RL: ppo", lambda ep, f=pol: f, mu)
                if "ppo_pid" in want:
                    orig, T.update_mu = T.update_mu, PIDMu()
                    try:
                        pol, mu = T.train_pg(train_eps, dram_of, a.rho, mu_x, sd_x, a.iters, rng)
                    finally:
                        T.update_mu = orig
                    evaluate("RL: ppo + PID-Lagrangian", lambda ep, f=pol: f, mu)
                if "grpo" in want:
                    pol, mu = T.train_pg(train_eps, dram_of, a.rho, mu_x, sd_x, a.iters, rng, grpo=True)
                    evaluate("RL: grpo", lambda ep, f=pol: f, mu)
                if "dqn" in want:
                    pol, mu = T.train_dqn(train_eps, dram_of, a.rho, mu_x, sd_x, a.iters, rng)
                    evaluate("RL: dqn", lambda ep, f=pol: f, mu)
                if "rlcache" in want:
                    pol, mu = train_rlcache(train_eps, dram_of, a.rho, a.iters * 5, rng)
                    evaluate("RL: rlcache (tabular Q)", lambda ep, f=pol: f, mu)
                if "parrot" in want:
                    pol = T.train_parrot(train_eps, dram_of, mu_x, sd_x, a.iters * 10)
                    evaluate("IL: parrot (imitate oracle)", lambda ep, f=pol: f)
                if "parrot_ca" in want:
                    # imitate a COST-AWARE oracle: keep returning spans in memory; on buffer eviction write one to the
                    # SSD only if it returns AND reloading it is cheaper than recomputing it; never write dead KV
                    orig = T.oracle_act
                    T.oracle_act = lambda ep: (lambda o, d, i, S=ep["spans"]: (
                        (1 if (S[i]["tr"] is not None and S[i]["tr"] <= S[i]["td"]) else 0) if d == 0 else
                        (2 if (S[i]["tr"] is not None and S[i]["tr"] <= S[i]["td"] and S[i]["rel_s"] < S[i]["rec_s"]) else 0)))
                    try:
                        evaluate("oracle (cost-aware)", T.oracle_act)
                        pol = T.train_parrot(train_eps, dram_of, mu_x, sd_x, a.iters * 10)
                    finally:
                        T.oracle_act = orig
                    evaluate("IL: parrot (cost-aware oracle)", lambda ep, f=pol: f)
                if "cacheus" in want:
                    h = Hedge(mu_ref)
                    for ep in train_eps:                              # warm the expert weights on training problems
                        T.simulate(ep, h.for_episode(ep), dram_of(ep))
                    evaluate("RL: cacheus", h.for_episode, h.mu)
                if "bandit" in want:
                    bnd = train_bandit(train_eps, dram_of, a.rho, 3, rng)
                    evaluate("RL: bandit", lambda ep, b=bnd: b.for_episode(ep), bnd.mu)
                print(f"--- memory buffer {dram:g} GB shared by {a.par} trees")
                print(f"   {'policy':18s} {'SSD GB':>7s} {'GB/problem':>10s} {'life yr*':>8s} {'restore %':>9s} {'meets':>5s} "
                      f"{'recompute s':>11s} {'reload s':>8s} {'mu':>7s}")
                for name, t, mu_ in rows:
                    gbp = t["ssd_gb"] / max(1, nprob)
                    life = 6000 / (gbp * 1000 / 1000 * 3 * 365) if gbp > 1e-9 else float("inf")
                    share = t["restore_s"] / wall
                    ok = share <= a.rho + 1e-9
                    print(f"   {name:18s} {t['ssd_gb']:7.2f} {gbp:10.3f} {life:8.1f} {share * 100:8.2f}% {'yes' if ok else 'NO':>5s} "
                          f"{t.get('recompute_s', 0):11.2f} {t.get('reload_s', 0):8.2f} "
                          f"{(f'{mu_:.3g}' if mu_ else '-'):>7s}")
                    out.append({"test": lab, "regime": reg, "reload_gbps": gbps, "dram_gb": dram, "policy": name,
                                **t, "gb_per_problem": gbp, "life_yr_sheet_defaults": life, "restore_share": share,
                                "meets_rho": ok, "mu": mu_})
    json.dump({"args": vars(a), "results": out}, open(a.out, "w"), indent=1, default=float)
    print(f"\n-> {a.out}\n* lifetime with the endurance workbook's defaults: 4 TB, 1,500 P/E, WAF 3, 1,000 problems/day")


if __name__ == "__main__":
    main()
