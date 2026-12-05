"""Framework-agnostic version of 'keep what the search will need': learn to IMITATE the oracle keep decision from
signals any serving engine sees (the prefix tree it already has, recency, children / sibling activity), without the
search framework telling the cache anything.

Imitation learning (Parrot-style behaviour cloning of the oracle): label = node is requested again within the next
W = 8 requests of its tree (Belady's near future); features = agnostic.AGN (depth, context, size, hits, idle, age,
children, children reused, siblings, siblings reused, parent idle, tree iteration, tree size, path-overlap window).
  learned (frozen)   GBDT trained only on the five Llama-3.2-3B runs (MCTS / best-first / DFS); every other run is
                     a transfer test (other model and / or other search shape)
  learned (online)   starts from the frozen model and is refit every 40 scheduling ticks on this run's own samples
                     whose label has matured (W requests later in their tree): no future knowledge
Compared in the keep_predict shared-pool simulation with LRU, the search-hint router (needs the framework) and
Belady.  Evicted nodes are dropped (recomputed if revisited) or all written (SSD) as in keep_predict.
Usage (from analysis/): ~/pkvenv/bin/python gate_keep_learned.py [--caps 2,4]
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np

import features_engine_only as AG
import gate_keep_router_hint as KP
import router_moe_tree as M
from admission_buffer_sim import E6

W = 8
TESTS = ["L3B MCTS", "L8B MCTS", "gemma MCTS", "gemma-12B MCTS", "L8B best-first", "gemma best-first", "gemma beam",
         "gemma best-of-N"]


def train_prior():
    Xs, ys = [], []
    for _, run in AG.RUNS:
        _, trees = AG.load(run)
        X, y, _, _ = AG.samples(trees, W, every=2)
        Xs.append(X); ys.append(y)
    X, y = np.vstack(Xs), np.concatenate(ys)
    m = AG.gbdt().fit(X, y)
    print(f"prior: {len(y)} samples from {len(AG.RUNS)} Llama-3B runs, {y.mean():.0%} positive")
    return m, X, y


class LSim(KP.KSim):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.model = None
        self.tr, self.cur = {}, {}

    def feat(self, n):
        try:
            return self.tr[n[0]].feats(n[1], self.cur[n[0]])
        except (KeyError, TypeError):
            return [0] * len(AG.AGN)

    def victims(self, pinned, t):
        if self.pol not in ("learned", "learned-online"):
            return super().victims(pinned, t)
        cand = [n for n in self.res if n not in pinned]
        if not cand:
            return cand
        rank = {n: i for i, n in enumerate(cand)}
        F = np.array([self.feat(n) for n in cand], float)
        p = self.model.predict_proba(F)[:, 1]
        sc = dict(zip(cand, p))
        return sorted(cand, key=lambda n: (sc[n], rank[n]))


def run(lab, C_gb, pol, prior, Xp, yp, pred):
    run_dir, bpt, unit = M.RUNS[lab]
    data = M.load(run_dir, unit)
    streams, tok, depth, parent, dep, order, closed = data
    _, trees = AG.load(run_dir)
    batches = list(M.schedule(streams, dep, order, "asrun", 128 if unit == "chain" else 8))
    # problem-level request index of every (stream, idx), in log order
    cnt, pidx = defaultdict(int), {}
    for s, i in order:
        pidx[(s, i)] = cnt[s[0]]; cnt[s[0]] += 1
    uses = defaultdict(list)
    for t, b in enumerate(batches):
        for s, i in b:
            for g in streams[s][i][0]:
                uses[g].append(t)
    ptr = defaultdict(int)

    def next_use(n, t):
        L = uses.get(n, [])
        while ptr[n] < len(L) and L[ptr[n]] <= t:
            ptr[n] += 1
        return L[ptr[n]] if ptr[n] < len(L) else float("inf")

    sim = LSim(int(C_gb * 1e9 / bpt), tok, depth, parent, pol, {"rules": ["none", "all", "need"]}, next_use)
    sim.model = prior
    bat = {pr: AG.born_at(t) for pr, t in trees.items()}
    nxt = {pr: AG.next_uses(t) for pr, t in trees.items()}
    for pr, t in trees.items():
        sim.tr[pr] = AG.Tracker(t); sim.cur[pr] = 0
    pend, OX, Oy = [], [], []
    remaining = defaultdict(int)
    for s in streams:
        remaining[s[0]] += 1
    prob_nodes = defaultdict(list)
    for n in tok:
        prob_nodes[n[0]].append(n)
    for t, b in enumerate(batches):
        pinned = set()
        for s, i in b:
            pr = s[0]
            path, born = streams[s][i]
            P = pred.get(pr) if pred else None
            if P is not None and len(P) == cnt[pr]:
                k = pidx[(s, i)]
                sim.near[pr], sim.far[pr] = P[k][0], P[k][1]
            k = pidx[(s, i)]
            tr = sim.tr.get(pr)
            if tr is not None and k < len(trees[pr]["paths"]):
                tr.step(k, bat[pr].get(k + 1, []))
                sim.cur[pr] = k
                if pol == "learned-online" and k % 2 == 0:
                    for n in tr.alive:
                        pend.append((pr, n, k, tr.feats(n, k)))
            sim.access(path, born, t)
            pinned.update(path); pinned.update(born)
        sim.evict(pinned, t)
        for s, i in b:
            for n in closed.get((s, i), []):
                sim.close(n)
            if i == len(streams[s]) - 1:
                remaining[s[0]] -= 1
                if remaining[s[0]] == 0:
                    sim.end_problem(s[0], prob_nodes[s[0]])
        if pol == "learned-online" and t % 40 == 39:
            keep = []
            for pr, n, k, f in pend:
                if sim.cur[pr] >= k + W or remaining[pr] == 0:          # label matured
                    fut = [j for j in nxt[pr].get(n, []) if j > k]
                    OX.append(f); Oy.append(bool(fut) and fut[0] <= k + W)
                else:
                    keep.append((pr, n, k, f))
            pend = keep
            if len(Oy) >= 200 and 0 < sum(Oy) < len(Oy):
                rng = np.random.default_rng(t)
                idx = rng.choice(len(yp), min(len(yp), 4 * len(Oy)), replace=False)
                X = np.vstack([Xp[idx], np.array(OX, float)]); y = np.concatenate([yp[idx], np.array(Oy)])
                w = np.concatenate([np.ones(len(idx)), np.full(len(Oy), 2.0)])
                sim.model = AG.gbdt().fit(X, y, sample_weight=w)
    R = {k: (v["W"] * bpt / 1e9, v["rc"] * bpt / 1e9) for k, v in sim.rules.items()}
    return {"hit": sim.hit / max(1, sim.req), "drop_rc_GB": R["none"][1], "all_W_GB": R["all"][0],
            "need_W_GB": R["need"][0], "overflow": sim.overflow}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="2,4")
    ap.add_argument("--runs", default=",".join(TESTS))
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    prior, Xp, yp = train_prior()
    out = []
    print(f"\n{'run':16s} {'C GB':>4s} {'keep policy':16s} {'hit':>5s} {'drop: recomputed GB':>20s} "
          f"{'write-all SSD GB':>16s} {'oracle-need SSD GB':>18s}")
    for lab in a.runs.split(","):
        run_dir = M.RUNS[lab][0]
        if not (E6 / run_dir / "events.jsonl").exists():
            continue
        algo = json.loads((E6 / run_dir / "config.json").read_text()).get("algo", "mcts")
        pred = KP.predictions(run_dir) if algo in ("mcts", "bfs") else None
        for C in [float(x) for x in a.caps.split(",")]:
            for pol in ("LRU", "learned", "learned-online") + (("router",) if pred else ()) + ("Belady",):
                r = run(lab, C, pol, prior, Xp, yp, pred)
                out.append({"run": lab, "C": C, "keep": pol, **r})
                print(f"{lab:16s} {C:4g} {pol:16s} {r['hit']:5.0%} {r['drop_rc_GB']:20.1f} {r['all_W_GB']:16.1f} "
                      f"{r['need_W_GB']:18.1f}" + (f"  (overflow {r['overflow']})" if r["overflow"] else ""))
    (E6 / "keep_learn.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"-> {E6 / 'keep_learn.json'}")


if __name__ == "__main__":
    main()
