"""Robustness checks for the blind (algorithm-agnostic) SSD-admission result, on the MCTS runs:

  (a) fair KVLearn-style baseline: the same GBDT as ours, but only on KVLearn's feature families
      (prefix length, radix-tree depth, recency, frequency) -- instead of the logistic-regression proxy
  (b) no search progress: our GBDT without tree_it / tree_nodes (the per-tree request count and tree size)
  (c) budget transfer: our GBDT trained ONLY on the 64-expansion W1 runs (Llama-3B MCTS/BFS/DFS), tested on the
      128-expansion runs -- does "late in the search" just encode a fixed 128-expansion budget?

Each: span-level AUC (does the evicted span come back) and SSD GB at 3% / 5% of returning KV recomputed (4 GB and
1 GB buffers). Training is always on runs other than the test run's model (as in admission_pareto.py), except (c).
Usage (from analysis/): ~/pkvenv/bin/python admission_robustness.py
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from features_engine_only import AGN, RUNS as L3B_RUNS, gbdt, load, samples
from admission_pareto import at_loss, load_spans, point
from admission_buffer_sim import E6, NEW_RUNS, TESTS, score_spans

KVL = [AGN.index(f) for f in ("ctx_tok", "depth", "idle", "hits")]
NOPROG = [i for i, f in enumerate(AGN) if f not in ("tree_it", "tree_nodes")]
W1 = [r for r in L3B_RUNS if r[0].startswith("W1")]          # 64-expansion runs (MCTS, BFS, DFS)
THS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7]
TEST = ["L3B hard MCTS", "Llama-8B MCTS", "gemma-E4B MCTS"]


class Sub:
    def __init__(self, m, cols):
        self.m, self.cols = m, cols

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X)[:, self.cols])


def fit(runs, cols):
    Xs, ev = [], []
    for _, run in runs:
        _, trees = load(run)
        X, _, _, e = samples(trees, 8)
        Xs.append(X[:, cols]); ev.append(e)
    return Sub(gbdt().fit(np.vstack(Xs), np.concatenate(ev)), cols)


def main():
    allc = list(range(len(AGN)))
    models = {
        "ours (all features)": (fit(L3B_RUNS, allc), fit(NEW_RUNS, allc)),
        "KVLearn features, GBDT": (fit(L3B_RUNS, KVL), fit(NEW_RUNS, KVL)),
        "ours minus search progress": (fit(L3B_RUNS, NOPROG), fit(NEW_RUNS, NOPROG)),
    }
    w1_all, w1_noprog = fit(W1, allc), fit(W1, NOPROG)
    out = {}
    for lab, run, csvf, pool, bpt, prov in TESTS:
        if lab not in TEST:
            continue
        spans = load_spans(csvf, run, pool)
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        back = np.array([s["back_tokens"] * s["came_back"] for s in spans], float)
        tok = np.array([s["tokens"] for s in spans], float)
        cb = np.array([s["came_back"] for s in spans])
        l3b = lab.startswith("L3B")
        cand = {k: (v[1] if l3b else v[0]) for k, v in models.items()}
        cand["trained on 64-exp runs only"] = w1_all
        cand["64-exp runs, minus progress"] = w1_noprog
        res = {}
        print(f"\n== {lab} (pool {pool}, {len(spans)} spans; 128 expansions per tree)")
        for name, m in cand.items():
            p = score_spans(run, spans, m)
            curve = [dict(th=t, **point(spans, alive & (p >= t), back, tok, bpt)) for t in THS]
            r = {"auc": roc_auc_score(cb, p)}
            for b in (1.0, 4.0):
                for L in (0.03, 0.05):
                    r[f"ssd@{b}_lost{L}"] = at_loss(curve, b, L)
            res[name] = r
            print(f"   {name:30s} AUC {r['auc']:.3f} | SSD GB at 3% lost: 4GB {r['ssd@4.0_lost0.03']:6.1f}, 1GB "
                  f"{r['ssd@1.0_lost0.03']:6.1f} | at 5%: 4GB {r['ssd@4.0_lost0.05']:6.1f}, 1GB {r['ssd@1.0_lost0.05']:6.1f}")
        out[lab] = res
    (E6 / "robust.json").write_text(json.dumps(out, indent=1))
    print(f"\n-> {E6 / 'robust.json'}")


if __name__ == "__main__":
    main()
