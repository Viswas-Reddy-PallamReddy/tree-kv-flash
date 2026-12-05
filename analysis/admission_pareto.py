"""Trade-off curves for SSD admission of evicted branch KV (no recompute for kept spans; dropped spans that come back are
recomputed). Each policy decides per evicted span (rq1_census spans.csv) whether to keep it (memory buffer -> SSD) or
drop it. Compared at equal conditions (same trace, GPU pool, shared FIFO memory buffer):

  blind (ours)     agnostic GBDT P(ever reused), trained only on OTHER models' runs; threshold sweep
  KVLearn-style    logistic regression on the feature families KVLearn names (prefix length, radix-tree depth,
                   recency, frequency), same training data; threshold sweep. A proxy, not the KVLearn system
  reuse>=K         production frequency filter described by Gandalf / LRU-K (write only after K prior hits); K=1,2,3
  keep_alive       write everything still alive; oracle = keep only what comes back

Also: permutation importance of the blind model's features (AUC drop) on unseen-model node samples.
Outputs runs/e6/pareto.json and PNG charts in runs/e6/fig/.
Usage (from analysis/): ~/pkvenv/bin/python admission_pareto.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features_engine_only import AGN, RUNS as L3B_RUNS, load, samples
from admission_buffer_sim import E6, NEW_RUNS, TESTS, score_spans, simulate, train
from admission_no_recompute import wall_of

FIG = E6 / "fig"
KVL = [AGN.index(f) for f in ("ctx_tok", "depth", "idle", "hits")]       # KVLearn-named feature families
THS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7]
BUFS = [1.0, 4.0]
SHOW = ["Llama-8B MCTS", "L3B hard MCTS", "Llama-8B BFS", "L3B hard BFS"]


def train_lr(runs):
    Xs, ev = [], []
    for _, run in runs:
        _, trees = load(run)
        X, _, _, e = samples(trees, 8)
        Xs.append(X[:, KVL]); ev.append(e)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.vstack(Xs), np.concatenate(ev))


class Proj:
    """Wrap a model so score_spans' full agnostic feature vector is projected to the KVLearn-style subset."""
    def __init__(self, m):
        self.m = m

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X)[:, KVL])


def load_spans(csvf, run, pool):
    out = []
    for r in csv.DictReader(open(E6 / csvf)):
        if r["run"] != run or int(r["pool_tokens"]) != pool:
            continue
        out.append({"problem": r["problem"], "node": r["node"], "t_evict": float(r["t_evict"]), "tokens": int(r["tokens"]),
                    "came_back": int(r["came_back"]), "back_tokens": int(r["back_tokens"] or 0),
                    "pause_s": float(r["pause_s"] or 0), "t_dead": float(r["t_dead"]), "hits": int(r["hit_count"] or 0)})
    return out


def point(spans, keep_mask, back, tok, bpt):
    keep = np.where(keep_mask, tok, 0)
    lost = float(back[~keep_mask].sum()) / max(1.0, back.sum())
    r = {"lost": lost}
    for b in BUFS:
        s = simulate(spans, keep, np.ones(len(spans)), b * 1e9, bpt)
        r[f"ssd@{b}"] = s["ssd_GB"]; r["mem_noSSD"] = s["no_ssd_mem_GB"]
    return r


def at_loss(curve, b, target):
    """SSD GB at a given lost share, linear interpolation along the curve sorted by loss."""
    pts = sorted((c["lost"], c[f"ssd@{b}"]) for c in curve)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if target <= xs[0]:
        return ys[0]
    if target >= xs[-1]:
        return ys[-1]
    return float(np.interp(target, xs, ys))


def main():
    FIG.mkdir(exist_ok=True)
    print("training: blind GBDT and KVLearn-style LR, each on Llama-3B runs (for other models) and on other models (for Llama-3B)")
    gb_l3b, gb_new = train(L3B_RUNS), train(NEW_RUNS)
    lr_l3b, lr_new = train_lr(L3B_RUNS), train_lr(NEW_RUNS)
    out = {}
    for lab, run, csvf, pool, bpt, prov in TESTS:
        if lab not in SHOW:
            continue
        spans = load_spans(csvf, run, pool)
        l3b = lab.startswith("L3B")
        p_gb = score_spans(run, spans, gb_new if l3b else gb_l3b)
        p_lr = score_spans(run, spans, Proj(lr_new if l3b else lr_l3b))
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        back = np.array([s["back_tokens"] * s["came_back"] for s in spans], float)
        tok = np.array([s["tokens"] for s in spans], float)
        hits = np.array([s["hits"] for s in spans])
        cb = np.array([s["came_back"] for s in spans])
        res = {"keep_alive": point(spans, alive, back, tok, bpt),
               "oracle": {"lost": 0.0, **{f"ssd@{b}": simulate(spans, back, np.ones(len(spans)), b * 1e9, bpt)["ssd_GB"] for b in BUFS}},
               "blind": [dict(th=t, **point(spans, alive & (p_gb >= t), back, tok, bpt)) for t in THS],
               "kvlearn_style": [dict(th=t, **point(spans, alive & (p_lr >= t), back, tok, bpt)) for t in THS],
               "reuse_ge_K": [dict(K=k, **point(spans, alive & (hits >= k), back, tok, bpt)) for k in (1, 2, 3)],
               "span_auc": {"blind": roc_auc_score(cb, p_gb), "kvlearn_style": roc_auc_score(cb, p_lr),
                            "hits": roc_auc_score(cb, hits)},
               "wall_s": wall_of(run), "bpt": bpt, "bpt_prov": prov}
        for b in BUFS:
            res[f"at3pct@{b}"] = {k: at_loss(res[k], b, 0.03) for k in ("blind", "kvlearn_style")}
        out[lab] = res
        print(f"\n== {lab}: span-level AUC (came back) blind {res['span_auc']['blind']:.3f} | KVLearn-style "
              f"{res['span_auc']['kvlearn_style']:.3f} | hit count {res['span_auc']['hits']:.3f}")
        for b in BUFS:
            print(f"   buffer {b:g} GB: keep_alive {res['keep_alive'][f'ssd@{b}']:.1f} GB, oracle {res['oracle'][f'ssd@{b}']:.1f} GB")
            for name in ("blind", "kvlearn_style"):
                print(f"     {name:14s} " + "  ".join(f"p>={c['th']}: {c[f'ssd@{b}']:.1f}GB/{c['lost']:.1%}" for c in res[name]))
            print("     reuse>=K       " + "  ".join(f"K={c['K']}: {c[f'ssd@{b}']:.1f}GB/{c['lost']:.1%}" for c in res["reuse_ge_K"]))
            print(f"     SSD GB at 3% lost: blind {res[f'at3pct@{b}']['blind']:.1f} | KVLearn-style {res[f'at3pct@{b}']['kvlearn_style']:.1f}")

    # permutation importance of the blind model on an unseen model (node samples, label = ever reused)
    _, trees = load("meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard")
    X, _, _, ev = samples(trees, 8)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ev), size=min(60000, len(ev)), replace=False)
    X, ev = X[idx], ev[idx]
    base = roc_auc_score(ev, gb_l3b.predict_proba(X)[:, 1])
    imp = {}
    for j, f in enumerate(AGN):
        drops = []
        for rep in range(3):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(ev, gb_l3b.predict_proba(Xp)[:, 1]))
        imp[f] = float(np.mean(drops))
    out["importance_llama8b_mcts"] = {"base_auc": base, "auc_drop": imp}
    print(f"\npermutation importance (Llama-8B MCTS, frozen Llama-3B model, base AUC {base:.3f}):")
    for f, v in sorted(imp.items(), key=lambda x: -x[1]):
        print(f"   {f:12s} {v:+.3f}")
    (E6 / "pareto.json").write_text(json.dumps(out, indent=1))
    print(f"\n-> {E6 / 'pareto.json'}")


if __name__ == "__main__":
    main()
