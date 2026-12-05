"""Can the controller predict, at eviction time, which KV is dead (never reused) and which will come back soon?

Data: rq1_census spans.csv rows = KV spans evicted from the GPU pool (exact-prefix block replay), each with the
controller snapshot at eviction and the outcome (came_back, pause_s, back_tokens, t_dead).
  1. used-once census: share of node KV (tree leaves) never used as a prefix by any child (nodes.jsonl)
  2. predictability: byte-weighted AUC of single signals and of learned models (logistic regression, gradient-boosted
     trees), out-of-fold with folds split by PROBLEM (no problem appears in train and test); plus transfer across runs
  3. placement without recompute: predicted-dead spans are not kept (a wrong guess = lost KV), kept spans enter a
     shared memory buffer, and on overflow the buffer spills its LOWEST-priority span to the SSD (priority = predicted
     reuse probability / predicted pause). Compared with keep_alive FIFO and the oracle from admission_no_recompute.py.
Usage (needs scikit-learn): python analysis/reuse_prediction.py
"""
import argparse
import csv
import heapq
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from admission_no_recompute import wall_of

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
FEATS = ["depth_tokens", "tokens", "idle_age_s", "hit_count", "N", "W", "value", "Q", "closed", "open_value_rank",
         "n_open", "rank_frac"]
DATASETS = [  # (label, spans csv, run, GPU pool tokens)
    ("W1 MCTS", "rq1_w1_mcts_k4_spans.csv", "llama_3_2_3b_instruct_math500_mcts_k4", 8192),
    ("W1 BFS", "rq1_w1_bfs_k4_spans.csv", "llama_3_2_3b_instruct_math500_bfs_k4", 8192),
    ("hard MCTS", "rq1_s4h_spans.csv", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard", 18720),
    ("hard MCTS 2GiB run", "rq1_s4h_spans.csv", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard_kv2", 18720),
    ("hard BFS", "rq1_w1b_bfs_k8_hard_spans.csv", "llama_3_2_3b_instruct_math500_l5_bfs_k8_hard", 8192),
]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(csv_name, run, pool):
    rows = []
    for r in csv.DictReader(open(E6 / csv_name)):
        if r["run"] != run or int(r["pool_tokens"]) != pool:
            continue
        s = {k: fnum(r[k]) for k in FEATS if k != "rank_frac" and k != "closed"}
        s["closed"] = 1.0 if r["closed"] == "True" else 0.0
        s["rank_frac"] = s["open_value_rank"] / s["n_open"] if s["n_open"] else float("nan")
        s.update(problem=r["problem"], t_evict=float(r["t_evict"]), t_dead=float(r["t_dead"]),
                 y=int(r["came_back"]), back=int(r["back_tokens"] or 0),
                 pause=float(r["pause_s"]) if r["pause_s"] else float("nan"))
        rows.append(s)
    return rows


def used_once(run):
    kids, size = defaultdict(int), {}
    for line in open(E6 / run / "nodes.jsonl"):
        n = json.loads(line)
        k = (n["problem"], n["node"])
        size[k] = len(n["new_ids"])
        if n["parent"] is not None:
            kids[(n["problem"], n["parent"])] += 1
    leaf = [k for k in size if kids[k] == 0]
    return len(leaf) / len(size), sum(size[k] for k in leaf) / sum(size.values())


def xy(rows):
    X = np.array([[r[f] for f in FEATS] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows])
    w = np.array([r["tokens"] for r in rows], dtype=float)
    g = np.array([r["problem"] for r in rows])
    return X, y, w, g


def models():
    return {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "gbdt": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)}


def oof(rows, kind, folds=5):
    """Out-of-fold P(reuse) and predicted log-pause, folds grouped by problem."""
    X, y, w, g = xy(rows)
    p = np.zeros(len(rows))
    lp = np.full(len(rows), np.nan)
    Xi = np.nan_to_num(X, nan=-1.0) if kind == "logreg" else X
    pause = np.array([r["pause"] for r in rows])
    for tr, te in GroupKFold(n_splits=min(folds, len(set(g)))).split(X, y, g):
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean()
        else:
            m = models()[kind]()
            fit_kw = {"logisticregression__sample_weight": w[tr]} if kind == "logreg" else {"sample_weight": w[tr]}
            m.fit(Xi[tr], y[tr], **fit_kw)
            p[te] = m.predict_proba(Xi[te])[:, 1]
        ret = tr[(y[tr] == 1) & np.isfinite(pause[tr])]
        if len(ret) > 20:
            rg = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X[ret], np.log1p(pause[ret]))
            lp[te] = rg.predict(X[te])
    return p, lp


def auc(y, s, w):
    return roc_auc_score(y, s, sample_weight=w) if 0 < y.sum() < len(y) else float("nan")


def threshold_for_recall(p, y, w, recall):
    """Largest threshold that still keeps >= recall of the RETURNING bytes."""
    idx = np.argsort(p)
    ret_w = (w * y)[idx]
    cum = np.cumsum(ret_w)
    lost_ok = (1 - recall) * ret_w.sum()
    k = np.searchsorted(cum, lost_ok, side="right")
    return p[idx][k] if k < len(p) else 1.0


def simulate(rows, keep, prio, buf_bytes, bpt):
    """No-recompute placement. keep[i]: span kept (else dropped; lost if it came back). prio[i]: higher stays in memory."""
    items = []
    lost = 0.0
    for i, r in enumerate(rows):
        if r["t_evict"] >= r["t_dead"]:
            continue                                     # already dead: nobody needs it
        if not keep[i]:
            lost += r["back"] * bpt if r["y"] else 0.0
            continue
        t_rel = r["t_evict"] + r["pause"] if r["y"] else r["t_dead"]
        items.append((r["t_evict"], max(t_rel, r["t_evict"]), r["tokens"] * bpt, r["y"], prio[i]))
    items.sort(key=lambda x: x[0])
    rel, where, heap = [], {}, []
    mem = ssd = written = read = 0.0
    for i, (te, tr, b, rd, pr) in enumerate(items):
        while rel and rel[0][0] <= te:
            _, j = heapq.heappop(rel)
            w_ = where.pop(j)
            if w_ == "mem":
                mem -= items[j][2]
            elif items[j][3]:
                read += items[j][2]
        heapq.heappush(rel, (tr, i))
        where[i] = "mem"
        mem += b
        heapq.heappush(heap, (pr, te, i))
        while mem > buf_bytes and heap:
            _, _, j = heapq.heappop(heap)
            if where.get(j) != "mem":
                continue
            where[j] = "ssd"; mem -= items[j][2]; written += items[j][2]
    for _, j in rel:
        if where.get(j) == "ssd" and items[j][3]:
            read += items[j][2]
    ret_total = sum(r["back"] for r in rows if r["y"] and r["t_evict"] < r["t_dead"]) * bpt
    return {"ssd_GB": written / 1e9, "read_GB": read / 1e9, "lost_GB": lost / 1e9,
            "lost_share": lost / ret_total if ret_total else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpt", type=float, default=114695.0, help="KV bytes/token, Llama-3.2-3B (measured)")
    ap.add_argument("--buffers", default="1,4")
    ap.add_argument("--out", default=str(E6 / "reuse_predict.json"))
    a = ap.parse_args()
    out = {}
    data = {}
    print("1. USED ONCE: tree leaves (KV never used as a prefix by any child)")
    for label, f, run, pool in DATASETS:
        nl, tl = used_once(run)
        rows = load(f, run, pool)
        data[label] = rows
        X, y, w, g = xy(rows)
        dead_b = (w * (1 - y)).sum() / w.sum()
        print(f"  {label:20s} leaves {nl:5.1%} of nodes, {tl:5.1%} of node tokens | evicted spans {len(rows):6d}, "
              f"never come back {dead_b:5.1%} of evicted bytes")
        out[label] = {"leaf_node_share": nl, "leaf_token_share": tl, "evicted_spans": len(rows),
                      "dead_byte_share": dead_b}

    print("\n2. PREDICTABILITY (byte-weighted AUC for 'comes back'; folds split by problem)")
    print("  " + f"{'':20s}" + "".join(f"{f[:9]:>10s}" for f in FEATS) + f"{'logreg':>9s}{'gbdt':>8s}")
    preds = {}
    for label, rows in data.items():
        X, y, w, g = xy(rows)
        single = []
        for j, f in enumerate(FEATS):
            col = np.nan_to_num(X[:, j], nan=np.nanmedian(X[:, j]) if np.isfinite(X[:, j]).any() else 0.0)
            v = auc(y, col, w)
            single.append(max(v, 1 - v) if np.isfinite(v) else v)      # direction-free strength of one signal
        p_lr, _ = oof(rows, "logreg")
        p_gb, lp = oof(rows, "gbdt")
        preds[label] = (p_gb, lp)
        a_lr, a_gb = auc(y, p_lr, w), auc(y, p_gb, w)
        print("  " + f"{label:20s}" + "".join(f"{v:10.2f}" for v in single) + f"{a_lr:9.3f}{a_gb:8.3f}")
        out[label].update(single_auc=dict(zip(FEATS, single)), auc_logreg=a_lr, auc_gbdt=a_gb)

    print("\n   transfer (train on one run, test on another; gbdt):")
    for tr_l, te_l in [("W1 MCTS", "hard MCTS"), ("hard MCTS", "hard MCTS 2GiB run"), ("hard MCTS", "hard BFS"),
                       ("hard BFS", "hard MCTS")]:
        Xa, ya, wa, _ = xy(data[tr_l]); Xb, yb, wb, _ = xy(data[te_l])
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(Xa, ya, sample_weight=wa)
        v = auc(yb, m.predict_proba(Xb)[:, 1], wb)
        print(f"   {tr_l:>10s} -> {te_l:20s} AUC {v:.3f}")
        out.setdefault("transfer", {})[f"{tr_l} -> {te_l}"] = v

    print("\n3. PLACEMENT WITHOUT RECOMPUTE (shared memory buffer; SSD GB written; lost = returning KV dropped)")
    for label, rows in data.items():
        X, y, w, g = xy(rows)
        p, lp = preds[label]
        pause_hat = np.expm1(np.nan_to_num(lp, nan=np.nanmedian(lp) if np.isfinite(lp).any() else 0.0)) + 1.0
        wall = wall_of(next(run for l_, _, run, _ in DATASETS if l_ == label))
        n = len(rows)
        true_pause = np.array([r["pause"] if r["y"] else 1e9 for r in rows])
        pol = {"keep_alive FIFO": (np.ones(n, bool), np.array([r["t_evict"] for r in rows])),
               "keep_alive, prio p": (np.ones(n, bool), p),
               "keep_alive, prio p/pause": (np.ones(n, bool), p / pause_hat)}
        for rec in (0.999, 0.99, 0.95):
            th = threshold_for_recall(p, y, w, rec)
            pol[f"drop p<{th:.3f} (recall {rec:.1%}), prio p/pause"] = (p >= th, p / pause_hat)
        pol["oracle (keep returners, soonest first)"] = (y == 1, -true_pause)
        print(f"\n  {label} (wall {wall / 60:.1f} min)")
        print(f"   {'policy':48s}" + "".join(f"{'SSD GB @' + b + 'GB':>14s}" for b in a.buffers.split(","))
              + f"{'lost GB':>9s}{'lost %':>8s}")
        out[label]["placement"] = {}
        for name, (keep, prio) in pol.items():
            res = [simulate(rows, keep, prio, float(b) * 1e9, a.bpt) for b in a.buffers.split(",")]
            print(f"   {name:48s}" + "".join(f"{r_['ssd_GB']:14.2f}" for r_ in res)
                  + f"{res[0]['lost_GB']:9.2f}{res[0]['lost_share']:8.2%}")
            out[label]["placement"][name] = {b: r_ for b, r_ in zip(a.buffers.split(","), res)}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
