"""Step 3: a learned ranker for retraction targets, from the generating model's own signals (no LLM).

For every human verdict unit v, each earlier unit j < v is a candidate. A listwise (softmax over candidates) linear
model is trained leave-one-trace-out on the human traces and predicts argmax_j. Features of (v, j):
  dist     learned distance prior: log(1+d), 1/d, d==1, d==2, d<=5   (d = v - j)
  cand     candidate cue word (methods.TRANSITION) and log token length
  attn     attention from the verdict onto j for K "receiver heads", normalised over the candidates (log p).
           Heads are chosen WITHOUT labels, as in Thought Anchors (arXiv 2506.19143): highest kurtosis of the
           vertical score (mean attention a unit receives from units >= 4 later), averaged over all traces.
  colnorm  the same attention divided by the mean attention j receives from all rows up to v (log ratio):
           removes units that every sentence attends to.
  hid      |P z_v - P z_j| with z = mean hidden state at a middle layer and P a PCA fitted on the training traces
           (pairwise probe in the spirit of arXiv 2601.17593).
  lagK     attention pooled over the verdict and the next K units (online with a K-sentence delay).
Online feature sets use only rows up to the verdict. Reported as in target_select.py, with tests against recency.

Usage: python target_rank.py --units data/units_rf_v0_human_1.jsonl --signals outputs/signals/units_rf_v0_human_1
Writes: outputs/target_rank_<units stem>.json (summary + per-verdict predictions; fidelity.py --select-key can use them)
"""
import argparse
import bisect
import json
from pathlib import Path

import numpy as np

import config
from common import read_jsonl
from methods import TRANSITION, _starts
from target_select import WS, boot_ci, hits, mcnemar_p, verdicts_of

K_HEADS = 32
LAM = 1.0            # L2 strength of the listwise model (standardised features)
PCA_DIM = 32


def receiver_heads(As, k=K_HEADS, min_gap=4):
    """Label-free head ranking: kurtosis over units of each unit's vertical score, averaged over traces."""
    from scipy.stats import kurtosis
    score = None
    for A in As:                                          # [L, KV, C, C]
        C = A.shape[-1]
        if C < min_gap + 3:
            continue
        rows = np.arange(C)[:, None] >= np.arange(C)[None, :] + min_gap   # row i counts for column j if i >= j+gap
        rows[:, 0] = False                                # never score the prompt column
        cnt = rows.sum(0)
        ok = cnt > 0
        vert = (A * rows).sum(-2)[..., ok] / cnt[ok]      # [L, KV, n_ok]
        kt = kurtosis(vert, axis=-1, fisher=True, bias=False)
        kt = np.nan_to_num(kt)
        score = kt if score is None else score + kt
    flat = np.argsort(-score.ravel())[:k]
    return [divmod(int(i), score.shape[1]) for i in flat], score


def pair_features(tr, z, heads, v, lag, h_layer_idx):
    """Feature blocks for verdict v over candidates j = 0..v-1 (unit indices; signal columns are j+1)."""
    A = z["attn"]
    C = A.shape[-1]
    cand = np.arange(v)
    d = v - cand
    blocks = {"dist": np.stack([np.log1p(d), 1.0 / d, d == 1, d == 2, d <= 5], 1).astype(np.float32)}
    cnt = np.maximum(z["counts"], 1)
    texts = [tr["reasoning"][s:e] for s, e in tr["units"][:v]]
    blocks["cand"] = np.stack([[float(_starts(t, TRANSITION)) for t in texts], np.log(cnt[cand + 1])], 1)
    rows = list(range(v + 1, min(v + 2 + lag, C)))       # verdict row, plus `lag` later rows
    att = np.stack([A[l, g][rows].mean(0)[cand + 1] for l, g in heads], 1).astype(np.float32)   # [v, K]
    p = att / np.maximum(att.sum(0, keepdims=True), 1e-9)
    blocks["attn"] = np.log(p + 1e-6)
    colmean = np.stack([np.array([A[l, g][j + 2:v + 2, j + 1].mean() if j + 2 < v + 2 else A[l, g][v + 1, j + 1]
                                  for j in cand]) for l, g in heads], 1)
    blocks["colnorm"] = np.log((att + 1e-6) / (colmean + 1e-6))
    hm = z["h_mean"]
    blocks["hid_raw"] = (hm[h_layer_idx, v + 1].astype(np.float32), hm[h_layer_idx, cand + 1].astype(np.float32))
    return blocks


def fit_listwise(groups, lam=LAM):
    """groups: [(X [n, F], target index list)]. Minimises -log sum_{t in T} softmax(Xw)_t + lam/2 |w|^2."""
    from scipy.optimize import minimize
    F = groups[0][0].shape[1]

    def f(w):
        loss, grad = 0.5 * lam * w @ w, lam * w
        for X, T in groups:
            s = X @ w
            s = s - s.max()
            p = np.exp(s)
            p /= p.sum()
            pt = p[T].sum()
            loss -= np.log(pt + 1e-12)
            q = np.zeros_like(p)
            q[T] = p[T] / max(pt, 1e-12)
            grad = grad + X.T @ (p - q)
        return loss, grad

    return minimize(f, np.zeros(F), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--hid-layer", type=int, default=31, help="decoder layer for the pairwise hidden-state features")
    args = ap.parse_args()
    sig = Path(args.signals)
    meta = json.loads((sig / "meta.json").read_text(encoding="utf-8"))
    hl = meta["h_layers"]
    h_idx = hl.index(args.hid_layer) if args.hid_layer in hl else len(hl) // 2

    trs, zs = [], []
    for tr in read_jsonl(args.units):
        f = sig / f"{tr['trace_id']}.npz"
        if f.exists():
            trs.append(tr)
            zs.append({k: np.load(f)[k] for k in ("attn", "counts", "h_mean")})
    if not trs:
        raise SystemExit("no signal files found")
    for z in zs:
        z["attn"] = z["attn"].astype(np.float32)
    heads, _ = receiver_heads([z["attn"] for z in zs])
    print(f"{len(trs)} traces; receiver heads (layer, KV head), top 8: {heads[:8]}")

    sets = {"dist": ["dist"], "dist+cand": ["dist", "cand"], "attn": ["attn"], "dist+attn": ["dist", "attn"],
            "dist+cand+attn+colnorm": ["dist", "cand", "attn", "colnorm"],
            "dist+cand+attn+colnorm+hid": ["dist", "cand", "attn", "colnorm", "hid"]}
    lag_sets = {"lag1:dist+cand+attn+colnorm": 1, "lag2:dist+cand+attn+colnorm": 2}

    rows = []                                             # one per verdict
    for ti, (tr, z) in enumerate(zip(trs, zs)):
        vlist = verdicts_of(tr)
        bounds = [v for v, _, _ in vlist]
        for v, targets, near in vlist:
            if v < 1:
                continue
            r = {"trace": ti, "trace_id": tr["trace_id"], "v": v, "targets": targets, "near": near, "bounds": bounds,
                 "blocks": {0: pair_features(tr, z, heads, v, 0, h_idx)}}
            for lag in set(lag_sets.values()):
                r["blocks"][lag] = pair_features(tr, z, heads, v, lag, h_idx)
            rows.append(r)
    tr_idx = np.array([r["trace"] for r in rows])
    near = np.array([r["near"] for r in rows])

    def design(r, names, lag, pca):
        b = r["blocks"][lag]
        parts = []
        for nm in names:
            if nm == "hid":
                zv, zc = b["hid_raw"]
                parts.append(np.abs(pca(zc) - pca(zv[None])))
            else:
                parts.append(b[nm])
        return np.hstack(parts).astype(np.float64)

    preds = {"T3_recency": [r["v"] - 1 for r in rows]}
    for name, (names, lag) in {**{k: (v, 0) for k, v in sets.items()},
                               **{k: (sets["dist+cand+attn+colnorm"], l) for k, l in lag_sets.items()}}.items():
        pred = np.zeros(len(rows), int)
        for t in np.unique(tr_idx):
            train = [k for k in range(len(rows)) if tr_idx[k] != t]
            pca = None
            if "hid" in names:                            # PCA on the training traces' units only
                Z = np.concatenate([np.vstack([rows[k]["blocks"][lag]["hid_raw"][1], rows[k]["blocks"][lag]["hid_raw"][0]])
                                    for k in train])
                mu = Z.mean(0)
                _, _, Vt = np.linalg.svd(Z - mu, full_matrices=False)
                P = Vt[:PCA_DIM].T
                pca = lambda x, mu=mu, P=P: (x - mu) @ P
            Xs = [design(rows[k], names, lag, pca) for k in train]
            allX = np.vstack(Xs)
            m, s = allX.mean(0), allX.std(0) + 1e-6
            w = fit_listwise([((X - m) / s, rows[k]["targets"]) for X, k in zip(Xs, train)])
            for k in np.where(tr_idx == t)[0]:
                pred[k] = int(np.argmax(((design(rows[k], names, lag, pca) - m) / s) @ w))
        preds[name] = pred.tolist()
        print(f"done {name}", flush=True)

    def attempt_hit(r, p):
        a = lambda u: bisect.bisect_right(r["bounds"], u)
        return any(a(p) == a(t) for t in r["targets"])

    report = {"verdicts": len(rows), "near": int(near.sum()), "receiver_heads": heads, "hid_layer": hl[h_idx]}
    rec = np.array([hits(p, r["targets"])[0] for p, r in zip(preds["T3_recency"], rows)])
    for name, pred in preds.items():
        hit = np.array([hits(p, r["targets"]) for p, r in zip(pred, rows)])
        d = {f"W={w}": round(float(hit[:, i].mean()), 3) for i, w in enumerate(WS)}
        d["attempt"] = round(float(np.mean([attempt_hit(r, p) for p, r in zip(pred, rows)])), 3)
        d["near_W=0"] = round(float(hit[near, 0].mean()), 3)
        d["far_W=0"] = round(float(hit[~near, 0].mean()), 3)
        if name != "T3_recency":
            d["vs_recency_diff"] = round(float(hit[:, 0].mean() - rec.mean()), 3)
            d["vs_recency_CI95"] = boot_ci(hit[:, 0].astype(float) - rec, tr_idx)
            d["vs_recency_mcnemar_p"] = round(mcnemar_p(hit[:, 0], rec), 4)
        report[name] = d
    report["per_verdict"] = [{"trace_id": r["trace_id"], "v": r["v"], "targets": r["targets"], "near": bool(r["near"]),
                              **{n: preds[n][k] for n in preds}} for k, r in enumerate(rows)]

    out = config.OUT_DIR / f"target_rank_{Path(args.units).stem}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n{report['verdicts']} human verdicts. Phase 2 references: recency 0.293, best single head (LOTO) 0.374, "
          f"human 0.941. 'lag' rows wait 1-2 sentences after the verdict.\n")
    print("| ranker | W=0 | W=2 | W=5 | same attempt | near W=0 | far W=0 | vs recency (95% CI) | McNemar p |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in preds:
        d = report[name]
        print(f"| {name} | {d['W=0']} | {d['W=2']} | {d['W=5']} | {d['attempt']} | {d['near_W=0']} | {d['far_W=0']} | "
              f"{d.get('vs_recency_diff', '')} {d.get('vs_recency_CI95', '')} | {d.get('vs_recency_mcnemar_p', '')} |")
    print(f"\nfull report -> {out}")


if __name__ == "__main__":
    main()
