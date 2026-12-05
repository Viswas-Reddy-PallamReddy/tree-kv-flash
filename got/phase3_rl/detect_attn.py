"""Step 8c: a training-free verdict detector from the model's own long-range attention ("Direction 2").

Idea: when the model retracts, a few "receiver" heads suddenly look far back at the attempt being rejected. So a unit
u is flagged as a verdict when the long-range attention mass of those heads jumps. No probe is trained: the heads are
chosen without labels (receiver-head kurtosis, as in target_rank.py / Thought Anchors arXiv 2506.19143) and the only
fitted number is a threshold, chosen on the other traces (leave-one-trace-out).

Per head (layer l, KV group g) and unit u (signal row u+1, sentence level, from signals.py):
  B(u) = attention mass on units <= u-6  /  attention mass on units 0..u      (prompt / sink column excluded)
Scores, each averaged over a head set:
  raw   B(u)
  z     online z-score of B(u) against the same trace's earlier units (0 until 5 earlier units exist)
  jump  B(u) - B(u-1)
Head sets: receiver16, receiver32 (label-free), all (every head), oracle16 (the 16 heads with the best AP on the other
traces: the only label-driven choice, an upper bound). "ahead" rows use unit u-1's score to flag u before it is written;
"gated" rows also require the cue word rule (M0).

Compared with cue words alone and with the trained hidden-state probe (hmean, layer 31: F1 ~0.5 in Step 8b), with
trace-bootstrap CIs of the F1 and AP differences.

Usage: python detect_attn.py --units data/units_rf_v0_human_1.jsonl --signals outputs/signals/units_rf_v0_human_1
Writes: outputs/detect_attn_<units stem>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import config
from common import read_jsonl
from detect_probe import loto, scores, unit_features
from target_rank import receiver_heads

FAR = 6               # "far" = units at least this many back, as in detect_probe.py's attention features
MIN_HIST = 5          # earlier units needed before the online z-score is defined
PROBE_LAYER = 31      # best mean-pooled probe layer in Step 8b
N_BOOT = 2000


def long_range_mass(A):
    """A [L, KV, C, C] (row = unit u+1, column = unit j+1, column 0 = prompt) -> B [L, KV, U]."""
    A = A.astype(np.float32)
    U = A.shape[-1] - 1
    cs = np.cumsum(A, -1)                                 # cs[..., r, c] = mass on columns 0..c
    B = np.zeros(A.shape[:2] + (U,), np.float32)
    for u in range(U):
        r = u + 1
        den = cs[..., r, r] - cs[..., r, 0]               # units 0..u
        far = cs[..., r, u - FAR + 1] - cs[..., r, 0] if u - FAR + 1 >= 1 else 0.0   # units 0..u-FAR
        B[..., u] = np.where(den > 0, far / np.maximum(den, 1e-9), 0.0)
    return B


def kinds(b):
    """b [U] (one head or a head-set mean) -> {raw, z, jump}, each [U], computed online (past units only)."""
    z = np.zeros_like(b)
    for u in range(MIN_HIST, len(b)):
        h = b[:u]
        z[u] = (b[u] - h.mean()) / (h.std() + 1e-6)
    jump = np.concatenate([[0.0], np.diff(b)]).astype(b.dtype)
    return {"raw": b, "z": z, "jump": jump}


def best_threshold(s, y):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-9)
    return t[int(np.argmax(f))] if len(t) else np.inf


def loto_threshold(s, y, groups):
    pred = np.zeros(len(y), bool)
    for g in np.unique(groups):
        tr = groups != g
        pred[~tr] = s[~tr] >= best_threshold(s[tr], y[tr])
    return pred


def evaluate(s, y, groups, cue):
    from sklearn.metrics import roc_auc_score
    pred = loto_threshold(s, y, groups)
    out = scores(y, pred, s)
    out["AUROC"] = round(float(roc_auc_score(y, s)), 3)
    out["gated_by_cue"] = scores(y, pred & cue)
    return out, pred


def f1_of(y, pred):
    tp = (pred & (y == 1)).sum()
    return 2 * tp / max(pred.sum() + (y == 1).sum(), 1)


def paired_boot(y, groups, a, b, metric, seed=0):
    """Mean and 95% CI of metric(a) - metric(b), resampling whole traces. a, b: predictions (F1) or scores (AP)."""
    from sklearn.metrics import average_precision_score
    fn = f1_of if metric == "F1" else average_precision_score
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in ids]
    diffs = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(ids), len(ids))])
        if y[sel].sum() == 0:
            continue
        diffs.append(fn(y[sel], a[sel]) - fn(y[sel], b[sel]))
    return {"diff": round(float(fn(y, a) - fn(y, b)), 4),
            "CI95": [round(float(np.percentile(diffs, q)), 4) for q in (2.5, 97.5)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--oracle-k", type=int, default=16)
    args = ap.parse_args()
    from sklearn.metrics import average_precision_score
    sig = Path(args.signals)
    meta = json.loads((sig / "meta.json").read_text(encoding="utf-8"))

    feats, Bs, As, groups = [], [], [], []
    for ti, tr in enumerate(read_jsonl(args.units)):
        f = sig / f"{tr['trace_id']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        feats.append(unit_features(tr, z))
        As.append(z["attn"].astype(np.float32))
        Bs.append(long_range_mass(As[-1]))
        groups.append(np.full(len(feats[-1]["y"]), ti))
    if not feats:
        raise SystemExit("no signal files found")
    y = np.concatenate([d["y"] for d in feats])
    cue = np.concatenate([d["cue"][:, 0] for d in feats]).astype(bool)
    groups = np.concatenate(groups)
    L, KV = Bs[0].shape[:2]

    heads, _ = receiver_heads(As, k=32)                   # label-free
    del As
    report = {"units": int(len(y)), "verdicts": int(y.sum()), "base_rate": round(float(y.mean()), 3),
              "receiver_heads": heads, "far_units": FAR, "detectors": {}}

    def setscore(hs, kind, ahead=False):
        """Concatenated score over traces for head set hs [(l, g)], one score kind; ahead = shifted by one unit."""
        out = []
        for B in Bs:
            b = np.mean([B[l, g] for l, g in hs], 0) if hs else B.mean((0, 1))
            s = kinds(b)[kind]
            out.append(np.concatenate([[s.min() if len(s) else 0.0], s[:-1]]) if ahead else s)
        return np.concatenate(out)

    # Per-head scores, for the oracle head choice (on the other traces only)
    per_head = {k: np.stack([np.concatenate([kinds(B[l, g])[k] for B in Bs]) for l in range(L) for g in range(KV)])
                for k in ("raw", "z", "jump")}

    def oracle(kind, ahead=False):
        s = np.zeros(len(y))
        for g in np.unique(groups):
            tr = groups != g
            ap_h = np.array([average_precision_score(y[tr], h[tr]) for h in per_head[kind]])
            top = [divmod(int(i), KV) for i in np.argsort(-ap_h)[:args.oracle_k]]
            s[~tr] = setscore(top, kind, ahead)[~tr]
        return s

    preds, probs = {}, {}
    sets = {"receiver16": heads[:16], "receiver32": heads[:32], "all": None}
    for kind in ("raw", "z", "jump"):
        for ahead in (False, True):
            for name, hs in list(sets.items()) + [(f"oracle{args.oracle_k}", "oracle")]:
                key = f"{'ahead:' if ahead else ''}{name}:{kind}"
                if hs == "oracle":
                    s = oracle(kind, ahead)
                else:
                    s = setscore(hs, kind, ahead)
                res, pred = evaluate(s, y, groups, cue)
                if kind == "raw" and not ahead:
                    res["mean_B_verdict"] = round(float(s[y == 1].mean()), 4)
                    res["mean_B_other"] = round(float(s[y == 0].mean()), 4)
                report["detectors"][key] = res
                preds[key], probs[key] = pred, s
                print(f"done {key}", flush=True)

    # References: cue words, and the trained hidden-state probe (recomputed here so the comparison is paired)
    report["M0_cue_only"] = scores(y, cue)
    li = meta["h_layers"].index(PROBE_LAYER)
    X = np.concatenate([d["hmean"][:, li] for d in feats])
    p_probe = loto(X, y, groups)
    report[f"probe_hmean_L{PROBE_LAYER}"] = scores(y, p_probe >= 0.5, p_probe)
    preds["probe"], probs["probe"], preds["cue"] = p_probe >= 0.5, p_probe, cue

    # Paired comparisons for the label-free receiver16 detectors
    report["paired"] = {}
    for key in ("receiver16:raw", "receiver16:z", "receiver16:jump", "ahead:receiver16:z"):
        report["paired"][key] = {
            "F1_minus_cue": paired_boot(y, groups, preds[key], preds["cue"], "F1"),
            "F1_minus_probe": paired_boot(y, groups, preds[key], preds["probe"], "F1"),
            "AP_minus_probe": paired_boot(y, groups, probs[key], probs["probe"], "AP")}

    out = config.OUT_DIR / f"detect_attn_{Path(args.units).stem}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n{report['units']} units, {report['verdicts']} human verdicts (base rate {report['base_rate']})")
    print(f"receiver heads (layer, KV group), label-free: {heads[:16]}\n")
    print("| detector | precision | recall | F1 | AP | AUROC | F1 gated by cue |\n|---|---|---|---|---|---|---|")
    for k, v in report["detectors"].items():
        print(f"| {k} | {v['precision']} | {v['recall']} | {v['F1']} | {v['AP']} | {v['AUROC']} | "
              f"{v['gated_by_cue']['F1']} |")
    for k in ("M0_cue_only", f"probe_hmean_L{PROBE_LAYER}"):
        v = report[k]
        print(f"| {k} (reference) | {v['precision']} | {v['recall']} | {v['F1']} | {v.get('AP', '-')} | - | - |")
    print("\nPaired differences (trace bootstrap):")
    for k, v in report["paired"].items():
        print(f"  {k}: " + "; ".join(f"{m} {d['diff']} {d['CI95']}" for m, d in v.items()))
    print(f"\nfull report -> {out}")


if __name__ == "__main__":
    main()
