"""Phase 2b: given a human-labelled verdict unit, which earlier unit does it reject? Online, model-internal scorers only.

Scorers (candidates are units j < v; signals come from signals.py, so they use nothing after the verdict):
  T3 recency      j = v - 1                                   (the floor)
  T1 attn_mean    attention from the verdict onto j, averaged over all layers and KV heads
  T1 attn_best    the single (layer, KV head, raw|per-token) chosen leave-one-trace-out
  T1 attn_top16   the 16 best (layer, KV head, norm) options on the other traces, scores averaged
  T2 hsim         cosine similarity of hidden states (verdict vs j), layer and last|mean chosen leave-one-trace-out
"oracle" rows pick the option on all traces including the scored one: an upper bound, not a result.
Accuracy is per verdict unit: a hit if the prediction is within W units of any human target of that verdict.
"near" = the nearest target is in the current attempt (no other verdict in between); "far" = otherwise.
"attempt" = the prediction lies in the same attempt as a target (attempts are split at the human verdict units).
Each scorer is compared with recency on exact hits: trace-level bootstrap 95% CI of the difference, exact McNemar p.

Usage: python target_select.py --units data/units_rf_v0_human_1.jsonl --signals outputs/signals/units_rf_v0_human_1
Writes: outputs/target_select_<units stem>.json (summary + per-verdict predictions, used by compaction/fidelity.py)
"""
import argparse
import bisect
import json
from math import comb
from pathlib import Path

import numpy as np

import config
from common import read_jsonl

WS = (0, 2, 5)
TOP_M = 16
N_BOOT = 10000


def verdicts_of(tr):
    """[(v, targets, near)] for every verdict unit with at least one earlier target."""
    vt = {}
    for r in tr["retractions"]:
        vt.setdefault(r["verdict_u"], set()).add(r["target_u"])
    vs = sorted(vt)
    out = []
    for v in vs:
        t_near = max(vt[v])
        between = sum(t_near < w < v for w in vs)
        out.append((v, sorted(vt[v]), between == 0))
    return out


def hits(pred, targets):
    d = min(abs(pred - t) for t in targets)
    return [d <= w for w in WS]


def mcnemar_p(a, b):
    """Exact two-sided McNemar p-value for paired boolean arrays."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(diff, groups, seed=0, digits=3):
    """95% CI of mean(diff), resampling whole traces. digits=None returns unrounded values (use those for decisions)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    per = [diff[groups == g] for g in ids]
    means = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(ids), len(ids))
        means.append(np.concatenate([per[i] for i in pick]).mean())
    ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return ci if digits is None else [round(x, digits) for x in ci]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--signals", required=True)
    args = ap.parse_args()
    sig_dir = Path(args.signals)

    rows = []          # one per verdict: trace, verdict, targets, near, attempt boundaries, score vectors of every option
    attn_opts = None
    for ti, tr in enumerate(read_jsonl(args.units)):
        f = sig_dir / f"{tr['trace_id']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        A = z["attn"].astype(np.float32)                  # [L, KV, C, C]
        cnt = np.maximum(z["counts"], 1)
        hl, hm = z["h_last"].astype(np.float32), z["h_mean"].astype(np.float32)
        L, KV = A.shape[:2]
        if attn_opts is None:
            attn_opts = [(l, g, nm) for l in range(L) for g in range(KV) for nm in (0, 1)]
        vlist = verdicts_of(tr)
        bounds = [v for v, _, _ in vlist]
        for v, targets, near in vlist:
            if v < 1:
                continue
            cols = np.arange(1, v + 1)                    # units 0..v-1 are columns 1..v
            raw = A[:, :, v + 1, cols]                    # [L, KV, v]
            per_tok = raw / cnt[cols]
            attn = np.stack([raw, per_tok], axis=-2)      # [L, KV, 2, v]
            sims = []
            for h in (hl, hm):
                if h.size == 0:
                    continue
                q = h[:, v + 1]                           # [nl, hidden]
                c = h[:, cols]                            # [nl, v, hidden]
                sims.append(np.einsum("ld,lvd->lv", q, c) /
                            (np.linalg.norm(q, axis=-1)[:, None] * np.linalg.norm(c, axis=-1) + 1e-6))
            rows.append({"trace": ti, "trace_id": tr["trace_id"], "v": v, "targets": targets, "near": near,
                         "bounds": bounds, "attn": attn.reshape(-1, v),
                         "hsim": np.concatenate(sims) if sims else None})
    if not rows:
        raise SystemExit("no signal files found")

    tr_idx = np.array([r["trace"] for r in rows])
    near = np.array([r["near"] for r in rows])
    report = {"verdicts": len(rows), "near": int(near.sum())}
    preds = {}

    def attempt_hit(r, p):
        a = lambda u: bisect.bisect_right(r["bounds"], u)   # attempt index: verdicts at or before u
        return any(a(p) == a(t) for t in r["targets"])

    def summarize(name, pred):
        pred = [int(p) for p in pred]
        hit = np.array([hits(p, r["targets"]) for p, r in zip(pred, rows)])
        preds[name] = pred
        report[name] = {f"W={w}": round(float(hit[:, i].mean()), 3) for i, w in enumerate(WS)}
        report[name]["attempt"] = round(float(np.mean([attempt_hit(r, p) for p, r in zip(pred, rows)])), 3)
        report[name]["near_W=0"] = round(float(hit[near, 0].mean()), 3) if near.any() else None
        report[name]["far_W=0"] = round(float(hit[~near, 0].mean()), 3) if (~near).any() else None

    def option_preds(key):
        """[options, verdicts] argmax prediction of every option."""
        return np.stack([np.array([int(np.argmax(r[key][o])) for r in rows]) for o in range(rows[0][key].shape[0])])

    summarize("T3_recency", [r["v"] - 1 for r in rows])
    summarize("T1_attn_mean", [np.argmax(r["attn"].reshape(-1, 2, r["v"])[:, 0].mean(0)) for r in rows])

    for key, label in (("attn", "T1_attn"), ("hsim", "T2_hsim")):
        if rows[0][key] is None:
            continue
        P = option_preds(key)                             # [O, N]
        exact = np.stack([[min(abs(P[o, k] - t) for t in rows[k]["targets"]) == 0 for k in range(len(rows))]
                          for o in range(P.shape[0])]).astype(np.float32)          # [O, N]
        best, top = np.zeros(len(rows), int), np.zeros(len(rows), int)
        for t in np.unique(tr_idx):
            held = tr_idx == t
            score = exact[:, ~held].sum(1)
            best[held] = P[int(np.argmax(score)), held]
            if key == "attn":
                sel = np.argsort(-score)[:TOP_M]
                for k in np.where(held)[0]:
                    top[k] = int(np.argmax(rows[k][key][sel].mean(0)))
        summarize(f"{label}_best_LOTO", best)
        if key == "attn":
            summarize(f"{label}_top{TOP_M}_LOTO", top)
            o = int(np.argmax(exact.sum(1)))
            report[f"{label}_oracle_option"] = dict(zip(("layer", "kv_head", "per_token"), attn_opts[o]))
        summarize(f"{label}_oracle_UPPER_BOUND", P[int(np.argmax(exact.sum(1)))])

    rec = np.array([hits(p, r["targets"])[0] for p, r in zip(preds["T3_recency"], rows)])
    report["vs_recency_exact"] = {}
    for name, pred in preds.items():
        if name == "T3_recency" or "UPPER_BOUND" in name:
            continue
        h = np.array([hits(p, r["targets"])[0] for p, r in zip(pred, rows)])
        report["vs_recency_exact"][name] = {"diff": round(float(h.mean() - rec.mean()), 3),
                                            "CI95_trace_bootstrap": boot_ci(h.astype(float) - rec, tr_idx),
                                            "mcnemar_p": round(mcnemar_p(h, rec), 4)}
    report["per_verdict"] = [{"trace_id": r["trace_id"], "v": r["v"], "targets": r["targets"], "near": bool(r["near"]),
                              **{name: preds[name][k] for name in preds}} for k, r in enumerate(rows)]

    out = config.OUT_DIR / f"target_select_{Path(args.units).stem}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{report['verdicts']} human verdicts ({report['near']} near, {report['verdicts'] - report['near']} far)")
    print("Human ceiling (annotator 2 vs 1, exact target given a matched verdict): 0.941\n")
    print("| scorer | W=0 | W=2 | W=5 | same attempt | near W=0 | far W=0 |\n|---|---|---|---|---|---|---|")
    for k, v in report.items():
        if isinstance(v, dict) and "W=0" in v:
            print(f"| {k} | {v['W=0']} | {v['W=2']} | {v['W=5']} | {v['attempt']} | {v['near_W=0']} | {v['far_W=0']} |")
    print("\n| vs recency (exact) | diff | 95% CI (trace bootstrap) | McNemar p |\n|---|---|---|---|")
    for k, v in report["vs_recency_exact"].items():
        print(f"| {k} | {v['diff']} | {v['CI95_trace_bootstrap']} | {v['mcnemar_p']} |")
    print(f"\nfull report -> {out}")


if __name__ == "__main__":
    main()
