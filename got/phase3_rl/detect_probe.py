"""Phase 2a: is unit u a retraction verdict? Online features from the generating model only, scored on human gold.

Features of unit u use only tokens up to the end of u (from signals.py):
  cue    D1: the unit starts with a transition word (M0's rule from methods.py)
  ent    entropy before the unit's first token, and max / mean entropy inside the unit
  attn   D3: per layer (mean over KV heads), the unit's attention mass on itself, on the previous unit,
         on units 6+ back, on the prompt, and the entropy of its attention over units
  hid    D2: decoder-layer output at the unit's last token (one layer at a time)
  hmean  the same, averaged over the unit's tokens
  ahead  the decoder-layer output at the last token BEFORE the unit: predicts a verdict before it is written
Probes are L2 logistic regressions (balanced class weights), trained leave-one-trace-out on the human-labelled
traces, so these are also the "human labels only" numbers the paper needs.

Reported per feature set: average precision (threshold-free), and precision / recall / F1 at p = 0.5.
"gated" rows = cue AND probe, i.e. the probe filters M0's candidates.

Usage: python detect_probe.py --units data/units_rf_v0_human_1.jsonl --signals outputs/signals/units_rf_v0_human_1
Writes: outputs/detect_probe_<units stem>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import config
from common import read_jsonl
from methods import TRANSITION, _starts

DETECT_LAYER = 47


def unit_features(tr, z):
    A = z["attn"].astype(np.float32)                      # [L, KV, C, C]
    Am = A.mean(1)                                        # [L, C, C]
    ent = z["entropy"].astype(np.float32)
    ut = z["unit_tok"]
    hl = z["h_last"].astype(np.float32)
    hm = z["h_mean"].astype(np.float32)
    U = len(tr["units"])
    cue, entf, attf, y = [], [], [], np.zeros(U, dtype=int)
    for r in tr["retractions"]:
        y[r["verdict_u"]] = 1
    for u in range(U):
        s, e = tr["units"][u]
        cue.append(float(_starts(tr["reasoning"][s:e], TRANSITION)))
        a, b = ut[u + 1]
        if a < 0:
            entf.append([0.0, 0.0, 0.0])
        else:
            seg = ent[a:b + 1]
            entf.append([float(ent[a - 1]) if a > 0 else 0.0, float(seg.max()), float(seg.mean())])
        row = Am[:, u + 1, :u + 2]                         # [L, u+2]: prompt, units 0..u
        p = row / np.maximum(row.sum(-1, keepdims=True), 1e-9)
        far = p[:, 1:max(1, u - 4)].sum(-1)               # units 0 .. u-6 = columns 1 .. u-5
        prev = p[:, u] if u >= 1 else np.zeros(len(p))
        h = -(p * np.log(p + 1e-12)).sum(-1)
        attf.append(np.stack([p[:, u + 1], prev, far, p[:, 0], h], -1).ravel())
    return {"cue": np.array(cue)[:, None], "ent": np.array(entf), "attn": np.array(attf),
            "hid": hl[:, 1:U + 1].transpose(1, 0, 2) if hl.size else None,           # [U, nl, hidden], unit u
            "hmean": hm[:, 1:U + 1].transpose(1, 0, 2) if hm.size else None,
            "ahead": hl[:, 0:U].transpose(1, 0, 2) if hl.size else None,             # last token BEFORE unit u
            "y": y}


def loto(X, y, groups):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for g in np.unique(groups):
        tr = groups != g
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))
        clf.fit(X[tr], y[tr])
        p[~tr] = clf.predict_proba(X[~tr])[:, 1]
    return p


def scores(y, pred, prob=None):
    from sklearn.metrics import average_precision_score
    tp = int((pred & (y == 1)).sum())
    P = tp / max(int(pred.sum()), 1)
    R = tp / max(int(y.sum()), 1)
    out = {"precision": round(P, 3), "recall": round(R, 3), "F1": round(2 * P * R / max(P + R, 1e-9), 3)}
    if prob is not None:
        out["AP"] = round(float(average_precision_score(y, prob)), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--signals", required=True)
    args = ap.parse_args()
    sig = Path(args.signals)
    meta = json.loads((sig / "meta.json").read_text(encoding="utf-8"))
    feats, groups = [], []
    for ti, tr in enumerate(read_jsonl(args.units)):
        f = sig / f"{tr['trace_id']}.npz"
        if f.exists():
            d = unit_features(tr, np.load(f))
            feats.append(d)
            groups.append(np.full(len(d["y"]), ti))
    if not feats:
        raise SystemExit("no signal files found")
    cat = lambda k: np.concatenate([d[k] for d in feats])
    y, groups, cue = cat("y"), np.concatenate(groups), cat("cue")[:, 0].astype(bool)
    report = {"units": int(len(y)), "verdicts": int(y.sum()), "base_rate": round(float(y.mean()), 3),
              "M0_cue_only": scores(y, cue)}

    sets = {"ent": cat("ent"), "attn": cat("attn"), "attn+ent+cue": np.hstack([cat("attn"), cat("ent"), cat("cue")])}
    if feats[0]["hid"] is not None:
        H, Hm, Ha = cat("hid"), cat("hmean"), cat("ahead")    # [N, nl, hidden]
        for i, l in enumerate(meta["h_layers"]):
            sets[f"hid_L{l}"] = H[:, i]                   # last token of the unit
            sets[f"hmean_L{l}"] = Hm[:, i]                # mean over the unit's tokens
            sets[f"ahead_L{l}"] = Ha[:, i]                # last token BEFORE the unit: predicts it before it is written
        li = meta["h_layers"].index(config.M5_LAYER) if config.M5_LAYER in meta["h_layers"] else len(meta["h_layers"]) - 1
        sets[f"all(hid_L{meta['h_layers'][li]}+attn+ent+cue)"] = np.hstack([H[:, li], sets["attn+ent+cue"]])
        # Combinations at layer 47, the best single layer in Phase 2 (chosen on these traces: mildly optimistic)
        if DETECT_LAYER in meta["h_layers"]:
            i = meta["h_layers"].index(DETECT_LAYER)
            sets[f"hid_L{DETECT_LAYER}+ahead+cue"] = np.hstack([H[:, i], Ha[:, i], cat("cue")])
            sets[f"hid_L{DETECT_LAYER}+hmean+ahead+cue"] = np.hstack([H[:, i], Hm[:, i], Ha[:, i], cat("cue")])
    for name, X in sets.items():
        prob = loto(X, y, groups)
        report[name] = scores(y, prob >= 0.5, prob)
        report[name + "_gated_by_cue"] = scores(y, (prob >= 0.5) & cue)
        print(f"done {name}", flush=True)

    out = config.OUT_DIR / f"detect_probe_{Path(args.units).stem}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n{report['units']} units, {report['verdicts']} human verdicts (base rate {report['base_rate']})")
    print("Human ceiling (annotator 2 vs 1, edge level): verdict recall 0.895, precision 0.899\n")
    print("| features | precision | recall | F1 | AP |\n|---|---|---|---|---|")
    for k, v in report.items():
        if isinstance(v, dict):
            print(f"| {k} | {v['precision']} | {v['recall']} | {v['F1']} | {v.get('AP', '-')} |")
    print(f"\nfull report -> {out}")


if __name__ == "__main__":
    main()
