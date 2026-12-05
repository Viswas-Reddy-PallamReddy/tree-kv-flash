"""Online adaptation of blind admission to a NEW branching shape (no future knowledge).

Frozen: the GBDT trained on Llama-3.2-3B tree runs only (as in flash_search_shapes.py).
Online: at time T (= 20% of the run's wall clock) retrain on Llama-3B spans + this run's spans whose fate was already
known before T (came back, or died); apply to spans evicted after T. Both evaluated on spans evicted after T only.
Metrics on that test part: AUC of P(comes back), host GB / NAND-free writes through the 1 GB buffer (pipeline.place),
share of returning tokens recomputed, and the oracle / write-back for reference.
Usage (from analysis/): ~/pkvenv/bin/python gate_online_adapt.py
"""
import json
import pickle
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import flash_ftl_sim as ftl_sim
from flash_ftl_sim import prepare
from flash_pipeline import place
from admission_buffer_sim import E6
from flash_search_shapes import BPT, RUNS

WARM = 0.2


def resolved_at(s):
    return s["t_evict"] + s["pause_s"] if s["came_back"] else s["t_dead"]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    m_l3b, _ = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    base = []
    for lab in ("L3B MCTS", "L3B BFS"):
        sp, F, _, _ = prepare(lab, m_l3b)
        base.append((F, np.array([s["came_back"] for s in sp])))
    Xb, yb = np.vstack([b[0] for b in base]), np.concatenate([b[1] for b in base])
    out = []
    print(f"{'run':22s} {'test GB':>7s} {'back':>5s} | {'policy':22s} {'AUC':>5s} {'host GB':>7s} {'recomp':>6s}")
    for lab, (run, csvf, pool) in RUNS.items():
        ftl_sim.RUNS[lab] = (run, csvf, pool, BPT)
        spans, F, p, bpt = prepare(lab, m_l3b)
        y = np.array([s["came_back"] for s in spans])
        te = np.array([s["t_evict"] for s in spans]); rs = np.array([resolved_at(s) for s in spans])
        T = te.min() + WARM * (te.max() - te.min())
        tr, ts = rs < T, te >= T
        if ts.sum() == 0 or y[ts].sum() == 0:
            print(f"{lab:22s} nothing comes back after T -- skipped")
            continue
        X = np.vstack([Xb, F[tr]]); yy = np.concatenate([yb, y[tr]])
        w = np.concatenate([np.ones(len(yb)), np.full(tr.sum(), max(1.0, len(yb) / max(1, tr.sum())) * 0.5)])
        m_on = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(X, yy, sample_weight=w)
        p_on = m_on.predict_proba(F)[:, 1]
        sub = [spans[i] for i in np.where(ts)[0]]
        alive = np.array([s["t_evict"] < s["t_dead"] for s in sub])
        back = np.array([s["back_tokens"] * s["came_back"] for s in sub], float)
        tok = np.array([s["tokens"] for s in sub], float)
        print(f"{lab:22s} {tok.sum() * bpt / 1e9:7.1f} {y[ts].mean():5.0%} | (trained online on {tr.sum()} resolved spans)")
        pols = {"write-back (alive)": (alive, None), "blind frozen p>=0.1": (alive & (p[ts] >= 0.1), p[ts]),
                "blind online p>=0.1": (alive & (p_on[ts] >= 0.1), p_on[ts]), "oracle": (back > 0, None)}
        for name, (keep, score) in pols.items():
            wr, fate, _ = place(sub, keep, bpt, 1e9)
            host = sum(x[2] for x in wr) / 1e9
            rec = sum(back[k] for k in range(len(sub)) if back[k] > 0 and fate[k] == "drop") / max(1.0, back.sum())
            auc = roc_auc_score(y[ts], score) if score is not None else float("nan")
            print(f"{'':22s} {'':7s} {'':5s} | {name:22s} {auc:5.2f} {host:7.1f} {rec:6.1%}")
            out.append({"run": lab, "policy": name, "auc": auc, "host_GB": host, "recomputed": rec})
    (E6 / "online_adapt.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"-> {E6 / 'online_adapt.json'}")


if __name__ == "__main__":
    main()
