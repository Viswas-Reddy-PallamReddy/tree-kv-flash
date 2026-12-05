"""Robustness of the endurance results across runs and problems (laptop replay, no new GPU data):
  1. lifetime distribution of KV written to the SSD (p50/p90/p99), its write rate, and the SLC cache a 'fold late'
     policy needs (write rate x p90 / p99 lifetime); share of written bytes that die within 60 s / 5 min / 30 min
  2. the NAND-mode stack (TLC only vs dynamic SLC + idle fold 60 s vs SLC + fold-late) for MCTS AND best-first
  3. 95% bootstrap intervals (resampling problems, 2,000 draws) for: host-write reduction of blind admission vs
     write-back, and the share of written KV bytes that die within 30 min (what fold-late keeps out of TLC)
Usage (from analysis/): ~/pkvenv/bin/python flash_final_checks.py
"""
import json
import pickle
from collections import defaultdict

import numpy as np

from flash_ftl_sim import RUNS, prepare
from flash_pipeline import place
from admission_buffer_sim import E6
from flash_slc_sim import DRIVE_GB, RUNS_PER_DAY, TLC_PE, media

rng = np.random.default_rng(0)


def lifeyr(tlc_gb, slc_gb, pe):
    eq = tlc_gb + slc_gb * 3 * TLC_PE / pe
    return DRIVE_GB * TLC_PE / (eq * RUNS_PER_DAY * 365) if eq > 0 else float("inf")


def main():
    m_l3b, m_new = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    blind_for = {"L3B MCTS": m_new, "L3B BFS": m_new, "Llama-8B MCTS": m_l3b, "Llama-8B BFS": m_l3b}
    out = {}
    print(f"{'run':14s} {'stream':12s} {'host GB':>7s} {'MB/s':>5s} {'life p50/p90/p99 s':>20s} {'SLC need p90/p99 GB':>20s} "
          f"{'die<60s':>7s} {'<5min':>6s} {'<30min':>6s} | life yr TLC / SLC+fold60 / SLC+fold-late (30k, 10k)")
    for lab in RUNS:
        spans, F, p, bpt = prepare(lab, blind_for[lab])
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        res = {}
        for sname, keep in (("write-back", alive), ("blind p>=0.1", alive & (p >= 0.1))):
            w = place(spans, keep, bpt, 1e9)[0]
            if not w:
                print(f"{lab:14s} {sname:12s} no SSD writes")
                continue
            life = np.array([ti - tw for tw, ti, b, k in w])
            b = np.array([x[2] for x in w], float)
            dur = max(x[1] for x in w) - min(x[0] for x in w)
            rate = b.sum() / max(1.0, dur)
            q = np.quantile(life, [0.5, 0.9, 0.99])
            die = [(b[life <= t]).sum() / b.sum() for t in (60, 300, 1800)]
            host = b.sum() / 1e9
            n = len(w)
            s60 = media(w, np.ones(n, bool), 16e9, np.full(n, 60.0))
            slate = media(w, np.ones(n, bool), 16e9, np.full(n, np.inf))
            lifes = (DRIVE_GB * TLC_PE / (host * RUNS_PER_DAY * 365), lifeyr(s60[1] / 1e9, s60[0] / 1e9, 30000),
                     lifeyr(slate[1] / 1e9, slate[0] / 1e9, 30000), lifeyr(slate[1] / 1e9, slate[0] / 1e9, 10000))
            print(f"{lab:14s} {sname:12s} {host:7.1f} {rate / 1e6:5.0f} {q[0]:6.0f}/{q[1]:5.0f}/{q[2]:6.0f} "
                  f"{rate * q[1] / 1e9:9.1f}/{rate * q[2] / 1e9:6.1f} {die[0]:7.0%} {die[1]:6.0%} {die[2]:6.0%} | "
                  f"{lifes[0]:5.1f} / {lifes[1]:5.1f} / {lifes[2]:5.1f}, {lifes[3]:5.1f}")
            # per-problem totals for bootstrap
            per = defaultdict(lambda: [0.0, 0.0])
            for (tw, ti, bb, k), lf in zip(w, life):
                pr = spans[k]["problem"]
                per[pr][0] += bb
                per[pr][1] += bb if lf <= 1800 else 0.0
            res[sname] = {"host_GB": host, "rate_MBps": rate / 1e6, "life_q": q.tolist(), "die_frac": die,
                          "slc_need_GB": [rate * q[1] / 1e9, rate * q[2] / 1e9], "life_yr": lifes, "per": dict(per)}
        if len(res) == 2:
            wb, bl = res["write-back"]["per"], res["blind p>=0.1"]["per"]
            probs = sorted(set(wb) | set(bl))
            A = np.array([wb.get(x, [0, 0])[0] for x in probs]); B = np.array([bl.get(x, [0, 0])[0] for x in probs])
            D = np.array([bl.get(x, [0, 0])[1] for x in probs])
            red, dfr = [], []
            for _ in range(2000):
                i = rng.integers(0, len(probs), len(probs))
                red.append(1 - B[i].sum() / max(1.0, A[i].sum()))
                dfr.append(D[i].sum() / max(1.0, B[i].sum()))
            ci_red = np.quantile(red, [0.025, 0.975]); ci_d = np.quantile(dfr, [0.025, 0.975])
            print(f"   {lab}: blind admission cuts host writes {1 - B.sum() / A.sum():.0%} "
                  f"[95% CI {ci_red[0]:.0%}-{ci_red[1]:.0%}]; of what it writes, {D.sum() / B.sum():.0%} dies within 30 min "
                  f"[{ci_d[0]:.0%}-{ci_d[1]:.0%}]  ({len(probs)} problems)")
            res["ci"] = {"write_cut": [float(1 - B.sum() / A.sum()), *map(float, ci_red)],
                         "die_30min": [float(D.sum() / B.sum()), *map(float, ci_d)]}
        for v in res.values():
            if isinstance(v, dict):
                v.pop("per", None)
        out[lab] = res
    (E6 / "final_checks.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {E6 / 'final_checks.json'}  (16 GB dynamic SLC cache; pSLC endurance 30k / 10k ASSUMED; WAF 1)")


if __name__ == "__main__":
    main()
