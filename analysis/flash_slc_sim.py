"""NAND-mode placement of branch KV: does short-lived KV die in a pseudo-SLC (pSLC) region before it would be folded
into TLC, and can lifetime hints steer it there? Trace replay + a two-region media model (NOT a real drive).

Write streams: pipeline.place (1 GB FIFO memory buffer) for write-back (alive) and blind admission (p >= 0.1); each
SSD write has a write time and an invalidation time (read back when it returns, or TRIM when its subtree dies).
Media (4 TB drive, ASSUMED parameters, sensitivity shown):
  pSLC region of S GB SLC capacity carved from TLC cells at 3:1 (S in 4/16/64 GB); TLC keeps 4000 - 3S GB.
  P/E: TLC 1,500 (endurance workbook); pSLC 30,000 (assumed) and 10,000 (sensitivity).
Placement:
  TLC only        every write programs TLC
  SLC cache       every write goes to pSLC; when pSLC live data exceeds S, the oldest live data is folded (copied)
                  into TLC (what client SSD firmware does under pressure); data invalidated before folding never
                  touches TLC
  hinted          predicted remaining life <= tau -> pSLC (folded as above if it outlives the cache), else TLC
                  directly; tau = S / average write rate of the stream (expected pSLC dwell time)
  hinted-oracle   the same with the TRUE remaining life
Lifetime predictor: quantile GBDT (median) on agnostic features, trained on the OTHER model's write-back stream.
Drive life = min(TLC life, pSLC life), at 1,000 problems/day (40 problems per run), write amplification 1 per region.
Usage (from analysis/): ~/pkvenv/bin/python flash_slc_sim.py
"""
import heapq
import json
import math
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from flash_ftl_sim import RUNS, prepare, write_feats
from flash_pipeline import place
from admission_buffer_sim import E6

TLC_PE, DRIVE_GB, RUNS_PER_DAY = 1500, 4000.0, 1000 / 40
SLC_PE = {"pSLC 30k": 30000, "pSLC 10k": 10000}
TESTS = {"L3B MCTS": ["Llama-8B MCTS", "Llama-8B BFS"], "Llama-8B MCTS": ["L3B MCTS", "L3B BFS"]}


def media(writes, to_slc, S_bytes, fold_after=None):
    """writes [(t_w, t_inv, bytes, idx)], to_slc[w] bool; fold_after[w] = seconds after which the firmware folds that
    SLC data into TLC even without pressure (idle folding; inf = only under pressure). Returns (SLC, TLC) bytes."""
    ev = sorted([(tw, 1, w) for w, (tw, ti, b, k) in enumerate(writes)] +
                [(ti, 0, w) for w, (tw, ti, b, k) in enumerate(writes)] +
                ([(tw + fold_after[w], 2, w) for w, (tw, ti, b, k) in enumerate(writes)
                  if to_slc[w] and fold_after is not None and math.isfinite(fold_after[w]) and tw + fold_after[w] < ti]
                 if fold_after is not None else []))
    in_slc, fifo, live, slc_w, tlc_w = {}, [], 0.0, 0.0, 0.0
    for t, kind, w in ev:
        b = writes[w][2]
        if kind == 2:                                               # idle fold of data still in SLC
            if in_slc.pop(w, None):
                live -= b; tlc_w += b
            continue
        if kind == 1:
            if to_slc[w]:
                slc_w += b; in_slc[w] = True; heapq.heappush(fifo, (t, w)); live += b
                while live > S_bytes and fifo:
                    _, v = heapq.heappop(fifo)
                    if in_slc.pop(v, None):
                        live -= writes[v][2]; tlc_w += writes[v][2]           # folded into TLC
            else:
                tlc_w += b
        else:
            if in_slc.pop(w, None):
                live -= b
    return slc_w, tlc_w


def life(slc_gb, tlc_gb, S, slc_pe):
    tlc_life = (DRIVE_GB - 3 * S) * TLC_PE / (tlc_gb * RUNS_PER_DAY * 365) if tlc_gb > 0 else float("inf")
    slc_life = S * slc_pe / (slc_gb * RUNS_PER_DAY * 365) if slc_gb > 0 else float("inf")
    return min(tlc_life, slc_life), tlc_life, slc_life


def main():
    m_l3b, m_new = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    blind_for = {"L3B MCTS": m_new, "L3B BFS": m_new, "Llama-8B MCTS": m_l3b, "Llama-8B BFS": m_l3b}
    data = {lab: prepare(lab, blind_for[lab]) for lab in RUNS}
    out = []
    for test, train_labs in TESTS.items():
        spans, F, p, bpt = data[test]
        Xs, ys = [], []
        for l in train_labs:
            sp, Fl, pl, bl = data[l]
            al = np.array([s["t_evict"] < s["t_dead"] for s in sp])
            w, _, _ = place(sp, al, bl, 1e9)
            X_, y_ = write_feats(w, sp, Fl, pl)
            Xs.append(X_); ys.append(y_)
        q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=200, random_state=0).fit(
            np.vstack(Xs), np.concatenate(ys))
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        streams = {"write-back (alive)": place(spans, alive, bpt, 1e9)[0],
                   "blind admission p>=0.1": place(spans, alive & (p >= 0.1), bpt, 1e9)[0]}
        print(f"\n== {test} (bytes/token {bpt}) | 40 problems per run, {RUNS_PER_DAY:.0f} runs/day")
        for sname, writes in streams.items():
            X, y = write_feats(writes, spans, F, p)
            pred = np.expm1(q50.predict(X))                         # predicted remaining life, s
            true = np.expm1(y)
            dur = max(w[1] for w in writes) - min(w[0] for w in writes)
            rate = sum(w[2] for w in writes) / max(1.0, dur)       # bytes/s
            host = sum(w[2] for w in writes) / 1e9
            med = float(np.median(true))
            print(f"   [{sname}] host {host:.1f} GB/run, write rate {rate / 1e6:.0f} MB/s, median SSD lifetime "
                  f"{med:.0f} s; predicted-vs-true lifetime rank corr "
                  f"{np.corrcoef(np.argsort(np.argsort(pred)), np.argsort(np.argsort(true)))[0, 1]:.2f}")
            n = len(writes)
            inf = np.full(n, np.inf)
            # DYNAMIC (wear-levelled) SLC cache: free blocks anywhere are programmed in SLC mode, so SLC wear is spread
            # over the whole drive. Wear in TLC-cycle equivalents: TLC bytes + SLC bytes x 3 x (TLC_PE / SLC_PE).
            print(f"      {'SLC cache':>9s} {'firmware folding':34s} {'SLC GB':>7s} {'TLC GB':>7s} {'TLC % host':>10s} "
                  f"{'life yr (30k / 10k)':>20s}")
            base = DRIVE_GB * TLC_PE / (host * RUNS_PER_DAY * 365)
            print(f"      {'none':>9s} {'TLC only':34s} {0:7.1f} {host:7.1f} {1:10.0%} {base:9.1f} / {base:5.1f}")
            out.append({"test": test, "stream": sname, "S_GB": 0, "folding": "TLC only", "host_GB": host, "slc_GB": 0,
                        "tlc_GB": host, "life_30k": base, "life_10k": base})
            for S in (16, 64):
                Sb = S * 1e9
                cases = {"fold only when full": inf, "idle fold after 300 s": np.full(n, 300.0),
                         "idle fold after 60 s": np.full(n, 60.0),
                         "idle 60 s + 'fold late' hint (pred)": np.where(pred <= 1800, np.inf, 60.0),
                         "idle 60 s + 'fold late' hint (oracle)": np.where(true <= 1800, np.inf, 60.0)}
                for cname, fa in cases.items():
                    slc_b, tlc_b = media(writes, np.ones(n, bool), Sb, fa)
                    sg, tg = slc_b / 1e9, tlc_b / 1e9
                    lifes = {}
                    for lab_pe, pe in (("30k", 30000), ("10k", 10000)):
                        eq = tg + sg * 3 * TLC_PE / pe
                        lifes[lab_pe] = DRIVE_GB * TLC_PE / (eq * RUNS_PER_DAY * 365) if eq > 0 else float("inf")
                    out.append({"test": test, "stream": sname, "S_GB": S, "folding": cname, "host_GB": host,
                                "slc_GB": sg, "tlc_GB": tg, "life_30k": lifes["30k"], "life_10k": lifes["10k"]})
                    print(f"      {S:>6d} GB {cname:34s} {sg:7.1f} {tg:7.1f} {tg / host:10.0%} "
                          f"{lifes['30k']:9.1f} / {lifes['10k']:5.1f}")
    (E6 / "slc_sim.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {E6 / 'slc_sim.json'}")


if __name__ == "__main__":
    main()
