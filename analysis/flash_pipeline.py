"""End-to-end SSD endurance of branch-KV placement policies on ONE fixed SSD region (trace replay + flash simulation).

For each run (exact-prefix census spans at a 2 GiB GPU pool) every policy decides, per evicted span: drop it, keep it
in a shared FIFO memory buffer (1 GB), and/or write it to the SSD; and which flash stream it goes to. The SSD region is
the same for all policies of a run: sized so write-through's peak live KV fills --util of it. The FTL (ftl_sim.FTL:
1 MiB chunks, 64 MiB erase blocks, greedy GC, TRIM at death) gives NAND writes = host writes + GC copies.

Policies (left to right adds one idea):
  write-through        every evicted span straight to SSD at eviction (LMCache-style offload; what Gandalf assumes)
  write-back (alive)   memory buffer first; spills of spans still alive go to SSD; TRIM at death
  reuse-count filter   write-back, but only spans reused >= 1 time (production frequency filter described in Gandalf)
  KVLearn-style        write-back, admit if P(ever reused) >= 0.1 from a GBDT on KVLearn's feature families
  blind admission      write-back, admit if P(ever reused) >= 0.1 from OUR agnostic GBDT (ours)
  + probation          ours, uncertain writes (wide predicted lifetime interval) wait 60 s in memory first
  + lifetime streams   ours + probation, writes grouped into 4 flash streams by predicted remaining lifetime (FULL)
  oracle               write only spans that come back, grouped by their true lifetime
  fairness control     write-back (alive) with the memory buffer enlarged by probation's peak extra memory
All predictors are trained only on the OTHER model's runs. Restore cost: dropped spans that return are recomputed
(18.2 us/token, measured Llama-3B), SSD-resident ones are reloaded (regime A 1.54 GB/s measured; regime B 25 GB/s
assumed), memory hits are free. Lifetime: endurance-workbook formula (4 TB, 1,500 P/E, 1,000 problems/day) with the
SIMULATED write amplification.
Usage (from analysis/): ~/pkvenv/bin/python flash_pipeline.py [--util 0.8,0.9] [--buffer-gb 1]
"""
import argparse
import heapq
import json
import math
import pickle
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from flash_ftl_sim import CHUNK, FTL, RUNS, peak_live, prepare, write_feats
from admission_no_recompute import wall_of
from admission_buffer_sim import E6
from admission_robustness import KVL, fit

RC_S = 18.2e-6
REGIMES = {"A": 1.54, "B": 25.0}
PROB_S = 60.0
TESTS = {"L3B MCTS": ["Llama-8B MCTS", "Llama-8B BFS"], "Llama-8B MCTS": ["L3B MCTS", "L3B BFS"],
         "L3B BFS": ["Llama-8B MCTS", "Llama-8B BFS"], "Llama-8B BFS": ["L3B MCTS", "L3B BFS"]}
LAB_RUNS = {lab: (lab, RUNS[lab][0]) for lab in RUNS}


def place(spans, keep, bpt, buf_bytes, through=False):
    """Returns (writes [(t_write, t_inv, bytes, idx)], fate per span: 'drop'|'mem'|'ssd'|None, peak memory bytes)."""
    fate = [None] * len(spans)
    rel_t = [s["t_evict"] + s["pause_s"] if s["came_back"] else s["t_dead"] for s in spans]
    if through:
        w = [(s["t_evict"], max(rel_t[k], s["t_evict"]), s["tokens"] * bpt, k) for k, s in enumerate(spans)]
        return w, ["ssd"] * len(spans), 0.0
    items = []
    for k, s in enumerate(spans):
        if not keep[k]:
            fate[k] = "drop"
            continue
        items.append((s["t_evict"], max(rel_t[k], s["t_evict"]), s["tokens"] * bpt, k))
        fate[k] = "mem"
    items.sort()
    rel, where, fifo, fpos, mem, out, pk = [], {}, [], 0, 0.0, [], 0.0
    for i, (te, tr, b, k) in enumerate(items):
        while rel and rel[0][0] <= te:
            _, j = heapq.heappop(rel)
            if where.pop(j, None) == "mem":
                mem -= items[j][2]
        heapq.heappush(rel, (tr, i)); where[i] = "mem"; mem += b; fifo.append(i)
        while mem > buf_bytes and fpos < len(fifo):
            j = fifo[fpos]; fpos += 1
            if where.get(j) != "mem":
                continue
            where[j] = "ssd"; mem -= items[j][2]
            if items[j][1] > te:
                out.append((te, items[j][1], items[j][2], items[j][3]))
                fate[items[j][3]] = "ssd"
        pk = max(pk, mem)
    return out, fate, pk


def probation(writes, unc, fate):
    """Uncertain writes wait PROB_S in memory; those invalidated meanwhile are never written. Returns new writes and
    the peak extra memory."""
    pw, extra = [], []
    fate = list(fate)
    for (tw, ti, b, k), u in zip(writes, unc):
        if u:
            if ti <= tw + PROB_S:
                extra.append((tw, ti, b)); fate[k] = "mem"; continue
            extra.append((tw, tw + PROB_S, b))
            pw.append((tw + PROB_S, ti, b, k))
        else:
            pw.append((tw, ti, b, k))
    ev = sorted([(a, b) for a, _, b in extra] + [(c, -b) for _, c, b in extra], key=lambda x: (x[0], x[1]))
    cur = pk = 0.0
    for _, d in ev:
        cur += d; pk = max(pk, cur)
    return pw, fate, pk


def ftl_run(writes, streams, cap, nstreams):
    ftl = FTL(cap, nstreams)
    ev = sorted([(tw, 1, w) for w, (tw, ti, b, k) in enumerate(writes)] +
                [(ti, 0, w) for w, (tw, ti, b, k) in enumerate(writes)])
    for t, kind, w in ev:
        if kind:
            ftl.write(w, writes[w][2], streams[w])
        else:
            ftl.invalidate(w)
    return ftl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default="0.8,0.9")
    ap.add_argument("--buffer-gb", type=float, default=1.0)
    ap.add_argument("--out", default=str(E6 / "pipeline.json"))
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    m_l3b, m_new = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    blind_for = {"L3B MCTS": m_new, "L3B BFS": m_new, "Llama-8B MCTS": m_l3b, "Llama-8B BFS": m_l3b}
    data = {lab: prepare(lab, blind_for[lab]) for lab in RUNS}
    print("training KVLearn-feature GBDTs (other model's runs) ...")
    from features_engine_only import RUNS as L3B_RUNS
    from admission_buffer_sim import NEW_RUNS
    kvl_from_l3b, kvl_from_new = fit(L3B_RUNS, KVL), fit(NEW_RUNS, KVL)
    buf = a.buffer_gb * 1e9
    out = []
    for test, train_labs in TESTS.items():
        spans, F, p, bpt = data[test]
        run = RUNS[test][0]
        wall = wall_of(run)
        kvl = (kvl_from_new if test.startswith("L3B") else kvl_from_l3b).predict_proba(F)[:, 1]
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        hits = np.array([s["hits"] for s in spans])
        back = np.array([s["back_tokens"] * s["came_back"] for s in spans], float)
        # lifetime quantile model, trained on the other model's write-back writes
        Xs, ys = [], []
        for l in train_labs:
            sp, Fl, pl_, bl = data[l]
            al = np.array([s["t_evict"] < s["t_dead"] for s in sp])
            w, _, _ = place(sp, al, bl, buf)
            X_, y_ = write_feats(w, sp, Fl, pl_)
            Xs.append(X_); ys.append(y_)
        Xtr, ytr = np.vstack(Xs), np.concatenate(ys)
        q = {z: HistGradientBoostingRegressor(loss="quantile", quantile=z, max_iter=200, random_state=0).fit(Xtr, ytr)
             for z in (0.1, 0.5, 0.9)}
        unc_cut = np.quantile(q[0.9].predict(Xtr) - q[0.1].predict(Xtr), 0.7)
        edges = np.quantile(ytr, [0.25, 0.5, 0.75])

        def lifetime(writes):
            if not writes:
                return np.zeros(0), np.zeros(0, bool)
            X, _ = write_feats(writes, spans, F, p)
            med = q[0.5].predict(X)
            return med, (q[0.9].predict(X) - q[0.1].predict(X)) > unc_cut

        def streams_of(writes):
            med, _ = lifetime(writes)
            return [int(np.searchsorted(edges, m)) for m in med]

        def lost_of(fate):
            return sum(back[k] for k in range(len(spans)) if back[k] > 0 and fate[k] == "drop") / max(1.0, back.sum())

        P = {}
        nw, nf, npk = place(spans, alive, bpt, buf)
        P["no SSD (memory + drop)"] = ([], ["drop" if f == "ssd" else f for f in nf], npk, None)
        P["write-through"] = place(spans, None, bpt, buf, through=True) + (None,)
        P["write-back (alive)"] = (nw, nf, npk, None)
        P["write-back + lifetime streams"] = (nw, nf, npk, streams_of(nw))
        P["reuse-count filter"] = place(spans, alive & (hits >= 1), bpt, buf) + (None,)
        ours_w, ours_f, ours_pk = place(spans, alive & (p >= 0.1), bpt, buf)
        # KVLearn-feature predictor at the SAME recomputed share as ours (threshold matched on this run)
        target = lost_of(ours_f)
        best = None
        for th in np.linspace(0.0, 0.9, 91):
            cand = place(spans, alive & (kvl >= th), bpt, buf)
            gap = abs(lost_of(cand[1]) - target)
            if best is None or gap < best[0]:
                best = (gap, th, cand)
        P["KVLearn-style (equal recompute)"] = best[2] + (None,)
        P["blind admission (ours)"] = (ours_w, ours_f, ours_pk, None)
        P["blind + lifetime streams"] = (ours_w, ours_f, ours_pk, streams_of(ours_w))
        _, unc = lifetime(ours_w)
        pw, pf, extra = probation(ours_w, unc, ours_f)
        P["+ probation 60 s"] = (pw, pf, ours_pk + extra, None)
        P["+ lifetime streams (full)"] = (pw, pf, ours_pk + extra, streams_of(pw))
        orc = back > 0
        ow, of, opk = place(spans, orc, bpt, buf)
        P["oracle"] = (ow, of, opk, [int(np.searchsorted(edges, math.log1p(ti - tw))) for tw, ti, b, k in ow])
        P["fairness: blind + same memory"] = place(spans, alive & (p >= 0.1), bpt, buf + extra) + (None,)
        print(f"   [{test}] KVLearn-feature threshold for equal recompute: {best[1]:.2f}")
        # region sized in whole chunks (spans are stored as 1 MiB chunks)
        tw_ = P["write-through"][0]
        cap_base = peak_live([(a_, b_, math.ceil(c_ / CHUNK) * CHUNK, d_) for a_, b_, c_, d_ in tw_])
        rows = []
        for u in [float(x) for x in a.util.split(",")]:
            cap = cap_base / u
            for name, (writes, fate, pkmem, streams) in P.items():
                st = streams if streams is not None else [0] * len(writes)
                ftl = ftl_run(writes, st, cap, 4 if streams is not None else 1)
                host, gc = ftl.host * CHUNK / 1e9, ftl.copied * CHUNK / 1e9
                waf = (ftl.host + ftl.copied) / max(1, ftl.host)
                nand = host + gc
                life = 6000 / ((nand / 40) * 365) if nand > 0 else float("inf")
                rec_tok = float(sum(back[k] for k in range(len(spans)) if back[k] > 0 and fate[k] == "drop"))
                rl_bytes = float(sum(back[k] * bpt for k in range(len(spans)) if back[k] > 0 and fate[k] == "ssd"))
                r = {"test": test, "util": u, "policy": name, "host_GB": host, "gc_GB": gc, "WAF": waf, "NAND_GB": nand,
                     "life_yr": life, "region_GB": cap / 1e9, "fill": peak_live([(a_, b_, math.ceil(c_ / CHUNK) * CHUNK, d_) for a_, b_, c_, d_ in writes]) / cap if writes else 0.0,
                     "peak_mem_GB": pkmem / 1e9, "lost_share": rec_tok / max(1.0, back.sum()), "full": ftl.full}
                for reg, gbps in REGIMES.items():
                    r[f"restore_pct_{reg}"] = 100 * (rec_tok * RC_S + rl_bytes / (gbps * 1e9)) / wall
                rows.append(r)
        print(f"\n== {test} | buffer {a.buffer_gb:g} GB | region = write-through peak live / util | wall {wall / 60:.0f} min")
        for u in [float(x) for x in a.util.split(",")]:
            print(f"   util {u:.0%}: {'policy':36s} {'host GB':>8s} {'WAF':>5s} {'NAND GB':>8s} {'life yr':>7s} {'fill':>5s} "
                  f"{'mem GB':>6s} {'lost':>5s} {'restore A':>9s} {'restore B':>9s}")
            for r in rows:
                if r["util"] != u:
                    continue
                print(f"   {'':10s}{r['policy']:36s} {r['host_GB']:8.1f} {r['WAF']:5.2f} {r['NAND_GB']:8.1f} {r['life_yr']:7.1f} "
                      f"{r['fill']:5.0%} {r['peak_mem_GB']:6.2f} {r['lost_share']:5.1%} {r['restore_pct_A']:8.2f}% "
                      f"{r['restore_pct_B']:8.2f}%{'  REGION FULL' if r['full'] else ''}")
        out += rows
    (E6 / "pipeline.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {E6 / 'pipeline.json'}")


if __name__ == "__main__":
    main()
