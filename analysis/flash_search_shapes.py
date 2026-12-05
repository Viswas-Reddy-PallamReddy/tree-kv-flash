"""Does the SSD-endurance recipe hold for the other two branching shapes (beam search, best-of-N)? gemma-4-E4B runs,
predictor trained ONLY on Llama-3.2-3B (never saw gemma, beam or best-of-N).

For each run (exact-prefix census spans, rq1_gemma_shapes_spans.csv / rq1_gemma_e4b_spans.csv) and GPU pool:
  share of evicted KV that ever comes back; policies as in flash_pipeline.py on one fixed SSD region (write-through peak live
  / 0.8): no SSD | write-through | write-back (alive) | reuse-count filter | blind admission p>=0.1 | oracle
  -> host GB, NAND GB (FTL, 1 MiB chunks, greedy GC, TRIM at death), WAF, drive life (4 TB, 1,500 P/E, 1,000
  problems/day, per-problem normalised), share of returning tokens recomputed, restore time % of wall (regime A
  1.54 GB/s measured, regime B 25 GB/s assumed; recompute 18.2 us/token measured on Llama-3B, NOT gemma)
  lifetime of the KV each policy writes (p50 / p99) and the share dying within 30 min; 95% bootstrap CI over problems
  for the blind-vs-write-back write cut.
KV bytes/token 22,184 (measured, gemma-4-E4B).
Usage (from analysis/): ~/pkvenv/bin/python flash_search_shapes.py
"""
import json
import math
import pickle
import sys
from collections import defaultdict

import numpy as np

import flash_ftl_sim as ftl_sim
from flash_ftl_sim import CHUNK, peak_live, prepare
from admission_no_recompute import wall_of
from flash_pipeline import REGIMES, RC_S, ftl_run, place
from admission_buffer_sim import E6
from flash_slc_sim import media

BPT = 22184
RUNS = {  # label: (run, spans csv, pool tokens)
    "MCTS (2 GiB pool)": ("gemma_4_e4b_it_math500_l5_mcts_k8_hard", "rq1_gemma_e4b_spans.csv", 96768),
    "best-first (2 GiB)": ("gemma_4_e4b_it_math500_l5_bfs_k8_hard", "rq1_gemma_e4b_spans.csv", 96768),
    "beam (2 GiB pool)": ("gemma_4_e4b_it_math500_l5_beam_k8_hard", "rq1_gemma_shapes_spans.csv", 96768),
    "beam (0.4 GiB pool)": ("gemma_4_e4b_it_math500_l5_beam_k8_hard", "rq1_gemma_shapes_spans.csv", 18720),
    "best-of-N (2 GiB)": ("gemma_4_e4b_it_math500_l5_bon_k8_hard", "rq1_gemma_shapes_spans.csv", 96768),
    "best-of-N (0.4 GiB)": ("gemma_4_e4b_it_math500_l5_bon_k8_hard", "rq1_gemma_shapes_spans.csv", 18720),
}
BUF, UTIL = 1e9, 0.8
rng = np.random.default_rng(0)


def life_yr(nand_gb, nprob):
    return 4000 * 1500 / (nand_gb / nprob * 1000 * 365) if nand_gb > 0 else float("inf")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    m_l3b, _ = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    out = []
    for lab, (run, csvf, pool) in RUNS.items():
        ftl_sim.RUNS[lab] = (run, csvf, pool, BPT)
        spans, F, p, bpt = prepare(lab, m_l3b)
        nprob = sum(1 for l in open(E6 / run / "events.jsonl") if '"problem_end"' in l)
        wall = wall_of(run)
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        hits = np.array([s["hits"] for s in spans])
        back = np.array([s["back_tokens"] * s["came_back"] for s in spans], float)
        tok = np.array([s["tokens"] for s in spans], float)
        ev_gb = tok.sum() * bpt / 1e9
        print(f"\n== gemma-4-E4B {lab} | {len(spans)} evicted spans, {ev_gb:.1f} GB evicted, "
              f"{(tok * (back > 0)).sum() / max(1, tok.sum()):.0%} of evicted bytes come back, "
              f"{alive.mean():.0%} of spans still alive at eviction | {nprob} problems, wall {wall / 60:.0f} min")
        if not len(spans):
            continue
        P = {}
        nw, nf, npk = place(spans, alive, bpt, BUF)
        P["no SSD (1 GB memory + drop)"] = ([], ["drop" if f == "ssd" else f for f in nf], npk)
        P["write-through"] = place(spans, None, bpt, BUF, through=True)
        P["write-back (alive)"] = (nw, nf, npk)
        P["reuse-count filter"] = place(spans, alive & (hits >= 1), bpt, BUF)
        P["blind admission p>=0.1"] = place(spans, alive & (p >= 0.1), bpt, BUF)
        P["oracle"] = place(spans, back > 0, bpt, BUF)
        tw_ = P["write-through"][0]
        cap = peak_live([(a, b, math.ceil(c / CHUNK) * CHUNK, d) for a, b, c, d in tw_]) / UTIL
        print(f"   {'policy':28s} {'host GB':>8s} {'WAF':>5s} {'NAND GB':>8s} {'life yr':>7s} {'recomp':>6s} "
              f"{'restore A':>9s} {'restore B':>9s} {'life p50/p99 s':>15s} {'die<30min':>9s}")
        for name, (writes, fate, pk) in P.items():
            if writes:
                ftl = ftl_run(writes, [0] * len(writes), cap, 1)
                host, gc = ftl.host * CHUNK / 1e9, ftl.copied * CHUNK / 1e9
                full = ftl.full
            else:
                host = gc = 0.0; full = False
            nand = host + gc
            rec = float(sum(back[k] for k in range(len(spans)) if back[k] > 0 and fate[k] == "drop"))
            rl = float(sum(back[k] * bpt for k in range(len(spans)) if back[k] > 0 and fate[k] == "ssd"))
            r = {"run": lab, "policy": name, "host_GB": host, "NAND_GB": nand, "WAF": nand / host if host else 1.0,
                 "life_yr": life_yr(nand, nprob), "recomputed": rec / max(1.0, back.sum()), "full": full,
                 "evicted_GB": ev_gb, "comes_back": float((tok * (back > 0)).sum() / max(1, tok.sum()))}
            for reg, gbps in REGIMES.items():
                r[f"restore_pct_{reg}"] = 100 * (rec * RC_S + rl / (gbps * 1e9)) / wall
            if writes:
                lf = np.array([ti - tw for tw, ti, b, k in writes]); bb = np.array([w[2] for w in writes], float)
                r["life_q"] = np.quantile(lf, [0.5, 0.99]).tolist()
                r["die_30min"] = float(bb[lf <= 1800].sum() / bb.sum())
                n = len(writes)
                slc, tlc = media(writes, np.ones(n, bool), 16e9, np.full(n, np.inf))   # 16 GB SLC cache, fold late
                eq = tlc / 1e9 + slc / 1e9 * 3 * 1500 / 30000
                r["life_slc_foldlate_30k"] = life_yr(eq, nprob)
            out.append(r)
            lq = f"{r['life_q'][0]:6.0f}/{r['life_q'][1]:6.0f}" if writes else f"{'-':>15s}"
            dz = f"{r['die_30min']:9.0%}" if writes else f"{'-':>9s}"
            print(f"   {name:28s} {host:8.1f} {r['WAF']:5.2f} {nand:8.1f} {r['life_yr']:7.1f} {r['recomputed']:6.1%} "
                  f"{r['restore_pct_A']:8.2f}% {r['restore_pct_B']:8.2f}% {lq:>15s} {dz}{'  REGION FULL' if full else ''}")
        # bootstrap over problems: blind vs write-back host writes
        per = defaultdict(lambda: [0.0, 0.0])
        for i, key in ((0, "write-back (alive)"), (1, "blind admission p>=0.1")):
            for tw, ti, b, k in P[key][0]:
                per[spans[k]["problem"]][i] += b
        if per:
            A = np.array([v[0] for v in per.values()]); B = np.array([v[1] for v in per.values()])
            cuts = [1 - B[i].sum() / max(1.0, A[i].sum()) for i in (rng.integers(0, len(A), len(A)) for _ in range(2000))]
            ci = np.quantile(cuts, [0.025, 0.975])
            print(f"   blind admission cuts host writes vs write-back by {1 - B.sum() / max(1.0, A.sum()):.0%} "
                  f"[95% CI {ci[0]:.0%}-{ci[1]:.0%}, {len(A)} problems]; "
                  f"slc+fold-late life: " + ", ".join(f"{r['policy'].split()[0]} {r.get('life_slc_foldlate_30k', float('inf')):.1f} yr"
                                                     for r in out if r["run"] == lab and r["policy"] in ("write-back (alive)", "blind admission p>=0.1")))
    (E6 / "shapes.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {E6 / 'shapes.json'}")


if __name__ == "__main__":
    main()
