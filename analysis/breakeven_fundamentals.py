"""First-principles attack on SSD writes of branch KV (trace replay, laptop). Four parts:

A  ECONOMICS: when is writing a byte of KV worth it at all?  A span that comes back with probability p saves
   p * (recompute - reload) and costs one flash write.  Admit iff p >= p* = c_wear / (c_recompute - c_reload).
   The governing quantity is the model's KV compute density  rho = recompute seconds per GB of KV.
   Inputs: recompute 18.2 us/token MEASURED (Llama-3.2-3B, Spark); other models scaled by active parameters
   (ESTIMATE); reload 1.54 GB/s MEASURED (Spark paged), 25 GB/s ASSUMED (regime B); drive 4 TB TLC, 2,400 TBW
   (endurance workbook), $300 (ASSUMED); GPU $2/h (ASSUMED, cloud-class).
B  LITTLE'S LAW: with a FIFO DRAM buffer of B bytes fed at rate lambda, data stays ~tau = B / lambda; only KV whose
   remaining lifetime T exceeds tau reaches flash.  Predicted SSD bytes = sum(bytes with T > tau) vs simulated
   (pipeline.place), for B = 0.25 .. 16 GB, write-back stream.
C  SCHEDULING (best-of-N, exact: chains are independent so any order gives the same answers): GPU KV live set
   under round-robin (what ran) vs gangs of g chains run to completion, per problem, from nodes.jsonl.
D  ONLINE TABLE PREDICTOR (Hawkeye-style, cold start, no prior model): per signature (depth, children, children
   reused, hits, siblings, sibling reused, idle) count how often evicted live KV came back, updated only when a
   span's fate is known; Bayesian back-off to a coarse signature and a global rate.  Compared with write-back,
   the frozen GBDT (never saw this model), and the oracle on all runs; cost = flash wear + recompute (part A prices).
Usage (from analysis/): ~/pkvenv/bin/python breakeven_fundamentals.py [--parts ABCD]
"""
import argparse
import json
import pickle
import sys
from collections import defaultdict

import numpy as np

import flash_ftl_sim as ftl_sim
from flash_ftl_sim import prepare
from flash_pipeline import place
from admission_buffer_sim import E6
from flash_search_shapes import RUNS as G_RUNS

RC_L3B_US, L3B_PARAMS = 18.2, 3.2
MODELS = {  # name: (KV bytes/token, provenance, active params B (est), recompute provenance)
    "Llama-3.2-3B": (114695, "measured", 3.2, "measured"),
    "Llama-3.1-8B": (131072, "config", 8.0, "estimate"),
    "gemma-4-E4B": (22184, "measured", 4.0, "estimate"),
    "gemma-4-12B": (335872, "config", 12.0, "estimate"),
}
DRIVE_USD, DRIVE_TBW, GPU_USD_H = 300.0, 2400.0, 2.0
C_WEAR_PER_GB = DRIVE_USD / (DRIVE_TBW * 1000)          # $ per GB written (WAF 1, as simulated for these streams)
LOAD_GBPS = {"A (1.54 GB/s, Spark measured)": 1.54, "B (25 GB/s, assumed)": 25.0}


def rc_us(model):
    return RC_L3B_US * MODELS[model][2] / L3B_PARAMS


def part_a():
    print("\n#### A. Economics: which models' KV is worth a flash write? ####")
    print(f"   prices: wear ${C_WEAR_PER_GB * 1e3:.3f} per GB written (= ${DRIVE_USD:.0f} / {DRIVE_TBW:.0f} TBW, ASSUMED price); "
          f"GPU ${GPU_USD_H}/h (ASSUMED)")
    print(f"   {'model':14s} {'KV B/tok':>9s} {'rc us/tok':>9s} {'rho s/GB':>8s} {'rc $/GB':>9s} | "
          f"{'reload s/GB A/B':>15s} | {'p* A':>6s} {'p* B':>6s} {'p* free I/O':>11s}")
    out = {}
    for m, (bpt, bprov, _, rprov) in MODELS.items():
        rho = (1e9 / bpt) * rc_us(m) * 1e-6                 # recompute seconds per GB of KV
        c_rc = rho * GPU_USD_H / 3600
        row = {"bpt": bpt, "bpt_prov": bprov, "rc_us": rc_us(m), "rc_prov": rprov, "rho_s_per_GB": rho, "c_rc_per_GB": c_rc}
        ps = []
        for lab, g in LOAD_GBPS.items():
            ld = 1.0 / g                                     # reload seconds per GB (GPU waits: worst case)
            save = (rho - ld) * GPU_USD_H / 3600
            ps.append(C_WEAR_PER_GB / save if save > 0 else float("inf"))
        p_free = C_WEAR_PER_GB / c_rc                        # reload fully overlapped with compute
        row.update({"p_star_A": ps[0], "p_star_B": ps[1], "p_star_overlap": p_free})
        out[m] = row
        f = lambda x: "never" if x > 1 else f"{x:.2f}"
        print(f"   {m:14s} {bpt:9d} {rc_us(m):9.1f} {rho:8.2f} {c_rc * 1e3:8.3f}m | {1 / 1.54:6.2f} / {1 / 25:5.2f} | "
              f"{f(ps[0]):>6s} {f(ps[1]):>6s} {f(p_free):>11s}")
    print("   (p* > 1 = 'never': even KV that surely comes back costs more in flash wear than recomputing it)")
    return out


def case_list():
    m_l3b, m_new = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    cases = []
    for lab, (run, csvf, pool) in G_RUNS.items():
        ftl_sim.RUNS["gemma " + lab] = (run, csvf, pool, 22184)
        cases.append(("gemma " + lab, "gemma-4-E4B", m_l3b))
    for lab, model, mdl in (("L3B MCTS", "Llama-3.2-3B", m_new), ("L3B BFS", "Llama-3.2-3B", m_new),
                            ("Llama-8B MCTS", "Llama-3.1-8B", m_l3b), ("Llama-8B BFS", "Llama-3.1-8B", m_l3b)):
        cases.append((lab, model, mdl))
    return cases


def resolved(s):
    return s["t_evict"] + s["pause_s"] if s["came_back"] else s["t_dead"]


def part_b(cases, data):
    print("\n#### B. Little's law: flash sees only KV that outlives the DRAM buffer (write-back stream) ####")
    out = []
    for lab, model, _ in cases:
        spans, F, p, bpt = data[lab]
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        if alive.sum() == 0:
            continue
        idx = np.where(alive)[0]
        b = np.array([spans[k]["tokens"] * bpt for k in idx], float)
        T = np.array([max(0.0, resolved(spans[k]) - spans[k]["t_evict"]) for k in idx])
        te = np.array([spans[k]["t_evict"] for k in idx])
        lam = b.sum() / max(1.0, te.max() - te.min())
        line = f"   {lab:26s} lambda {lam / 1e6:6.1f} MB/s, life p50/p90/p99 {np.quantile(T, .5):5.0f}/{np.quantile(T, .9):5.0f}/{np.quantile(T, .99):5.0f} s |"
        for B in (0.25, 1, 4, 16):
            sim = sum(w[2] for w in place(spans, alive, bpt, B * 1e9)[0]) / 1e9
            tau = B * 1e9 / lam
            pred = b[T > tau].sum() / 1e9
            line += f" {B:g}GB sim {sim:6.1f} pred {pred:6.1f} |"
            out.append({"case": lab, "B_GB": B, "sim_GB": sim, "pred_GB": pred, "lambda_MBps": lam / 1e6, "tau_s": tau})
        print(line)
    return out


def part_c():
    print("\n#### C. Scheduling best-of-N: GPU KV live set, round-robin (as run) vs gangs of g chains (exact reorder) ####")
    run = G_RUNS["best-of-N (2 GiB)"][0]
    nodes = defaultdict(dict)
    for line in open(E6 / run / "nodes.jsonl"):
        n = json.loads(line)
        nodes[n["problem"]][n["node"]] = (n["parent"], len(n["new_ids"]))
    res = defaultdict(list)
    for prob, nd in nodes.items():
        kids = defaultdict(list)
        for n, (par, _) in nd.items():
            if par is not None:
                kids[par].append(n)
        head = nd["n0"][1]
        chains = []
        for c in kids["n0"]:
            toks, cur = [], c
            while True:
                toks.append(nd[cur][1])
                if not kids.get(cur):
                    break
                cur = kids[cur][0]
            chains.append(np.cumsum(toks))
        R = max(len(c) for c in chains)

        def peak(group):
            return head + max(sum(c[min(r, len(c) - 1)] for c in group if len(c) > r) for r in range(max(len(c) for c in group)))

        rounds_rr = R
        for g in (16, 8, 4, 2, 1):
            groups = [chains[i:i + g] for i in range(0, len(chains), g)]
            pk = max(peak(gr) for gr in groups)
            rounds = sum(max(len(c) for c in gr) for gr in groups)
            res[g].append((pk, rounds / rounds_rr))
    bpt = 22184
    out = {}
    print(f"   {len(nodes)} problems, 16 chains each, head + chains; 8 problems run concurrently (as in the run)")
    print(f"   {'schedule':16s} {'peak live/problem tok p50/max':>30s} {'x8 problems GB':>15s} {'batch reqs':>10s} {'rounds x RR':>11s}")
    for g, v in res.items():
        pk = np.array([x[0] for x in v]); sl = np.array([x[1] for x in v])
        name = "round-robin (16)" if g == 16 else f"gangs of {g}"
        print(f"   {name:16s} {np.median(pk):14.0f} / {pk.max():7.0f} {8 * np.median(pk) * bpt / 1e9:15.2f} {8 * g:10d} {np.median(sl):11.2f}")
        out[g] = {"peak_tok_p50": float(np.median(pk)), "peak_tok_max": float(pk.max()),
                  "x8_GB": float(8 * np.median(pk) * bpt / 1e9), "batch": 8 * g, "rounds_x": float(np.median(sl))}
    print(f"   GPU pools in the replay: 2 GiB = 96,768 tok = {96768 * bpt / 1e9:.2f} GB; 0.4 GiB = 18,720 tok = {18720 * bpt / 1e9:.2f} GB")
    return out


def sig_fine(f):
    idle = int(f[4]); ib = 0 if idle <= 0 else 1 if idle == 1 else 2 if idle <= 3 else 3 if idle <= 7 else 4
    return (min(int(f[0]), 8), min(int(f[6]), 3), min(int(f[7]), 2), min(int(f[3]), 3), min(int(f[8]), 4), int(f[9] > 0), ib)


def sig_coarse(f):
    return (min(int(f[0]), 8), min(int(f[6]), 3))


def online_table(spans, F):
    """Cold-start online estimate of P(comes back) per span, using only fates known before its eviction."""
    ev = sorted([(s["t_evict"], 1, k) for k, s in enumerate(spans)] + [(resolved(s), 0, k) for k, s in enumerate(spans)])
    fine, coarse, glob = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), [0, 0]
    p = np.zeros(len(spans))
    for t, kind, k in ev:
        sf, sc = sig_fine(F[k]), sig_coarse(F[k])
        if kind == 1:
            pg = (glob[1] + 1) / (glob[0] + 2)
            pc = (coarse[sc][1] + 2 * pg) / (coarse[sc][0] + 2)
            p[k] = (fine[sf][1] + 2 * pc) / (fine[sf][0] + 2)
        else:
            y = spans[k]["came_back"]
            for c in (fine[sf], coarse[sc], glob):
                c[0] += 1; c[1] += y
    return p


def online_calibrated(spans, F, prior, k=4.0):
    """Online recalibration of a frozen model: per (prior-score bin, depth, children) count returns, with the prior's
    own score as k pseudo-observations; only fates known before eviction are used."""
    ev = sorted([(s["t_evict"], 1, i) for i, s in enumerate(spans)] + [(resolved(s), 0, i) for i, s in enumerate(spans)])
    tab = defaultdict(lambda: [0, 0])
    p = np.zeros(len(spans))
    for t, kind, i in ev:
        sg = (min(int(prior[i] * 10), 9),) + sig_coarse(F[i])
        if kind == 1:
            p[i] = (tab[sg][1] + k * prior[i]) / (tab[sg][0] + k)
        else:
            tab[sg][0] += 1; tab[sg][1] += spans[i]["came_back"]
    return p


def part_d(cases, data, econ):
    print("\n#### D. Online table predictor (cold start) vs frozen GBDT vs oracle; cost = wear + recompute (part A prices) ####")
    print(f"   {'case':26s} {'policy':24s} {'host GB':>8s} {'recomp':>7s} {'cost m$':>8s} {'x oracle':>8s}")
    out = []
    for lab, model, _ in cases:
        spans, F, p_frozen, bpt = data[lab]
        if not spans:
            continue
        back = np.array([s["back_tokens"] * s["came_back"] for s in spans], float)
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        p_on = online_table(spans, F)
        p_cal = online_calibrated(spans, F, p_frozen)
        e = econ[model]
        rc_per_tok = e["rc_us"] * 1e-6 * GPU_USD_H / 3600
        pst = min(1.0, e["p_star_overlap"])
        pols = {"no SSD (DRAM + drop)": None, "write-back (alive)": alive, "frozen GBDT p>=0.1": alive & (p_frozen >= 0.1),
                "online table p>=0.1": alive & (p_on >= 0.1), "online table p>=p*": alive & (p_on >= pst),
                "GBDT+online calib p>=0.1": alive & (p_cal >= 0.1), "GBDT+online calib p>=p*": alive & (p_cal >= pst),
                "oracle": back > 0}
        rows = []
        for name, keep in pols.items():
            if keep is None:
                w, fate, _ = place(spans, alive, bpt, 1e9)
                fate = ["drop" if f == "ssd" else f for f in fate]; w = []
            else:
                w, fate, _ = place(spans, keep, bpt, 1e9)
            host = sum(x[2] for x in w) / 1e9
            rec_tok = sum(back[k] for k in range(len(spans)) if back[k] > 0 and fate[k] == "drop")
            cost = host * C_WEAR_PER_GB + rec_tok * rc_per_tok
            rows.append([name, host, rec_tok / max(1.0, back.sum()), cost])
        orc = rows[-1][3]
        best = min(r[3] for r in rows)
        for name, host, rec, cost in rows:
            print(f"   {lab:26s} {name:24s} {host:8.1f} {rec:7.1%} {cost * 1e3:8.2f} {cost / orc if orc > 0 else float('nan'):8.2f}"
                  f"{'  <- cheapest' if cost == best else ''}")
            out.append({"case": lab, "policy": name, "host_GB": host, "recomputed": rec, "cost_usd": cost,
                        "x_oracle": cost / orc if orc > 0 else None})
        print()
    print("   ROBUSTNESS: cost / oracle over the cases where the oracle has a non-zero cost (worst / geometric mean)")
    for name in dict.fromkeys(r["policy"] for r in out):
        xs = [r["x_oracle"] for r in out if r["policy"] == name and r["x_oracle"] is not None]
        if xs:
            print(f"   {name:28s} worst {max(xs):6.2f}x   geo-mean {np.exp(np.mean(np.log(xs))):5.2f}x   ({len(xs)} cases)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="ABCD")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    res = {}
    econ = part_a()
    res["A"] = econ
    if "B" in a.parts or "D" in a.parts:
        cases = case_list()
        data = {lab: prepare(lab, mdl) for lab, _, mdl in cases}
    if "B" in a.parts:
        res["B"] = part_b(cases, data)
    if "C" in a.parts:
        res["C"] = part_c()
    if "D" in a.parts:
        res["D"] = part_d(cases, data, econ)
    (E6 / "fundamentals.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"-> {E6 / 'fundamentals.json'}")


if __name__ == "__main__":
    main()
