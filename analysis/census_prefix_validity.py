"""Prefix validity of offloaded branch KV. Engines (vLLM / LMCache) reuse KV only as a CONTIGUOUS prefix: when a
request needs evicted spans s1, s2, ..., sk (in prefix order) and s_j is not available (dropped), every span after
s_j is recomputed even if it was stored. Earlier simulations credited such stored spans as useful.

Input: census_prefix_replay_chains.py output: spans.csv (sid = row order per run/pool) + chains_<run>_<pool>.json (per request,
the sids of its returning spans in prefix order). For each policy (which evicted spans are kept, in memory or on SSD):
  usable       returning tokens served from a kept span with every earlier needed span also kept
  broken       returning tokens that were kept but could NOT be used (an earlier span in the chain was dropped)
  recomputed   returning tokens recomputed (dropped, or after a break)
  SSD GB       through a 1 GB FIFO memory buffer (reduce_sim.simulate), spans kept by the policy
Policies: write-back (alive) | blind admission (P(ever reused) >= th) | PREFIX-CLOSED blind admission (also drop a
span when any ancestor node already had a span dropped: decided at eviction time from the tree, no future knowledge)
| oracle (keep exactly the returning spans).
Usage (from analysis/): ~/pkvenv/bin/python census_prefix_validity.py
"""
import csv
import json
import pickle
from collections import defaultdict

import numpy as np

from admission_buffer_sim import E6, simulate
from rl_cost_regimes import span_feats

RUNS = [("Llama-3.2-3B MCTS", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard", "rq1_l3b_chain_spans.csv", 18720, 114695),
        ("Llama-3.2-3B best-first", "llama_3_2_3b_instruct_math500_l5_bfs_k8_hard", "rq1_l3b_chain_spans.csv", 18720, 114695),
        ("Llama-3.1-8B MCTS", "meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard", "rq1_l8b_chain_spans.csv", 16384, 131072),
        ("Llama-3.1-8B best-first", "meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard", "rq1_l8b_chain_spans.csv", 16384, 131072)]
THS = [0.05, 0.1, 0.2]


def parents(run):
    par = {}
    for line in open(E6 / run / "nodes.jsonl"):
        n = json.loads(line)
        par[(n["problem"], n["node"])] = n["parent"]
    return par


def prefix_closed(spans, base_keep, par):
    """Drop a span if an ancestor node already had a span dropped (at eviction time, in eviction order)."""
    keep = base_keep.copy()
    dropped = defaultdict(set)
    for k in sorted(range(len(spans)), key=lambda i: spans[i]["t_evict"]):
        s = spans[k]
        p, n = s["problem"], s["node"]
        a, bad = par.get((p, n)), False
        while a is not None:
            if a in dropped[p]:
                bad = True
                break
            a = par.get((p, a))
        if bad:
            keep[k] = False
        if not keep[k]:
            dropped[p].add(n)
    return keep


def evaluate(chains, back, keep):
    usable = broken = recomp = 0.0
    for _, chain in chains:
        ok = True
        for sid in chain:
            if ok and keep[sid]:
                usable += back[sid]
            else:
                if keep[sid]:
                    broken += back[sid]
                recomp += back[sid]
                ok = False
    tot = usable + recomp
    return usable / tot, broken / tot, recomp / tot


def main():
    m_l3b, m_new = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    out = []
    for lab, run, csvf, pool, bpt in RUNS:
        rows = [r for r in csv.DictReader(open(E6 / csvf)) if r["run"] == run and int(r["pool_tokens"]) == pool]
        assert all(int(r["sid"]) == i for i, r in enumerate(rows)), "sid order mismatch"
        spans = [{"problem": r["problem"], "node": r["node"], "t_evict": float(r["t_evict"]), "te": float(r["t_evict"]),
                  "tokens": int(r["tokens"]), "came_back": int(r["came_back"]), "pause_s": float(r["pause_s"] or 0),
                  "t_dead": float(r["t_dead"])} for r in rows]
        back = np.array([int(r["back_tokens"] or 0) * int(r["came_back"]) for r in rows], float)
        tok = np.array([s["tokens"] for s in spans], float)
        chains = json.loads((E6 / f"chains_{run}_{pool}.json").read_text())
        model = m_new if "3.2-3B" in lab else m_l3b                    # always a model that never saw this model
        p = model.predict_proba(span_feats(run, spans))[:, 1]
        par = parents(run)
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        pol = {"write-back (alive)": alive}
        for th in THS:
            b = alive & (p >= th)
            pol[f"blind p>={th}"] = b
            pol[f"prefix-closed blind p>={th}"] = prefix_closed(spans, b, par)
        pol["oracle"] = back > 0
        print(f"\n== {lab} | {len(spans)} evicted spans, {len(chains)} requests with returning spans | "
              f"returning {back.sum() * bpt / 1e9:.1f} GB")
        print(f"   {'policy':30s} {'SSD GB':>7s} {'usable':>7s} {'broken':>7s} {'recomputed':>10s} {'naive recompute':>15s}")
        for name, keep in pol.items():
            u, br, rc = evaluate(chains, back, keep)
            naive = back[~keep].sum() / back.sum()
            ssd = simulate(spans, np.where(keep, tok, 0), np.ones(len(spans)), 1e9, bpt)["ssd_GB"]
            print(f"   {name:30s} {ssd:7.1f} {u:7.1%} {br:7.1%} {rc:10.1%} {naive:15.1%}")
            out.append({"run": lab, "policy": name, "ssd_GB": ssd, "usable": u, "broken": br, "recomputed": rc,
                        "naive_recomputed": naive})
    (E6 / "prefix_valid.json").write_text(json.dumps(out, indent=1))
    print(f"\n-> {E6 / 'prefix_valid.json'}  ('naive recompute' = what earlier analyses assumed: only dropped spans)")


if __name__ == "__main__":
    main()
