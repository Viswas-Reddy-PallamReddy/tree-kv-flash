"""Keep the nodes most likely to be revisited (per level) in fast memory instead of pushing them to the SSD.

The search's own router is the predictor (MoE analogue: the gate predicts the next experts). Before every request,
the router (UCT for MCTS, value heap for best-first) is re-run H steps ahead on the logged tree state
(node_moe.lookahead: unexpanded children get their parent's PRM score).
  near set = nodes on the predicted paths of the next H1 = 8 requests   -> KEEP in GPU/DRAM
  far set  = nodes on the predicted paths of the next H2 = 32 requests
PART A  per level: does the router know which node at that level is visited next?  (top-1 = predicted next path)
        vs the MoE frequency predictor (most-visited node at that level so far).
PART B  shared fast-memory pool C (all concurrent trees, order as run).  Keep policies: LRU | router (evict nodes
        outside the near set first, then outside the far set, then LRU) | Belady (true next use; bound).
        What happens to an evicted live node:
          drop        never write; a revisit is recomputed                      -> SSD 0, recompute R
          all         write every evicted live node                             -> SSD W_all, recompute 0
          router-far  write only if the router still expects it within H2      -> SSD / recompute trade
          need        write only if it really is used again (oracle)            -> lower bound
Usage (from analysis/): ~/pkvenv/bin/python gate_keep_router_hint.py [--caps 1,2,4]
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np

import router_moe_tree as M
import router_lookahead_replay as NM
from admission_buffer_sim import E6

RUNS = ["L3B MCTS", "L8B MCTS", "gemma MCTS", "L3B best-first", "L8B best-first", "gemma best-first"]
H1, H2 = 8, 32


def predictions(run):
    """{problem: [(near set, far set, predicted next path) per request]} from the router replay."""
    algo, _, ev = NM.load(run)
    out = {}
    for prob, events in ev.items():
        sel, _ = NM.replay(algo, events, H2)
        rows = []
        for path, pred in sel:
            real = lambda ps: {(prob, n) for p in ps for n in p if not n.startswith("v")}   # noqa: E731
            rows.append((real(pred[:H1]), real(pred[:H2]), pred[0] if pred else []))
        out[prob] = rows
    return out


def part_a(lab, streams, depth, pred):
    """Per level: top-1 accuracy of the router's predicted next path vs the most-visited node so far."""
    acc = defaultdict(lambda: [0, 0, 0])        # level -> [router hits, freq hits, total]
    for sid, reqs in streams.items():
        pr = sid[0]
        P = pred.get(pr)
        if P is None or len(P) != len(reqs):
            continue
        visits = defaultdict(int)
        for i, (path, born) in enumerate(reqs):
            nxt = {depth[g]: g for g in path[1:]}
            rp = {depth.get((pr, n), -1): (pr, n) for n in P[i][2][1:] if not n.startswith("v")}
            for d, g in nxt.items():
                L = acc[min(d, 8)]
                L[2] += 1
                L[0] += rp.get(d) == g
                cands = [(c, n) for n, c in visits.items() if depth[n] == d]
                L[1] += bool(cands) and max(cands)[1] == g
            for g in path[1:]:
                visits[g] += 1
    print(f"\n== {lab}: which node at each level is visited next? top-1 accuracy (level 8 = 8+)")
    print(f"   {'level':>5s} {'router':>7s} {'frequency':>9s} {'visits':>7s}")
    rows = []
    for d in sorted(acc):
        r, f, t = acc[d]
        print(f"   {d:5d} {r / t:7.0%} {f / t:9.0%} {t:7d}")
        rows.append({"level": d, "router": r / t, "freq": f / t, "n": t})
    return rows


class KSim(M.Sim):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.near, self.far = {}, {}

    def victims(self, pinned, t):
        if self.pol != "router":
            return super().victims(pinned, t)
        cand = [n for n in self.res if n not in pinned]
        rank = {n: i for i, n in enumerate(cand)}
        return sorted(cand, key=lambda n: (n in self.near.get(n[0], ()), n in self.far.get(n[0], ()), rank[n]))

    def admit(self, rule, n, t):
        if rule == "router-far":
            return n in self.far.get(n[0], ())
        return super().admit(rule, n, t)


def run_sim(data, pred, C, pol, rules):
    streams, tok, depth, parent, dep, order, closed = data
    batches = list(M.schedule(streams, dep, order, "asrun", 8))
    uses = defaultdict(list)
    for t, b in enumerate(batches):
        for s, i in b:
            for g in streams[s][i][0]:
                uses[g].append(t)
    ptr = defaultdict(int)

    def next_use(n, t):
        L = uses.get(n, [])
        while ptr[n] < len(L) and L[ptr[n]] <= t:
            ptr[n] += 1
        return L[ptr[n]] if ptr[n] < len(L) else float("inf")

    sim = KSim(C, tok, depth, parent, pol, {"rules": rules}, next_use)
    remaining = defaultdict(int)
    for s in streams:
        remaining[s[0]] += 1
    prob_nodes = defaultdict(list)
    for n in tok:
        prob_nodes[n[0]].append(n)
    for t, b in enumerate(batches):
        pinned = set()
        for s, i in b:
            path, born = streams[s][i]
            P = pred.get(s[0])
            if P is not None and len(P) == len(streams[s]):
                sim.near[s[0]], sim.far[s[0]] = P[i][0], P[i][1]
            sim.access(path, born, t)
            pinned.update(path); pinned.update(born)
        sim.evict(pinned, t)
        for s, i in b:
            for n in closed.get((s, i), []):
                sim.close(n)
            if i == len(streams[s]) - 1:
                remaining[s[0]] -= 1
                if remaining[s[0]] == 0:
                    sim.end_problem(s[0], prob_nodes[s[0]])
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="1,2,4")
    ap.add_argument("--runs", default=",".join(RUNS))
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    caps = [float(x) for x in a.caps.split(",")]
    rules = ["none", "all", "router-far", "need"]
    out = {"A": {}, "B": []}
    for lab in a.runs.split(","):
        run, bpt, unit = M.RUNS[lab]
        data = M.load(run, unit)
        pred = predictions(run)
        ok = sum(1 for s, r in data[0].items() if s[0] in pred and len(pred[s[0]]) == len(r))
        print(f"\n######## {lab}: router replay aligned for {ok}/{len(data[0])} trees")
        out["A"][lab] = part_a(lab, data[0], data[2], pred)
        print(f"\n   fast-memory pool | keep policy | SSD GB written / recomputed GB (KV of revisited nodes that were dropped)")
        print(f"   {'C GB':>5s} {'keep':8s} {'hit':>5s} | {'drop (no SSD)':>15s} | {'write all':>13s} | {'router-far':>15s} | {'oracle need':>13s}")
        for C in caps:
            for pol in ("LRU", "router", "Belady"):
                sim = run_sim(data, pred, int(C * 1e9 / bpt), pol, rules)
                R = {k: (v["W"] * bpt / 1e9, v["rc"] * bpt / 1e9) for k, v in sim.rules.items()}
                hit = sim.hit / max(1, sim.req)
                print(f"   {C:5g} {pol:8s} {hit:5.0%} | {R['none'][0]:5.1f} / {R['none'][1]:6.1f} | "
                      f"{R['all'][0]:5.1f} / {R['all'][1]:4.1f} | {R['router-far'][0]:5.1f} / {R['router-far'][1]:6.1f} | "
                      f"{R['need'][0]:5.1f} / {R['need'][1]:4.1f}" + (f"  (pool overflow {sim.overflow} ticks)" if sim.overflow else ""))
                out["B"].append({"run": lab, "C": C, "keep": pol, "hit": hit, "overflow": sim.overflow,
                                 **{f"{k}_W_GB": v[0] for k, v in R.items()}, **{f"{k}_rc_GB": v[1] for k, v in R.items()}})
    (E6 / "keep_predict.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {E6 / 'keep_predict.json'}")


if __name__ == "__main__":
    main()
