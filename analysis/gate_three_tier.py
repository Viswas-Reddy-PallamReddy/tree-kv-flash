"""Three tiers for tree-search KV: HOT stays in fast memory (never written), COLD-but-likely goes to the SSD,
the rest is dropped (recomputed if it ever comes back).

Two engine-only predictors (GBDT on agnostic.AGN, trained on the five Llama-3.2-3B runs only):
  gate_soon  P(node reused within the next 8 requests of its tree)   -> keep / evict order   (the MoE 'gate')
  gate_ever  P(node reused at all before its tree ends)               -> SSD admission of an evicted node
Keep (residency) policies:  LRU | level-topk+depth (MoE per-level frequency, tuned k) | learned (gate_soon) | Belady
Admission of an evicted live node:
  none          drop everything (SSD 0)
  all           write everything evicted
  ever>=theta   write if gate_ever >= theta, else drop
  need          write only if it really is reused (oracle)
An SSD copy stays until the node dies (TRIM); a re-evicted node with an SSD copy is not rewritten.
Reported per (keep, admit): SSD GB written, SSD GB read back, GB recomputed, fast-memory hit rate, and per level
where the evicted bytes went (MoE view: which levels are hot / cold / dead).
Usage (from analysis/): ~/pkvenv/bin/python gate_three_tier.py [--runs ...] [--caps "L3B MCTS=4,..."]
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np

import features_engine_only as AG
import gate_keep_learned as KL
import router_moe_tree as M
from admission_buffer_sim import E6

W = 8
THETAS = [0.05, 0.1, 0.2, 0.3, 0.5]
CAPS = {"L3B MCTS": 4, "L8B MCTS": 4, "gemma MCTS": 2, "gemma-12B MCTS": 16, "L8B best-first": 2,
        "gemma best-of-N": 2, "L8B beam": 2, "L8B best-of-N": 2}
KEEPS = ["LRU", "level-topk+depth", "learned", "Belady"]
TOPK = {"k": [0, 3, 2, 1, 0, 0], "h": 4}


def train():
    Xs, ys, es = [], [], []
    for _, run in AG.RUNS:
        _, trees = AG.load(run)
        X, y, _, ev = AG.samples(trees, W, every=2)
        Xs.append(X); ys.append(y); es.append(ev)
    X, y, ev = np.vstack(Xs), np.concatenate(ys), np.concatenate(es)
    soon, ever = AG.gbdt().fit(X, y), AG.gbdt().fit(X, ev)
    print(f"gates: {len(y)} samples from {len(AG.RUNS)} Llama-3B runs; reused within {W}: {y.mean():.0%}, "
          f"reused ever: {ev.mean():.0%}")
    return soon, ever


class TSim(KL.LSim):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.ever_model, self.pever = None, {}
        for R in self.rules.values():
            R.update(rd=0.0, lvW=defaultdict(float), lvD=defaultdict(float), lvRC=defaultdict(float),
                     wrote={}, readset=set())
        self.lvhit = defaultdict(float)

    def access(self, path, born, t):
        for g in path[1:]:
            if g not in self.res:
                for R in self.rules.values():
                    if g in R["ssd"]:
                        R["rd"] += self.tok[g]; R["readset"].add(g)
                    else:
                        R["lvRC"][self.lvl(g)] += self.tok[g]
            else:
                self.lvhit[self.lvl(g)] += self.tok[g]
        super().access(path, born, t)

    def victims(self, pinned, t):
        cand = [n for n in self.res if n not in pinned]
        if cand:                                     # gate_ever for every possible victim (used at admission)
            F = np.array([self.feat(n) for n in cand], float)
            self.pever = dict(zip(cand, self.ever_model.predict_proba(F)[:, 1]))
            if self.pol == "learned":
                ps = self.model.predict_proba(F)[:, 1]
                rank = {n: i for i, n in enumerate(cand)}
                sc = dict(zip(cand, ps))
                return sorted(cand, key=lambda n: (sc[n], rank[n]))
        if self.pol == "learned":
            return cand
        return M.Sim.victims(self, pinned, t)

    def admit(self, rule, n, t):
        if rule.startswith("ever>="):
            return self.pever.get(n, 1.0) >= float(rule[6:])
        return super().admit(rule, n, t)

    def evict(self, pinned, t):
        """as moe_tree.Sim.evict, plus per-level tallies of where evicted live bytes went"""
        if self.size <= self.C:
            return
        for n in self.victims(pinned, t):
            if self.size <= self.C:
                break
            del self.res[n]; self.size -= self.tok[n]
            if n in self.dead:
                continue
            b, L = self.tok[n], self.lvl(n)
            self.pending[n] = L
            for name, R in self.rules.items():
                if n in R["ssd"]:
                    continue                          # SSD copy still valid: no rewrite
                if self.admit(name, n, t):
                    R["ssd"].add(n); R["W"] += b; R["lvW"][L] += b; R["wrote"][n] = L
                else:
                    R["lvD"][L] += b
        if self.size > self.C:
            self.overflow += 1


def waste(R, g):
    """per level: bytes written to the SSD that were never read back"""
    out = defaultdict(float)
    for n, L in R["wrote"].items():
        if n not in R["readset"]:
            out[L] += R["_tok"][n]
    return {L: g(v) for L, v in sorted(out.items())}


def run(lab, C_gb, keep, soon, ever, rules):
    run_dir, bpt, unit = M.RUNS[lab]
    data = M.load(run_dir, unit)
    streams, tok, depth, parent, dep, order, closed = data
    _, trees = AG.load(run_dir)
    batches = list(M.schedule(streams, dep, order, "asrun", 128 if unit == "chain" else 8))
    cnt, pidx = defaultdict(int), {}
    for s, i in order:
        pidx[(s, i)] = cnt[s[0]]; cnt[s[0]] += 1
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

    sim = TSim(int(C_gb * 1e9 / bpt), tok, depth, parent, keep, {"rules": rules, **TOPK}, next_use)
    sim.model, sim.ever_model = soon, ever
    bat = {pr: AG.born_at(t) for pr, t in trees.items()}
    for pr, t in trees.items():
        sim.tr[pr] = AG.Tracker(t); sim.cur[pr] = 0
    remaining = defaultdict(int)
    for s in streams:
        remaining[s[0]] += 1
    prob_nodes = defaultdict(list)
    for n in tok:
        prob_nodes[n[0]].append(n)
    for t, b in enumerate(batches):
        pinned = set()
        for s, i in b:
            pr = s[0]
            path, born = streams[s][i]
            k = pidx[(s, i)]
            tr = sim.tr.get(pr)
            if tr is not None and k < len(trees[pr]["paths"]):
                tr.step(k, bat[pr].get(k + 1, []))
                sim.cur[pr] = k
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
    g = lambda x: x * bpt / 1e9                                         # noqa: E731
    for R in sim.rules.values():
        R["_tok"] = tok
    out = {"hit": sim.hit / max(1, sim.req), "overflow": sim.overflow, "req_GB": g(sim.req),
           "lv_hit_GB": {L: g(v) for L, v in sorted(sim.lvhit.items())}, "rules": {}}
    for name, R in sim.rules.items():
        out["rules"][name] = {"W_GB": g(R["W"]), "rd_GB": g(R["rd"]), "rc_GB": g(R["rc"]),
                              "lvW_GB": {L: g(v) for L, v in sorted(R["lvW"].items())},
                              "lvD_GB": {L: g(v) for L, v in sorted(R["lvD"].items())},
                              "lvRC_GB": {L: g(v) for L, v in sorted(R["lvRC"].items())},
                              "lvWaste_GB": waste(R, g)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=",".join(CAPS))
    ap.add_argument("--caps", default="", help='override, e.g. "L3B MCTS=2,gemma-12B MCTS=8"')
    ap.add_argument("--out", default="tiered")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    caps = dict(CAPS)
    for kv in filter(None, a.caps.split(",")):
        k, v = kv.split("="); caps[k] = float(v)
    soon, ever = train()
    rules = ["none", "all"] + [f"ever>={th}" for th in THETAS] + ["need"]
    res = []
    for lab in a.runs.split(","):
        if lab not in M.RUNS or not (E6 / M.RUNS[lab][0] / "events.jsonl").exists():
            print(f"\n{lab}: run not on this machine -- skipped"); continue
        C = caps[lab]
        print(f"\n######## {lab}, fast-memory pool {C:g} GB  (GB per run; SSD writes are the endurance cost)")
        print(f"   {'keep':17s} {'hit':>5s} | {'admit':10s} {'SSD write':>9s} {'SSD read':>8s} {'recompute':>9s}")
        for keep in KEEPS:
            r = run(lab, C, keep, soon, ever, rules)
            res.append({"run": lab, "C": C, "keep": keep, **r})
            for name in rules:
                R = r["rules"][name]
                print(f"   {keep:17s} {r['hit']:5.0%} | {name:10s} {R['W_GB']:9.1f} {R['rd_GB']:8.1f} {R['rc_GB']:9.1f}"
                      + (f"  (overflow {r['overflow']})" if r["overflow"] and name == "none" else ""))
            if keep == "learned":
                R = r["rules"]["ever>=0.2"]
                Ls = sorted(set(R["lvW_GB"]) | set(R["lvD_GB"]) | set(r["lv_hit_GB"]))
                print(f"   per level, learned keep + ever>=0.2 (GB): level: fast hits / evicted->SSD / evicted->dropped")
                print("     " + "  ".join(f"L{L}{'+' if L == 8 else ''}: {r['lv_hit_GB'].get(L, 0):.1f}/"
                                          f"{R['lvW_GB'].get(L, 0):.1f}/{R['lvD_GB'].get(L, 0):.1f}" for L in Ls))
    (E6 / f"{a.out}.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"\n-> {E6 / (a.out + '.json')}")


if __name__ == "__main__":
    main()
