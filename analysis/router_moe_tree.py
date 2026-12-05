"""Tree search KV as MoE experts: which subtree to keep at each level, and in which ORDER to run the work, judged
ONLY by SSD endurance (bytes written to flash). Trace replay, laptop; no new GPU data.

MoE mapping: tree depth = layer; the nodes at a depth = that layer's experts; one request's path root..leaf = one
token routed top-1 through every layer; the node's KV span = the expert's weights.

PART 1  per-level activation profile (what MoE offloading papers measure for experts): nodes per level, share ever
        re-activated, skew (top-1 / top-3 node share of a level's activations), temporal locality (same node at that
        level in the tree's next request), reuse distance; and "how many subtrees per level must be kept" so that a
        decayed-frequency top-k predicts >= 90% of the next request's node at that level.
PART 2  shared fast-memory pool (GPU + DRAM, C tokens) for all concurrent streams; everything evicted alive goes to
        the SSD once (KV is immutable; TRIM when the node dies: closed and all children dead, or the problem ends).
        Endurance metrics: W_all = bytes written if every evicted live node is saved (no recompute);
        W_need = bytes written if only nodes that are used again are saved (oracle admission, lower bound for zero
        recompute). Residency policies (MoE caching analogues):
          LRU | LFU-decay (activation frequency, half-life h requests: MoE-Infinity-style) |
          level-topk (per tree and level keep the k_d most-activated subtrees, others LRU first: "experts per layer") |
          level-topk+depth (also prefer evicting deep levels) | Belady (true next use; bound)
        k_d and h are TUNED on Llama-3.2-3B MCTS and then frozen for every other run.
PART 3  ORDERING with the same batch (S requests per tick) and the same pool: streams = independent request sequences
        (an MCTS / best-first tree; a best-of-N chain).  Orders:
          gang       at most S streams in progress, each runs to completion (what the runs did: --par)
          fair RR    every ready stream gets a turn round-robin (multi-tenant FCFS: many searches at once)
          affinity   among ready streams pick the S whose next request has the most KV already resident (SGLang-style
                     longest-prefix-first), at most A = 2S streams in progress
Usage (from analysis/): ~/pkvenv/bin/python router_moe_tree.py [--parts 123] [--caps 4096,8192,16384]
"""
import argparse
import heapq
import json
import sys
from collections import OrderedDict, defaultdict

import numpy as np

from admission_buffer_sim import E6

RUNS = {  # label: (run dir, KV bytes/token, stream unit)
    "L3B MCTS": ("llama_3_2_3b_instruct_math500_l5_mcts_k8_hard", 114695, "problem"),
    "L3B best-first": ("llama_3_2_3b_instruct_math500_l5_bfs_k8_hard", 114695, "problem"),
    "L8B MCTS": ("meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard", 131072, "problem"),
    "L8B best-first": ("meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard", 131072, "problem"),
    "gemma MCTS": ("gemma_4_e4b_it_math500_l5_mcts_k8_hard", 22184, "problem"),
    "gemma best-first": ("gemma_4_e4b_it_math500_l5_bfs_k8_hard", 22184, "problem"),
    "gemma beam": ("gemma_4_e4b_it_math500_l5_beam_k8_hard", 22184, "problem"),
    "gemma best-of-N": ("gemma_4_e4b_it_math500_l5_bon_k8_hard", 22184, "chain"),
    "gemma-12B MCTS": ("gemma_4_12b_it_math500_l5_mcts_k8_hard", 335872, "problem"),
    "L8B beam": ("meta_llama_3_1_8b_instruct_math500_l5_beam_k8_hard", 131072, "problem"),
    "L8B best-of-N": ("meta_llama_3_1_8b_instruct_math500_l5_bon_k8_hard", 131072, "chain"),
}
TUNE_ON = "L3B MCTS"


# ----------------------------------------------------------------------------------------------------------- loading
def load(run, unit):
    """Returns streams {sid: [req]}, req = (path tuple of global node ids, born list), node tok/depth/parent,
    dependency of a stream on another stream's first request (best-of-N chains need the root expansion),
    close order per problem, and the as-run global order of (sid, req index)."""
    tok, depth, parent = {}, {}, {}
    for line in open(E6 / run / "nodes.jsonl"):
        n = json.loads(line)
        g = (n["problem"], n["node"])
        tok[g] = len(n["new_ids"]); depth[g] = n["depth"]
        parent[g] = (n["problem"], n["parent"]) if n["parent"] is not None else None
    streams, order, last_sel, closed = defaultdict(list), [], {}, defaultdict(list)
    dep, stream_of = {}, {}
    for line in open(E6 / run / "events.jsonl"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        ev, pr = e.get("ev"), e.get("problem")
        if ev == "select":
            path = e.get("path")
            if not path or (len(path) == 1 and path[0] != "n0"):     # best-first logs only the leaf
                path, n = [], e["node"]
                while n is not None:
                    path.append(n)
                    pp = parent.get((pr, n))
                    n = pp[1] if pp else None
                path = path[::-1]
            gp = tuple((pr, x) for x in path)
            sid = (pr,) if unit == "problem" or len(path) < 2 else (pr, path[1])
            if unit == "chain" and len(path) >= 2:
                dep[sid] = (pr,)
            streams[sid].append([gp, []])
            last_sel[(pr, path[-1])] = (sid, len(streams[sid]) - 1)
            if path[-1] != "n0":
                stream_of[(pr, path[-1])] = sid          # its close follows its own expansion, in this stream
            order.append((sid, len(streams[sid]) - 1))
        elif ev == "gen":
            key = (pr, e["parent"])
            if key in last_sel:
                sid, i = last_sel[key]
                streams[sid][i][1].append((pr, e["node"]))
                stream_of[(pr, e["node"])] = sid
        elif ev == "close":
            g = (pr, e["node"])
            s_ = stream_of.get(g)
            if s_ is not None:
                closed[(s_, len(streams[s_]) - 1)].append(g)
    return streams, tok, depth, parent, dep, order, closed


# ------------------------------------------------------------------------------------------------------- part 1
def part1(lab, streams, tok, depth):
    by_level = defaultdict(lambda: {"nodes": set(), "act": defaultdict(int), "same": [0, 0], "dist": []})
    pred = defaultdict(lambda: defaultdict(lambda: [0, 0]))   # level -> k -> [hits, total]
    for sid, reqs in streams.items():
        last, freq, prev = {}, defaultdict(float), {}
        for i, (path, born) in enumerate(reqs):
            for g in path[1:]:
                d = depth[g]
                L = by_level[min(d, 8)]
                L["nodes"].add(g); L["act"][g] += 1
                if g in last:
                    L["dist"].append(i - last[g])
                last[g] = i
                # predictor: decayed-frequency top-k among this level's nodes seen so far (before this request)
                cands = sorted((v, n) for n, v in freq.items() if depth[n] == d)[::-1]
                for k in (1, 2, 3, 4):
                    pred[min(d, 8)][k][1] += 1
                    pred[min(d, 8)][k][0] += g in {n for _, n in cands[:k]}
                if d in prev:
                    L["same"][1] += 1; L["same"][0] += prev[d] == g
            for n in list(freq):
                freq[n] *= 0.8
            prev = {depth[g]: g for g in path[1:]}
            for g in path[1:]:
                freq[g] += 1
            for b in born:
                by_level[min(depth[b], 8)]["nodes"].add(b)
                freq.setdefault(b, 0.0)
    rows = []
    print(f"\n== {lab}: per-level activation profile (level 8 = 8+)")
    print(f"   {'lvl':>3s} {'nodes':>6s} {'re-act':>6s} {'top1':>5s} {'top3':>5s} {'same next':>9s} {'dist p50':>8s} "
          f"| decayed-freq top-k predicts next node at this level: k=1 / 2 / 3 / 4 | k for 90%")
    for d in sorted(by_level):
        L = by_level[d]
        acts = L["act"]
        nre = sum(1 for n in L["nodes"] if acts.get(n, 0) >= 2) / max(1, len(L["nodes"]))
        # skew within each tree: per stream-level, top-1 share; aggregate weighted
        per = defaultdict(list)
        for n, c in acts.items():
            per[n[0]].append(c)
        top1 = sum(max(v) for v in per.values()) / max(1, sum(sum(v) for v in per.values()))
        top3 = sum(sum(sorted(v)[-3:]) for v in per.values()) / max(1, sum(sum(v) for v in per.values()))
        same = L["same"][0] / max(1, L["same"][1])
        dist = np.median(L["dist"]) if L["dist"] else float("nan")
        acc = [pred[d][k][0] / max(1, pred[d][k][1]) for k in (1, 2, 3, 4)]
        k90 = next((k for k, a in zip((1, 2, 3, 4), acc) if a >= 0.9), ">4")
        print(f"   {d:3d} {len(L['nodes']):6d} {nre:6.0%} {top1:5.0%} {top3:5.0%} {same:9.0%} {dist:8.0f} | "
              f"{acc[0]:5.0%} / {acc[1]:4.0%} / {acc[2]:4.0%} / {acc[3]:4.0%} | {k90}")
        rows.append({"level": d, "nodes": len(L["nodes"]), "reactivated": nre, "top1": top1, "top3": top3,
                     "same_next": same, "dist_p50": dist, "topk_acc": acc, "k90": k90})
    return rows


# ------------------------------------------------------------------------------------------------------- part 2/3
class Sim:
    """Shared pool of C tokens; per-node residency; SSD accounting for W_all and W_need."""

    def __init__(self, C, tok, depth, parent, policy, params, next_use_fn):
        self.C, self.tok, self.depth, self.parent = C, tok, depth, parent
        self.pol, self.prm, self.next_use = policy, params, next_use_fn
        self.res = OrderedDict()                     # LRU order
        self.size = 0
        self.freq = defaultdict(float)
        self.clock = defaultdict(int)                # per problem: request count (for decay)
        self.fstamp = {}
        self.kids = defaultdict(set)
        self.dead = set()
        self.closed = set()
        self.ssd_all, self.ssd_need = set(), set()
        self.W_all = self.W_need = self.R_ssd = 0.0
        self.hit = self.req = 0.0
        self.overflow = 0
        # SSD admission rules tracked side by side (admission does not change residency)
        self.pending, self.lv = {}, defaultdict(lambda: [0, 0])          # level -> [came back, resolved]
        self.rules = {r: {"ssd": set(), "W": 0.0, "rc": 0.0} for r in params.get("rules", [])}

    def lvl(self, n):
        return min(self.depth.get(n, 0), 8)

    def admit(self, rule, n, t):
        if rule == "none":
            return False
        if rule == "all":
            return True
        if rule == "need":
            return self.next_use(n, t) < float("inf")
        if rule.startswith("level<="):
            return self.depth.get(n, 0) <= int(rule.split("=")[1])
        if rule.startswith("level-online"):
            th = float(rule.split()[-1])
            r, m = self.lv[self.lvl(n)]
            return (r + 1) / (m + 2) >= th
        raise ValueError(rule)

    def f(self, n):
        """decayed activation frequency, half-life h requests of n's own tree"""
        if n not in self.fstamp:
            return 0.0
        h = self.prm.get("h", 8)
        return self.freq[n] * 0.5 ** ((self.clock[n[0]] - self.fstamp[n]) / h)

    def touch(self, n):
        self.freq[n] = self.f(n) + 1.0
        self.fstamp[n] = self.clock[n[0]]

    def access(self, path, born, t):
        pr = path[0][0]
        self.clock[pr] += 1
        for g in path[1:]:
            self.req += self.tok[g]
            if g in self.res:
                self.hit += self.tok[g]
                self.res.move_to_end(g)
            else:
                if g in self.ssd_all:
                    self.R_ssd += self.tok[g]
                if g in self.pending:
                    L = self.lv[self.pending.pop(g)]; L[0] += 1; L[1] += 1
                for R in self.rules.values():
                    if g not in R["ssd"]:
                        R["rc"] += self.tok[g]
                self.res[g] = True; self.size += self.tok[g]
            self.touch(g)
        if path[0] not in self.res:                       # root (prompt head) shared per problem
            self.res[path[0]] = True; self.size += self.tok[path[0]]
        else:
            self.res.move_to_end(path[0])
        for b in born:
            self.res[b] = True; self.size += self.tok[b]
            self.kids[self.parent[b]].add(b)
            self.fstamp[b] = self.clock[pr]; self.freq[b] = 0.0

    def victims(self, pinned, t):
        cand = [n for n in self.res if n not in pinned]
        if self.pol == "LRU":
            return cand                                   # OrderedDict order = LRU first
        if self.pol == "LFU-decay":
            return sorted(cand, key=lambda n: self.f(n))
        if self.pol == "Belady":
            return sorted(cand, key=lambda n: -self.next_use(n, t))
        if self.pol.startswith("level-topk"):
            k = self.prm["k"]
            groups = defaultdict(list)
            for n in cand:
                if self.depth.get(n, 0) > 0:
                    groups[(n[0], self.depth[n])].append(n)
            keep = set()
            for (pr, d), ns in groups.items():
                kd = k[min(d, len(k) - 1)]
                keep.update(sorted(ns, key=lambda n: -self.f(n))[:kd])
            lru_rank = {n: i for i, n in enumerate(cand)}
            if self.pol == "level-topk+depth":
                key = lambda n: (n in keep, -self.depth.get(n, 0), lru_rank[n])    # noqa: E731
            else:
                key = lambda n: (n in keep, lru_rank[n])                           # noqa: E731
            return sorted(cand, key=key)
        raise ValueError(self.pol)

    def evict(self, pinned, t):
        if self.size <= self.C:
            return
        for n in self.victims(pinned, t):
            if self.size <= self.C:
                break
            del self.res[n]; self.size -= self.tok[n]
            if n not in self.dead:
                b = self.tok[n]
                if n not in self.ssd_all:
                    self.ssd_all.add(n); self.W_all += b
                if n not in self.ssd_need and self.next_use(n, t) < float("inf"):
                    self.ssd_need.add(n); self.W_need += b
                self.pending[n] = self.lvl(n)
                for name, R in self.rules.items():
                    if n not in R["ssd"] and self.admit(name, n, t):
                        R["ssd"].add(n); R["W"] += b
        if self.size > self.C:
            self.overflow += 1

    def close(self, n):
        self.closed.add(n)
        self._check_dead(n)

    def _check_dead(self, n):
        while n is not None and n not in self.dead and n in self.closed and all(k in self.dead for k in self.kids[n]):
            self.kill(n)
            n = self.parent.get(n)

    def kill(self, n):
        self.dead.add(n)
        self.ssd_all.discard(n); self.ssd_need.discard(n)        # TRIM
        if n in self.pending:
            self.lv[self.pending.pop(n)][1] += 1
        for R in self.rules.values():
            R["ssd"].discard(n)

    def end_problem(self, pr, nodes):
        for n in nodes:
            self.kill(n)
            if n in self.res:
                del self.res[n]; self.size -= self.tok[n]


def schedule(streams, dep, order, kind, S, sim_fn=None):
    """Yields batches (lists of (sid, idx)) of up to S requests. kind: asrun | gang | fair | affinity."""
    if kind == "asrun":
        for i in range(0, len(order), S):
            yield order[i:i + S]
        return
    first = {}
    for k, (s, i) in enumerate(order):
        first.setdefault(s, k)
    sids = sorted(streams, key=lambda s: first.get(s, 0))
    pos = {s: 0 for s in sids}
    done = set()
    started = []
    root_done = set()
    peaks = []
    while len(done) < len(sids):
        ready = [s for s in sids if s not in done and (s not in dep or dep[s] in root_done)]
        if kind == "gang":
            act = [s for s in started if s not in done]
            for s in ready:
                if len(act) >= S:
                    break
                if s not in act:
                    act.append(s); started.append(s)
            batch = act[:S]
        elif kind == "gangcap":
            # admission control: reserve for each stream the mean PEAK context of streams already finished
            # (known only after they finish; before any finishes, cap / 8)
            cap, ctx = sim_fn
            est = np.mean(peaks) if peaks else cap / 8
            act = [s for s in started if s not in done]
            ws = sum(max(ctx(s, pos[s]), est) for s in act)
            for s in ready:
                if s in act or len(act) >= S:
                    continue
                c = max(ctx(s, pos[s]), est)
                if act and ws + c > cap:
                    break
                act.append(s); started.append(s); ws += c
            batch = act[:S]
        elif kind == "fair":
            batch = ready[:S]
            # rotate: move served streams to the back
            sids = [s for s in sids if s not in batch] + batch
        elif kind == "affinity":
            act = [s for s in started if s not in done]
            pool = act + [s for s in ready if s not in act][:max(0, 2 * S - len(act))]
            scored = sorted(pool, key=lambda s: -sim_fn(streams[s][pos[s]][0]))
            batch = scored[:S]
            for s in batch:
                if s not in started:
                    started.append(s)
        if not batch:
            break
        out = []
        for s in batch:
            out.append((s, pos[s]))
            pos[s] += 1
            if pos[s] >= len(streams[s]):
                done.add(s)
                if kind == "gangcap" and len(s) > 1 or (kind == "gangcap" and len(streams) and not dep):
                    peaks.append(max(sim_fn[1](s, j) for j in range(len(streams[s]))))
                if len(s) == 1:
                    root_done.add(s)
        yield out


def replay(data, C, policy, params, kind, S):
    streams, tok, depth, parent, dep, order, closed = data
    # global sequence for next-use (Belady / W_need) must follow the SAME schedule: two passes
    def ctx(s, i):
        path, born = streams[s][min(i, len(streams[s]) - 1)]
        return sum(tok[g] for g in path[1:]) + sum(tok[b] for b in born) + 1
    batches = list(schedule(streams, dep, order, kind, S, sim_fn=(0.9 * C, ctx) if kind == "gangcap" else None))         if kind != "affinity" else None
    if kind == "affinity":
        # affinity depends on residency: run once with LRU-guided residency to fix the order, then replay policies
        probe = Sim(C, tok, depth, parent, "LRU", {}, lambda n, t: float("inf"))
        resident = lambda path: sum(tok[g] for g in path if g in probe.res) / max(1, sum(tok[g] for g in path))  # noqa: E731
        batches = []
        for b in schedule(streams, dep, order, "affinity", S, sim_fn=resident):
            batches.append(b)
            for s, i in b:
                path, born = streams[s][i]
                probe.access(path, born, 0)
            probe.evict({g for s, i in b for g in streams[s][i][0]}, 0)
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

    sim = Sim(C, tok, depth, parent, policy, params, next_use)
    # deaths: closes happen right after the request that closed them; approximate by the stream's last request time
    close_after = closed                             # (sid, idx) -> nodes closed right after that request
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
            sim.access(path, born, t)
            pinned.update(path); pinned.update(born)
        sim.evict(pinned, t)
        for s, i in b:
            for n in close_after.get((s, i), []):
                sim.close(n)
            if i == len(streams[s]) - 1:
                remaining[s[0]] -= 1
                if remaining[s[0]] == 0:
                    sim.end_problem(s[0], prob_nodes[s[0]])
    return {"rules": {k: {"W_tok": v["W"], "rc_tok": v["rc"]} for k, v in sim.rules.items()},
            "W_all_tok": sim.W_all, "W_need_tok": sim.W_need, "hit": sim.hit / max(1, sim.req),
            "R_ssd_tok": sim.R_ssd, "ticks": len(batches), "overflow": sim.overflow}


def tune(data, C, S):
    """Grid over per-level keep counts k_d and half-life h on the tuning run (MCTS order as run); objective W_all."""
    best = None
    grid_k = [[0, 3, 2, 1, 1, 0], [0, 3, 3, 2, 1, 0], [0, 2, 2, 1, 0, 0], [0, 3, 2, 2, 1, 1], [0, 4, 3, 2, 1, 0],
              [0, 2, 1, 1, 0, 0], [0, 3, 2, 1, 0, 0]]
    for k in grid_k:
        for h in (4, 8, 16):
            for pol in ("level-topk", "level-topk+depth"):
                r = replay(data, C, pol, {"k": k, "h": h}, "asrun", S)
                if best is None or r["W_all_tok"] < best[0]:
                    best = (r["W_all_tok"], pol, k, h)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="123")
    ap.add_argument("--caps", default="0.5,1,2", help="fast-memory pool, GB of KV")
    ap.add_argument("--runs", default=",".join(RUNS))
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    caps = [float(x) for x in a.caps.split(",")]
    ctok = lambda lab, gb: int(gb * 1e9 / RUNS[lab][1])           # noqa: E731
    labs = [l for l in a.runs.split(",") if (E6 / RUNS[l][0] / "events.jsonl").exists()]
    data = {lab: load(RUNS[lab][0], RUNS[lab][2]) for lab in labs}
    out = {"part1": {}, "part2": [], "part3": [], "tuned": None}
    if "1" in a.parts:
        for lab in labs:
            s, tok, depth = data[lab][0], data[lab][1], data[lab][2]
            out["part1"][lab] = part1(lab, s, tok, depth)
    S_of = lambda lab: 128 if RUNS[lab][2] == "chain" else 8      # noqa: E731
    if "2" in a.parts:
        print(f"\n#### tuning level-topk on {TUNE_ON} (C = {caps[1]} GB, order as run) ####")
        best = tune(data[TUNE_ON], ctok(TUNE_ON, caps[1]), 8)
        print(f"   best: {best[1]} k per level {best[2]} half-life {best[3]} -> W_all {best[0] * RUNS[TUNE_ON][1] / 1e9:.1f} GB")
        out["tuned"] = {"policy": best[1], "k": best[2], "h": best[3]}
        prm = {"k": best[2], "h": best[3]}
        print("\n#### residency policies, order as run; SSD GB written: W_all (save every evicted live node) / "
              "W_need (save only nodes used again) ####")
        for lab in labs:
            bpt = RUNS[lab][1]
            line = f"   {lab:16s}"
            for C in caps:
                res = {}
                for pol in ("LRU", "LFU-decay", "level-topk", "level-topk+depth", "Belady"):
                    r = replay(data[lab], ctok(lab, C), pol, prm, "asrun", S_of(lab))
                    res[pol] = r
                    out["part2"].append({"run": lab, "C": C, "policy": pol, **r,
                                         "W_all_GB": r["W_all_tok"] * bpt / 1e9, "W_need_GB": r["W_need_tok"] * bpt / 1e9})
                lru = res["LRU"]["W_all_tok"] or 1
                line += f" | C={C:g}GB: " + " ".join(f"{p.split('-')[0][:6]}:{res[p]['W_all_tok'] * bpt / 1e9:.1f}/{res[p]['W_need_tok'] * bpt / 1e9:.1f}"
                                                 for p in res)
            print(line)
    if "3" in a.parts:
        print("\n#### ORDERING (same batch S per tick, same pool C); SSD GB W_all / W_need, policy LRU and level-topk ####")
        prm = {"k": out["tuned"]["k"], "h": out["tuned"]["h"]} if out["tuned"] else {"k": [0, 3, 2, 1, 1, 0], "h": 8}
        for lab in labs:
            bpt = RUNS[lab][1]
            for C in caps:
                line = f"   {lab:16s} C={C:g}GB"
                for kind in ("asrun", "gang", "fair", "affinity"):
                    for pol in ("LRU", "level-topk"):
                        r = replay(data[lab], ctok(lab, C), pol, prm, kind, S_of(lab))
                        out["part3"].append({"run": lab, "C": C, "order": kind, "policy": pol, **r,
                                             "W_all_GB": r["W_all_tok"] * bpt / 1e9, "W_need_GB": r["W_need_tok"] * bpt / 1e9})
                        line += f" | {kind}/{pol[:5]} {r['W_all_tok'] * bpt / 1e9:6.1f}/{r['W_need_tok'] * bpt / 1e9:5.1f}"
                print(line)
    if "4" in a.parts:
        rules = ["none", "all", "need", "level<=3", "level-online 0.3", "level-online 0.5"]
        tuned = out["tuned"] or json.loads((E6 / "moe_tree.json").read_text())["tuned"]
        prm = {"k": tuned["k"], "h": tuned["h"], "rules": rules}
        print("\n#### PART 4: residency x order x SSD admission. Cells: SSD GB written / share of returning KV recomputed "
              "(ticks = schedule length; ovf = ticks over the pool) ####")
        print(f"   {'run':16s} {'C':>4s} {'order':8s} {'residency':16s} {'ticks':>5s} {'ovf':>4s} | " +
              " | ".join(f"{r:>16s}" for r in rules[1:]))
        p4 = []
        for lab in labs:
            bpt = RUNS[lab][1]
            for C in caps:
                for kind in ("asrun", "gangcap", "fair"):
                    for pol in ("LRU", tuned["policy"]):
                        r = replay(data[lab], ctok(lab, C), pol, prm, kind, S_of(lab))
                        base = r["rules"]["none"]["rc_tok"] or 1
                        cells = []
                        for name in rules[1:]:
                            v = r["rules"][name]
                            cells.append(f"{v['W_tok'] * bpt / 1e9:7.1f} / {v['rc_tok'] / base:5.1%}")
                            p4.append({"run": lab, "C": C, "order": kind, "policy": pol, "rule": name,
                                       "W_GB": v["W_tok"] * bpt / 1e9, "recomp": v["rc_tok"] / base,
                                       "ticks": r["ticks"], "overflow": r["overflow"]})
                        print(f"   {lab:16s} {C:4g} {kind:8s} {pol:16s} {r['ticks']:5d} {r['overflow']:4d} | " + " | ".join(cells))
        (E6 / "moe_tree4.json").write_text(json.dumps(p4, indent=1, default=str))
        print(f"\n-> {E6 / 'moe_tree4.json'}")
        return
    (E6 / "moe_tree.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"\n-> {E6 / 'moe_tree.json'}")


if __name__ == "__main__":
    main()
