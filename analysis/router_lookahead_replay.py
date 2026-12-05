"""Node-level reuse in tree search, analysed the way MoE expert offloading analyses expert activations.

Analogy: a tree node's KV = an expert's weights; one search iteration = one token; the selection rule (UCT argmax for
MCTS, value max-heap for best-first) = the router; the KV the expansion request needs (root..leaf path) = the
activated experts. Replays each problem's controller state exactly from events.jsonl (gen / prm / upd / close).

  1. activation statistics: never-reused share, skew (top-1% / top-10% of nodes' share of activated KV), by tree
     level, reuse distance (iterations between activations), temporal locality between consecutive iterations
  2. router replay: the selection rule re-run on the logged state predicts the next path; exact-match rate
  3. look-ahead ("pre-gating"): run the router H iterations ahead with virtual children (value = leaf's PRM score)
     and compare the predicted activated set with the real one (byte-weighted recall / precision), against MoE-style
     recency (last H paths) and frequency (most-activated nodes, same token budget) predictors
  4. node cache per tree (capacity C tokens; the root is pinned): LRU, LFU, look-ahead (evict farthest predicted
     use), Belady (true next use); hit share of requested KV tokens
Usage: python analysis/router_lookahead_replay.py [--horizons 1,2,4,8,16] [--caps 512,1024,2048]
"""
import argparse
import copy
import heapq
import json
import math
from collections import defaultdict
from pathlib import Path

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
RUNS = [("W1 MCTS", "llama_3_2_3b_instruct_math500_mcts_k4"), ("hard MCTS", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard"),
        ("W1 BFS", "llama_3_2_3b_instruct_math500_bfs_k4"), ("hard BFS", "llama_3_2_3b_instruct_math500_l5_bfs_k8_hard")]
C_UCT, EXPAND = 1.0, 3
DEPTH = {}


class State:
    def __init__(self, algo):
        self.algo = algo
        self.parent, self.kids, self.value = {"n0": None}, defaultdict(list), {"n0": 0.0}
        self.N, self.W = defaultdict(int), defaultdict(float)
        self.closed, self.expanded, self.terminal = set(), set(), set()
        self.tie, self.heap, self.tick = {"n0": 0}, [(-0.0, 0, "n0")], 1

    def q(self, n):
        return self.W[n] / self.N[n] if self.N[n] else (self.value.get(n) or 0.0)

    def close_up(self, n):
        while n is not None and n not in self.closed:
            k = self.kids[n]
            if not (n in self.terminal or (n in self.expanded and k and all(c in self.closed for c in k))):
                return
            self.closed.add(n)
            n = self.parent[n]

    def path_to(self, n):
        p = []
        while n is not None:
            p.append(n)
            n = self.parent[n]
        return p[::-1]

    def select(self):
        """The router: next leaf to expand and its root..leaf path (None if the tree is exhausted)."""
        if self.algo == "bfs":
            while self.heap and (self.heap[0][2] in self.expanded or self.heap[0][2] in self.closed):
                heapq.heappop(self.heap)
            return self.path_to(self.heap[0][2]) if self.heap else None
        for _ in range(10000):
            n, path = "n0", ["n0"]
            while n in self.expanded and n not in self.terminal:
                open_k = [k for k in self.kids[n] if k not in self.closed]
                if not open_k:
                    self.close_up(n)
                    break
                ln = math.log(self.N[n] + 1)
                n = max(open_k, key=lambda k: self.q(k) + C_UCT * math.sqrt(ln / (self.N[k] + 1)))
                path.append(n)
            else:
                if "n0" in self.closed:
                    return None
                return path
            if "n0" in self.closed:
                return None
        return None

    def add_child(self, parent, nid, value, terminal):
        self.parent[nid], self.value[nid] = parent, value
        self.kids[parent].append(nid)
        if terminal:
            self.terminal.add(nid)
            self.closed.add(nid)

    def push(self, nid):
        if self.algo == "bfs" and nid not in self.terminal:
            heapq.heappush(self.heap, (-(self.value.get(nid) or 0.0), self.tick, nid))
            self.tick += 1

    def backup(self, path, values):
        for n in path:
            self.N[n] += len(values)
            self.W[n] += sum(values)


def lookahead(st, H):
    """Run the router H iterations ahead; unseen children get the leaf's PRM score. Returns list of predicted paths."""
    s = copy.deepcopy(st)
    out, vid = [], 0
    for _ in range(H):
        path = s.select()
        if path is None:
            break
        out.append(path)
        leaf = path[-1]
        s.expanded.add(leaf)
        v = s.value.get(leaf) or 0.0
        for _ in range(EXPAND):
            vid += 1
            c = f"v{vid}:{leaf}"
            s.add_child(leaf, c, v, False)
            s.push(c)
        s.backup(path, [v] * EXPAND)
    return out


def load(run):
    algo = json.loads((E6 / run / "config.json").read_text()).get("algo", "mcts")
    tok = {}
    for line in open(E6 / run / "nodes.jsonl"):
        n = json.loads(line)
        tok[(n["problem"], n["node"])] = len(n["new_ids"])
        DEPTH[(n["problem"], n["node"])] = n["depth"]
    ev = defaultdict(list)
    for line in open(E6 / run / "events.jsonl"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("problem"):
            ev[e["problem"]].append(e)
    return algo, tok, ev


def replay(algo, events, H):
    """Per select: (logged path, predicted paths H ahead from the state just before it). Also the creation iteration."""
    st = State(algo)
    sel, born = [], {"n0": 0}
    pend = {}                       # node -> (parent, terminal) until its PRM score arrives
    it = 0
    for e in events:
        k = e["ev"]
        if k == "select":
            path = e["path"] if algo == "mcts" else st.path_to(e["node"]) if e["node"] in st.parent else [e["node"]]
            pred = lookahead(st, H)
            sel.append((path, pred))
            st.expanded.add(e["node"])
            it = len(sel)
        elif k == "gen":
            pend[e["node"]] = (e["parent"], bool(e.get("terminal")))
            born[e["node"]] = it
        elif k == "prm":
            c = e.get("cid")
            if c in pend:
                p, term = pend.pop(c)
                st.add_child(p, c, e.get("score") or 0.0, term)
        elif k == "upd":
            for n, (N, W, _v) in e["nodes"].items():
                st.N[n], st.W[n] = N, W
            # best-first pushes the leaf's new non-terminal children after the backup
            if algo == "bfs" and sel:
                leaf = sel[-1][0][-1]
                for c in st.kids[leaf]:
                    if c not in st.terminal and c not in st.tie:
                        st.tie[c] = st.tick
                        st.push(c)
        elif k == "close":
            st.closed.add(e["node"])
    return sel, born


def wsum(nodes, tok, prob):
    return sum(tok.get((prob, n), 0) for n in nodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="1,2,4,8,16")
    ap.add_argument("--caps", default="512,1024,2048")
    ap.add_argument("--out", default=str(E6 / "node_moe.json"))
    ap.add_argument("--runs", default=None, help="label=run_dir,... (default: the Llama-3B runs)")
    a = ap.parse_args()
    runs = [tuple(x.split("=", 1)) for x in a.runs.split(",")] if a.runs else RUNS
    Hs = [int(x) for x in a.horizons.split(",")]
    caps = [int(x) for x in a.caps.split(",")]
    Hmax = max(Hs)
    out = {}
    for label, run in runs:
        algo, tok, ev = load(run)
        acts = defaultdict(int)            # (prob, node) -> activations (on an expansion path)
        act_it = defaultdict(list)
        node_tokens = {}
        level = {}
        exact = total_sel = 0
        la = {H: {"rec": [0.0, 0.0], "prec": [0.0, 0.0], "recency": [0.0, 0.0, 0.0], "freq": [0.0, 0.0, 0.0]} for H in Hs}
        overlap = [0.0, 0.0]
        stay = [0, 0]
        cache = {c: {p: [0.0, 0.0] for p in ("LRU", "LFU", "lookahead", "Belady")} for c in caps}
        for prob, events in ev.items():
            sel, born = replay(algo, events, Hmax)
            paths = [p for p, _ in sel]
            for (pr, n), t in tok.items():
                if pr == prob:
                    node_tokens[(prob, n)] = t
            for (p, pred) in sel:
                total_sel += 1
                exact += bool(pred) and pred[0] == p
            for i, p in enumerate(paths):
                for d, n in enumerate(p):
                    if n != "n0":
                        acts[(prob, n)] += 1
                        act_it[(prob, n)].append(i)
                if i:
                    a_prev, a_cur = set(paths[i - 1]) - {"n0"}, set(p) - {"n0"}
                    overlap[0] += wsum(a_prev & a_cur, tok, prob); overlap[1] += wsum(a_cur, tok, prob)
                    stay[0] += len(a_prev & a_cur); stay[1] += len(a_prev)
            # look-ahead vs actual, windows fully inside the problem
            cnt = defaultdict(int)
            for i, (p, pred) in enumerate(sel):
                for H in Hs:
                    if i + H > len(sel):
                        continue
                    act = set().union(*[set(x) for x in paths[i:i + H]]) - {"n0"}
                    prd = set().union(*[set(x) for x in pred[:H]]) - {"n0"} if pred else set()
                    prd = {n for n in prd if not n.startswith("v")}
                    ta, tp, ti = wsum(act, tok, prob), wsum(prd, tok, prob), wsum(act & prd, tok, prob)
                    la[H]["rec"][0] += ti; la[H]["rec"][1] += ta
                    la[H]["prec"][0] += ti; la[H]["prec"][1] += tp
                    rec = set().union(*[set(x) for x in paths[max(0, i - H):i]]) - {"n0"} if i else set()
                    la[H]["recency"][0] += wsum(act & rec, tok, prob); la[H]["recency"][1] += ta
                    la[H]["recency"][2] += wsum(rec, tok, prob)
                    budget, fr, used = tp, set(), 0
                    for n, _c in sorted(cnt.items(), key=lambda x: -x[1]):
                        if used >= budget:
                            break
                        fr.add(n); used += tok.get((prob, n), 0)
                    la[H]["freq"][0] += wsum(act & fr, tok, prob); la[H]["freq"][1] += ta; la[H]["freq"][2] += used
                for n in set(p) - {"n0"}:
                    cnt[n] += 1
            # node cache per tree
            nxt = defaultdict(list)
            for i, p in enumerate(paths):
                for n in p:
                    nxt[n].append(i)
            born_at = defaultdict(list)
            for n, b in born.items():
                born_at[b].append(n)
            for C in caps:
                for pol in ("LRU", "LFU", "lookahead", "Belady"):
                    res, last, freq, size = set(), {}, defaultdict(int), 0
                    ptr = defaultdict(int)

                    def next_use(n, i):
                        L = nxt[n]
                        while ptr[n] < len(L) and L[ptr[n]] <= i:
                            ptr[n] += 1
                        return L[ptr[n]] if ptr[n] < len(L) else 10 ** 9

                    for i, (p, pred) in enumerate(sel):
                        need = [n for n in p if n != "n0"]
                        for n in need:
                            t = tok.get((prob, n), 0)
                            cache[C][pol][1] += t
                            if n in res:
                                cache[C][pol][0] += t
                        for n in need + born_at.get(i + 1, []):
                            if n not in res:
                                res.add(n); size += tok.get((prob, n), 0)
                            last[n] = i; freq[n] += 1 if n in need else 0
                        pin = set(need)
                        if size > C:
                            if pol == "lookahead":
                                # router run ahead from the state after this iteration's backup (= what the
                                # controller knows before its next selection); unpredicted nodes evicted first
                                pu = {}
                                nxt_pred = sel[i + 1][1] if i + 1 < len(sel) else []
                                for j, pp in enumerate(nxt_pred):
                                    for n in pp:
                                        pu.setdefault(n, j)
                                key = lambda n: (-pu.get(n, 10 ** 6), last[n])           # noqa: E731
                            elif pol == "LRU":
                                key = lambda n: last[n]                                    # noqa: E731
                            elif pol == "LFU":
                                key = lambda n: (freq[n], last[n])                         # noqa: E731
                            else:
                                key = lambda n: (-next_use(n, i), last[n])                 # noqa: E731
                            cand = sorted((n for n in res if n not in pin), key=key)
                            for n in cand:
                                if size <= C:
                                    break
                                res.discard(n); size -= tok.get((prob, n), 0)
        # 1. activation statistics
        nodes = [k for k in node_tokens if k[1] != "n0"]
        T = sum(node_tokens[k] for k in nodes)
        zero = sum(node_tokens[k] for k in nodes if acts[k] == 0) / T
        mass = sorted((acts[k] * node_tokens[k] for k in nodes), reverse=True)
        M = sum(mass)
        top1 = sum(mass[:max(1, len(mass) // 100)]) / M
        top10 = sum(mass[:max(1, len(mass) // 10)]) / M
        by_lvl = defaultdict(lambda: [0, 0, 0])
        for k in nodes:
            L = min(DEPTH.get(k, 99), 10)
            by_lvl[L][0] += 1; by_lvl[L][1] += acts[k] > 0; by_lvl[L][2] += acts[k]
        gaps = []
        for k, its in act_it.items():
            gaps += [b - a_ for a_, b in zip(its, its[1:])]
        gaps.sort()
        print(f"\n=== {label} ({algo}): {len(nodes)} nodes, {sum(len(v) for v in act_it.values())} node activations, "
              f"{total_sel} iterations")
        print(f"  1. never on a later expansion path (used once): {zero:.1%} of node tokens")
        print(f"     skew: top 1% of nodes carry {top1:.1%} of activated KV, top 10% carry {top10:.1%}")
        print("     by tree level (nodes, share ever re-activated, mean activations): " + "; ".join(
            f"L{L if L < 10 else '10+'} {v[0]} {v[1] / v[0]:.0%} {v[2] / v[0]:.1f}" for L, v in sorted(by_lvl.items()) if L != 99))
        if gaps:
            print(f"     reuse distance (iterations between activations of a node) p50 {gaps[len(gaps) // 2]}, "
                  f"p90 {gaps[int(0.9 * (len(gaps) - 1))]}")
        print(f"     temporal locality: {overlap[0] / overlap[1]:.1%} of an iteration's path KV was on the previous path; "
              f"P(node active again next iteration) {stay[0] / max(1, stay[1]):.1%}")
        print(f"  2. router replay: next path predicted exactly in {exact / total_sel:.1%} of {total_sel} iterations")
        print("  3. look-ahead H iterations (byte-weighted, excl. root): router recall/precision | recency recall/precision | "
              "frequency recall (same token budget)")
        for H in Hs:
            r = la[H]
            if not r["rec"][1]:
                continue
            print(f"     H={H:2d}: router {r['rec'][0] / r['rec'][1]:5.1%} / {r['prec'][0] / max(1, r['prec'][1]):5.1%} | "
                  f"recency {r['recency'][0] / r['recency'][1]:5.1%} / {r['recency'][0] / max(1, r['recency'][2]):5.1%} | "
                  f"frequency {r['freq'][0] / r['freq'][1]:5.1%}")
        print("  4. node cache per tree, hit share of requested KV tokens (root pinned):")
        for C in caps:
            print(f"     C={C:5d} tok: " + ", ".join(f"{p} {v[0] / max(1, v[1]):5.1%}" for p, v in cache[C].items()))
        out[label] = {"algo": algo, "used_once_token_share": zero, "top1_share": top1, "top10_share": top10,
                      "router_exact": exact / total_sel,
                      "lookahead": {H: {"recall": la[H]["rec"][0] / max(1, la[H]["rec"][1]),
                                        "precision": la[H]["prec"][0] / max(1, la[H]["prec"][1]),
                                        "recency_recall": la[H]["recency"][0] / max(1, la[H]["recency"][1]),
                                        "freq_recall": la[H]["freq"][0] / max(1, la[H]["freq"][1])} for H in Hs},
                      "cache": {C: {p: v[0] / max(1, v[1]) for p, v in cache[C].items()} for C in caps}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
