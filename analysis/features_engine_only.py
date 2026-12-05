"""Algorithm-agnostic KV reuse: what can a cache learn from the access stream alone, the way LRU / ARC / LeCaR /
learned caches (LRB, Hawkeye) work without knowing the application?

A prefix cache sees: which cached nodes (radix-tree nodes = reasoning steps) each request's prompt reuses, which new
nodes the outputs create, and the tree structure those prefixes imply. It does NOT see visit counts, PRM scores, the
search algorithm or its selection rule. Every feature below is computable from that stream only.

  A. regime signals: what an online cache can measure in a tree's first iterations (path overlap with the previous
     request, continuation rate, LRU-vs-LFU shadow hits) -- do MCTS-like and best-first-like trees separate?
  B. predictability: P(node reused within W iterations) from agnostic features; AUC per single feature, AUC of a
     GBDT (GroupKFold by problem), the same with algorithm-aware features added (cost of being agnostic), and a model
     trained only on OTHER runs (different algorithm / difficulty: "train once, deploy anywhere")
  C. node cache per tree (same mechanics as router_lookahead_replay.py): LRU, LFU, LeCaR (adaptive LRU/LFU by regret), learned
     (out-of-fold, and other-runs-only), Belady; the router look-ahead from node_moe.json as the algorithm-aware
     reference
  D. SSD admission at eviction (memory = LRU node cache of C tokens): write-all, hits>=1, learned threshold, oracle;
     tokens written vs written-and-never-read vs needed-but-dropped (recompute, or lost if recompute is not allowed)
Usage (needs sklearn): ~/pkvenv/bin/python features_engine_only.py [--caps 512,1024,2048] [--W 8]
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
RUNS = [("W1 MCTS", "llama_3_2_3b_instruct_math500_mcts_k4"), ("hard MCTS", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard"),
        ("W1 BFS", "llama_3_2_3b_instruct_math500_bfs_k4"), ("hard BFS", "llama_3_2_3b_instruct_math500_l5_bfs_k8_hard"),
        ("W1 DFS", "llama_3_2_3b_instruct_math500_dfs_k4")]
AGN = ["depth", "ctx_tok", "tok", "hits", "idle", "age", "n_kids", "kids_hit", "n_sib", "sib_hit", "parent_idle",
       "tree_it", "tree_nodes", "win_overlap", "win_new"]
AWARE = ["N", "Q", "value"]
BIG = 10 ** 9


def load(run):
    """Per problem, the stream a prefix cache sees: request paths, node births/parents/sizes; plus N/W/value (aware)."""
    algo = json.loads((E6 / run / "config.json").read_text()).get("algo", "mcts")
    tok, depth = {}, {}
    for line in open(E6 / run / "nodes.jsonl"):
        n = json.loads(line)
        tok[(n["problem"], n["node"])] = len(n["new_ids"])
        depth[(n["problem"], n["node"])] = n["depth"]
    ev = defaultdict(list)
    for line in open(E6 / run / "events.jsonl"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("problem"):
            ev[e["problem"]].append(e)
    trees = {}
    for prob, events in ev.items():
        parent, born, paths, value = {"n0": None}, {"n0": 0}, [], {}
        NW = []                                          # per iteration: {node: (N, W)} after its backup
        cur = {}
        for e in events:
            k = e["ev"]
            if k == "select":
                if algo == "mcts":
                    p = e["path"]
                else:
                    p, n = [], e["node"]
                    while n is not None:
                        p.append(n); n = parent.get(n)
                    p = p[::-1]
                paths.append(p)
                NW.append(dict(cur))
            elif k == "gen":
                parent[e["node"]] = e["parent"]; born[e["node"]] = len(paths)
            elif k == "prm":
                value[e.get("cid")] = e.get("score") or 0.0
            elif k == "upd":
                for n, (N, W, _v) in e["nodes"].items():
                    cur[n] = (N, W)
                if NW:
                    NW[-1] = dict(cur)
        trees[prob] = {"parent": parent, "born": born, "paths": paths, "value": value, "NW": NW,
                       "tok": {n: tok.get((prob, n), 0) for n in parent}, "depth": {n: depth.get((prob, n), 0) for n in parent}}
    return algo, trees


class Tracker:
    """Online per-tree state a cache can keep: hits, last access, children, window locality."""
    def __init__(self, t):
        self.t = t
        self.kids = defaultdict(list)
        self.hits, self.last = defaultdict(int), {}
        self.alive = set()
        self.ctx = {"n0": t["tok"]["n0"]}
        self.prev_path, self.win = set(), []          # (overlap share, new share) of recent requests
        self.it = -1

    def step(self, i, born_now):
        """Apply request i (its path) and the nodes its outputs created."""
        p = self.t["paths"][i]
        a_cur = set(p) - {"n0"}
        tok = self.t["tok"]
        T = sum(tok[n] for n in a_cur) or 1
        ov = sum(tok[n] for n in a_cur & self.prev_path) / T
        new = sum(tok[n] for n in a_cur if self.hits[n] == 0) / T
        self.win = (self.win + [(ov, new)])[-8:]
        self.prev_path = a_cur
        for n in p:
            self.hits[n] += 1; self.last[n] = i
        for n in born_now:
            par = self.t["parent"][n]
            self.kids[par].append(n); self.alive.add(n); self.last.setdefault(n, i)
            self.ctx[n] = self.ctx.get(par, 0) + tok[n]
        self.it = i

    def feats(self, n, i, aware=False):
        t, par = self.t, self.t["parent"][n]
        sib = [s for s in self.kids.get(par, []) if s != n]
        k = self.kids.get(n, [])
        w = self.win or [(0.0, 1.0)]
        f = [t["depth"][n], self.ctx.get(n, 0), t["tok"][n], self.hits[n], i - self.last.get(n, i), i - t["born"][n],
             len(k), sum(self.hits[c] > 0 for c in k), len(sib), sum(self.hits[s] > 0 for s in sib),
             i - self.last.get(par, i) if par else 0, i, len(self.alive),
             sum(x[0] for x in w) / len(w), sum(x[1] for x in w) / len(w)]
        if aware:
            NW = t["NW"][i] if i < len(t["NW"]) else {}
            N, W = NW.get(n, (0, 0.0))
            v = t["value"].get(n, 0.0)
            f += [N, W / N if N else v, v]
        return f


def next_uses(t):
    nxt = defaultdict(list)
    for i, p in enumerate(t["paths"]):
        for n in p:
            nxt[n].append(i)
    return nxt


def born_at(t):
    b = defaultdict(list)
    for n, it in t["born"].items():
        if n != "n0":
            b[it].append(n)
    return b


def samples(trees, W, every=2, aware=False):
    """Rows: every `every` iterations, every live non-root node; label = reused within the next W iterations."""
    X, y, g, ever = [], [], [], []
    for prob, t in trees.items():
        nxt, bat, tr = next_uses(t), born_at(t), Tracker(t)
        for i in range(len(t["paths"])):
            tr.step(i, bat.get(i + 1, []))
            if i % every:
                continue
            for n in tr.alive:
                fut = [j for j in nxt.get(n, []) if j > i]
                X.append(tr.feats(n, i, aware)); g.append(prob)
                y.append(bool(fut) and fut[0] <= i + W); ever.append(bool(fut))
    return np.array(X, float), np.array(y, bool), np.array(g), np.array(ever, bool)


def gbdt():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)


def bauc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


def cache_sim(t, C, pol, model=None, lam=0.45):
    """Node cache per tree (as router_lookahead_replay.py): insert the request's path and the children it created; evict when over C."""
    nxt, bat, tr = next_uses(t), born_at(t), Tracker(t)
    tok = t["tok"]
    res, size, hit, req = set(), 0, 0.0, 0.0
    freq, ptr = defaultdict(int), defaultdict(int)
    wts, hist, rng = {"LRU": 0.5, "LFU": 0.5}, {}, random.Random(0)
    disc = 0.005 ** (1 / max(1, C / 60))

    def next_use(n, i):
        L = nxt[n]
        while ptr[n] < len(L) and L[ptr[n]] <= i:
            ptr[n] += 1
        return L[ptr[n]] if ptr[n] < len(L) else BIG

    for i, p in enumerate(t["paths"]):
        need = [n for n in p if n != "n0"]
        for n in need:
            req += tok[n]
            if n in res:
                hit += tok[n]
            elif pol == "LeCaR" and n in hist:          # regret: the expert that evicted n is penalised
                e, te = hist.pop(n)
                other = "LFU" if e == "LRU" else "LRU"
                wts[other] *= math.exp(lam * disc ** (i - te))
                s = wts["LRU"] + wts["LFU"]; wts = {k: v / s for k, v in wts.items()}
        tr.step(i, bat.get(i + 1, []))
        for n in need + bat.get(i + 1, []):
            if n not in res:
                res.add(n); size += tok[n]
            freq[n] += n in need
        if size <= C:
            continue
        pin = set(need)
        cand = [n for n in res if n not in pin]
        if pol == "learned":
            pr = model.predict_proba(np.array([tr.feats(n, i) for n in cand], float))[:, 1] if cand else []
            score = dict(zip(cand, pr))
            key = lambda n: (score[n], tr.last.get(n, 0))                     # noqa: E731
        elif pol == "LFU":
            key = lambda n: (freq[n], tr.last.get(n, 0))                      # noqa: E731
        elif pol == "Belady":
            key = lambda n: (-next_use(n, i), tr.last.get(n, 0))              # noqa: E731
        else:
            key = lambda n: tr.last.get(n, 0)                                 # noqa: E731
        if pol == "LeCaR":
            e = "LRU" if rng.random() < wts["LRU"] else "LFU"
            key = (lambda n: tr.last.get(n, 0)) if e == "LRU" else (lambda n: (freq[n], tr.last.get(n, 0)))
        for n in sorted(cand, key=key):
            if size <= C:
                break
            res.discard(n); size -= tok[n]
            if pol == "LeCaR":
                hist[n] = (e, i)
    return hit, req


def admit_sim(t, C, rule, model=None, thr=0.5):
    """Memory = LRU node cache of C tokens; an evicted node is written to the SSD if `rule` admits it, else dropped.
    Returns tokens written, written & read back, needed-but-dropped, needed total."""
    nxt, bat, tr = next_uses(t), born_at(t), Tracker(t)
    tok = t["tok"]
    res, ssd, size = set(), set(), 0
    wr = rd = miss = need_tok = 0.0
    for i, p in enumerate(t["paths"]):
        need = [n for n in p if n != "n0"]
        for n in need:
            need_tok += tok[n]
            if n in res:
                continue
            if n in ssd:
                rd += tok[n]; ssd.discard(n)
            elif n in tr.last:                       # seen before but neither in memory nor on the SSD
                miss += tok[n]
        tr.step(i, bat.get(i + 1, []))
        for n in need + bat.get(i + 1, []):
            if n not in res:
                res.add(n); size += tok[n]
        if size <= C:
            continue
        pin = set(need)
        cand = sorted((n for n in res if n not in pin), key=lambda n: tr.last.get(n, 0))
        ev = []
        for n in cand:
            if size <= C:
                break
            res.discard(n); size -= tok[n]; ev.append(n)
        if not ev:
            continue
        if rule == "learned":
            pr = model.predict_proba(np.array([tr.feats(n, i) for n in ev], float))[:, 1]
            keep = [n for n, q in zip(ev, pr) if q >= thr]
        elif rule == "all":
            keep = ev
        elif rule == "hits>=1":
            keep = [n for n in ev if tr.hits[n] >= 1]
        else:                                        # oracle: written only if it is needed again
            keep = [n for n in ev if any(j > i for j in nxt.get(n, []))]
        for n in keep:
            ssd.add(n); wr += tok[n]
    return wr, rd, miss, need_tok


def transfer(a):
    """Train once on the Llama-3B runs (all algorithms), then test on runs of models the cache never saw."""
    caps = [int(x) for x in a.caps.split(",")]
    tests = [tuple(x.split("=", 1)) for x in a.test.split(",")]
    ref = {}
    for f in sorted(E6.glob("node_moe*.json")):
        if f.exists():
            ref.update(json.loads(f.read_text()))
    Xs, ys, evs = [], [], []
    for lab, run in RUNS:
        _, trees = load(run)
        X, y, _, ev = samples(trees, a.W)
        Xs.append(X); ys.append(y); evs.append(ev)
    X, y, ev = np.vstack(Xs), np.concatenate(ys), np.concatenate(evs)
    m_w, m_ever = gbdt().fit(X, y), gbdt().fit(X, ev)
    print(f"trained on {len(y)} rows from the {len(RUNS)} Llama-3B runs (agnostic features only); tested on unseen models\n")
    out = {}
    for lab, run in tests:
        algo, trees = load(run)
        Xt, yt, gt, evt = samples(trees, a.W)
        # A. regime signal
        ovs = []
        for t in trees.values():
            tr, bat = Tracker(t), born_at(t)
            for i in range(min(16, len(t["paths"]))):
                tr.step(i, bat.get(i + 1, []))
            if tr.win:
                ovs.append(np.mean([x[0] for x in tr.win]))
        lab_ok = np.mean([(o > 0.38) == (algo != "mcts") for o in ovs])
        # B. AUC of the frozen model vs a model trained on this run itself (oof)
        oof = np.zeros(len(yt))
        for tr_i, te_i in GroupKFold(5).split(Xt, yt, gt):
            oof[te_i] = gbdt().fit(Xt[tr_i], yt[tr_i]).predict_proba(Xt[te_i])[:, 1]
        auc_x, auc_o = bauc(yt, m_w.predict_proba(Xt)[:, 1]), bauc(yt, oof)
        auc_e = bauc(evt, m_ever.predict_proba(Xt)[:, 1])
        print(f"== {lab} ({algo}, {len(trees)} trees): overlap first 16 requests {np.mean(ovs):.1%}; "
              f"threshold 0.38 labels {lab_ok:.0%} of trees correctly")
        print(f"   AUC reuse within {a.W}: frozen Llama-3B model {auc_x:.3f} | trained on this run {auc_o:.3f}; "
              f"AUC ever reused (frozen) {auc_e:.3f}; {yt.mean():.1%} positive")
        res = {}
        for C in caps:
            acc = defaultdict(lambda: [0.0, 0.0])
            for t in trees.values():
                for pol in ("LRU", "LFU", "learned-frozen", "Belady"):
                    h, r = cache_sim(t, C, "learned" if pol == "learned-frozen" else pol, m_w)
                    acc[pol][0] += h; acc[pol][1] += r
            res[C] = {pol: v[0] / max(1, v[1]) for pol, v in acc.items()}
            la = ref.get(lab, {}).get("cache", {}).get(str(C), {}).get("lookahead")
            print(f"   cache C={C:5d}: " + ", ".join(f"{p} {v:5.1%}" for p, v in res[C].items()) +
                  (f" | router look-ahead {la:5.1%}" if la is not None else ""))
        rows = []
        for rule, thr in [("all", 0), ("hits>=1", 0), ("learned", 0.1), ("learned", 0.2), ("learned", 0.3),
                          ("learned", 0.5), ("oracle", 0)]:
            wr = rd = miss = nd = 0.0
            for t in trees.values():
                w_, r_, m_, n_ = admit_sim(t, a.admit_cap, rule, m_ever, thr)
                wr += w_; rd += r_; miss += m_; nd += n_
            name = f"{rule} p>={thr}" if rule == "learned" else rule
            rows.append({"rule": name, "written": wr, "read": rd, "dropped_needed": miss, "needed": nd})
        base = rows[0]["written"] or 1
        print(f"   SSD admission (C={a.admit_cap}): " + "; ".join(
            f"{r['rule']} {r['written'] / base:4.0%} written, {r['dropped_needed'] / max(1, r['needed']):4.1%} lost" for r in rows))
        out[lab] = {"algo": algo, "overlap16": float(np.mean(ovs)), "regime_ok": float(lab_ok), "auc_frozen": auc_x,
                    "auc_self": auc_o, "auc_ever_frozen": auc_e, "cache": res, "admission": rows}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="512,1024,2048")
    ap.add_argument("--W", type=int, default=8, help="label: reused within W iterations")
    ap.add_argument("--admit-cap", type=int, default=1024)
    ap.add_argument("--out", default=str(E6 / "agnostic.json"))
    ap.add_argument("--sections", default="ABCD")
    ap.add_argument("--test", default=None, help="label=run_dir,...: train only on the Llama-3B runs, test on these")
    a = ap.parse_args()
    if a.test:
        return transfer(a)
    caps = [int(x) for x in a.caps.split(",")]
    ref = json.loads((E6 / "node_moe.json").read_text()) if (E6 / "node_moe.json").exists() else {}
    data = {lab: load(run) for lab, run in RUNS}
    out = {}

    # A. regime signals from each tree's first 16 requests
    if "A" in a.sections:
        print("== A. regime signals an agnostic cache can measure online (first 16 requests of each tree; mean over trees)")
        print(f"   {'run':10s} {'overlap w/ prev request':>24s} {'new-KV share':>13s} {'LRU-LFU shadow hit (C=1024)':>28s}")
        reg = {}
        for lab, (algo, trees) in data.items():
            ovs, news, d = [], [], []
            for t in trees.values():
                tr, bat = Tracker(t), born_at(t)
                for i in range(min(16, len(t["paths"]))):
                    tr.step(i, bat.get(i + 1, []))
                if tr.win:
                    ovs.append(np.mean([x[0] for x in tr.win])); news.append(np.mean([x[1] for x in tr.win]))
                t16 = {**t, "paths": t["paths"][:16]}
                h1, r1 = cache_sim(t16, 1024, "LRU"); h2, r2 = cache_sim(t16, 1024, "LFU")
                d.append((h1 - h2) / max(1, r1))
            reg[lab] = (ovs, algo)
            print(f"   {lab:10s} {np.mean(ovs):24.1%} {np.mean(news):13.1%} {np.mean(d):+28.1%}")
        allov = [(o, alg) for lab, (ovs, alg) in reg.items() for o in ovs if alg in ("mcts", "bfs")]
        best = max(((th, np.mean([(o > th) == (alg == "bfs") for o, alg in allov])) for th in np.linspace(0, 1, 101)),
                   key=lambda x: x[1])
        print(f"   one threshold on overlap (> {best[0]:.2f} = best-first-like) labels {best[1]:.1%} of MCTS/BFS trees correctly")
        out["regime_threshold"] = {"thr": best[0], "acc": best[1]}

    # B. predictability
    print(f"\n== B. P(node reused within {a.W} iterations), agnostic features only (aware = + N, Q, PRM value)")
    S = {}
    for lab, (algo, trees) in data.items():
        X, y, g, ever = samples(trees, a.W, aware=True)
        S[lab] = (X, y, g, ever)
        Xa = X[:, :len(AGN)]
        uni = {f: bauc(y, Xa[:, j]) for j, f in enumerate(AGN)}
        uni = {f: max(v, 1 - v) for f, v in uni.items()}
        oof_a, oof_w = np.zeros(len(y)), np.zeros(len(y))
        for tr_i, te_i in GroupKFold(5).split(Xa, y, g):
            oof_a[te_i] = gbdt().fit(Xa[tr_i], y[tr_i]).predict_proba(Xa[te_i])[:, 1]
            oof_w[te_i] = gbdt().fit(X[tr_i], y[tr_i]).predict_proba(X[te_i])[:, 1]
        top = sorted(uni.items(), key=lambda x: -x[1])[:6]
        print(f"   {lab:10s} {len(y):7d} rows, {y.mean():5.1%} positive | GBDT agnostic AUC {bauc(y, oof_a):.3f}, "
              f"+aware {bauc(y, oof_w):.3f} | best single features: " + ", ".join(f"{f} {v:.2f}" for f, v in top))
        out.setdefault(lab, {}).update(rows=len(y), pos=float(y.mean()), auc_agnostic=bauc(y, oof_a),
                                       auc_aware=bauc(y, oof_w), auc_single=uni)
    print("   transfer (trained only on the OTHER runs, agnostic features):")
    xfer = {}
    for lab in data:
        Xo = np.vstack([S[o][0][:, :len(AGN)] for o in data if o != lab])
        yo = np.concatenate([S[o][1] for o in data if o != lab])
        m = gbdt().fit(Xo, yo)
        xfer[lab] = m
        X, y = S[lab][0][:, :len(AGN)], S[lab][1]
        auc = bauc(y, m.predict_proba(X)[:, 1])
        print(f"     -> {lab:10s} AUC {auc:.3f}")
        out[lab]["auc_transfer"] = auc
    # admission needs P(ever reused): reuse can come long after W iterations (MCTS reuse distance p90 ~27)
    xfer_ever = {}
    for lab in data:
        Xo = np.vstack([S[o][0][:, :len(AGN)] for o in data if o != lab])
        yo = np.concatenate([S[o][3] for o in data if o != lab])
        xfer_ever[lab] = gbdt().fit(Xo, yo)
        X, ev = S[lab][0][:, :len(AGN)], S[lab][3]
        print(f"     -> {lab:10s} AUC {bauc(ev, xfer_ever[lab].predict_proba(X)[:, 1]):.3f}  (label: ever reused, for D)")

    # C. node cache
    if "C" in a.sections:
        print("\n== C. node cache per tree, hit share of requested KV tokens (root pinned)")
        print("   learned-oof: trained on other problems of the same run; learned-xfer: trained only on other runs")
        for lab, (algo, trees) in data.items():
            X, y, g, _ = S[lab]
            Xa = X[:, :len(AGN)]
            probs = sorted(trees)
            fold = {p: k % 5 for k, p in enumerate(probs)}
            models = {}
            for k in range(5):
                m = np.array([fold[p] != k for p in g])
                models[k] = gbdt().fit(Xa[m], y[m])
            res = {}
            for C in caps:
                acc = defaultdict(lambda: [0.0, 0.0])
                for p, t in trees.items():
                    for pol in ("LRU", "LFU", "LeCaR", "learned-oof", "learned-xfer", "Belady"):
                        mdl = models[fold[p]] if pol == "learned-oof" else xfer[lab] if pol == "learned-xfer" else None
                        h, r = cache_sim(t, C, "learned" if mdl is not None else pol, mdl)
                        acc[pol][0] += h; acc[pol][1] += r
                res[C] = {pol: v[0] / max(1, v[1]) for pol, v in acc.items()}
                la = ref.get(lab, {}).get("cache", {}).get(str(C), {}).get("lookahead")
                print(f"   {lab:10s} C={C:5d}: " + ", ".join(f"{pol} {v:5.1%}" for pol, v in res[C].items()) +
                      (f" | router look-ahead (algorithm-aware) {la:5.1%}" if la is not None else ""))
            out[lab]["cache"] = res

    # D. SSD admission
    C = a.admit_cap
    print(f"\n== D. SSD admission at eviction (memory: LRU node cache, C={C} tokens per tree); learned = other-runs model of P(ever reused)")
    print(f"   {'run':10s} {'rule':16s} {'written':>9s} {'never read':>10s} {'needed but dropped':>19s}  (tokens; share of needed)")
    for lab, (algo, trees) in data.items():
        rows = []
        for rule, thr in [("all", 0), ("hits>=1", 0), ("learned", 0.1), ("learned", 0.2), ("learned", 0.3),
                          ("learned", 0.5), ("oracle", 0)]:
            wr = rd = miss = nd = 0.0
            for t in trees.values():
                w_, r_, m_, n_ = admit_sim(t, C, rule, xfer_ever[lab], thr)
                wr += w_; rd += r_; miss += m_; nd += n_
            name = f"{rule} p>={thr}" if rule == "learned" else rule
            rows.append({"rule": name, "written": wr, "read": rd, "dropped_needed": miss, "needed": nd})
            print(f"   {lab:10s} {name:16s} {wr:9.0f} {1 - rd / wr if wr else 0:10.0%} {miss:9.0f} ({miss / nd:5.1%})")
        out[lab]["admission"] = rows
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
