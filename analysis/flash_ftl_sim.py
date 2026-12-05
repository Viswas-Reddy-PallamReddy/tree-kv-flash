"""Lifetime-grouped placement of branch KV on flash: does writing KV with similar predicted lifetime into the same
erase blocks cut write amplification (WAF)? Trace-driven flash (FTL) simulation; NOT a real drive.

1. SSD write stream: replayed evicted spans (rq1_census spans.csv) pass a shared FIFO memory buffer (as admission_buffer_sim.py);
   what the buffer spills is written to the SSD at spill time and invalidated when it comes back (read, freed) or its
   subtree dies (TRIM). Write policies: keep_alive (write every span still alive) and blind_drop (blind P(ever reused)
   >= 0.1, model trained on the other model's runs).
2. FTL: 1 MiB chunks, 64 MiB erase blocks, region sized so the PEAK live KV fills util = 50/80/90 % of it; append-only
   open block per stream; greedy GC (fewest valid chunks) when free blocks fall to the reserve; valid chunks copied to
   a separate GC stream. WAF = (host chunks + GC-copied chunks) / host chunks.
3. Placement (stream per write):
     1 stream          today's default: everything mixed
     pred K=4          4 streams by PREDICTED remaining lifetime (median of a quantile GBDT on agnostic features +
                       time already survived in memory + span size), edges = training-set quartiles
     pred K=4 + unc    + a 5th stream for writes whose predicted 10-90% interval is wide (top 30% on training)
     probation 60 s    pred K=4 + unc, but uncertain writes wait 60 s in memory first; if they die / return in that
                       time they are never written (host writes saved; extra memory reported)
     bandit (UCB1)     per 5-minute window picks K in {1,2,4,8} x uncertain-stream {off,on}; reward = -GC copies per
                       host chunk in the window
     oracle K=4        4 streams by the TRUE remaining lifetime (same edges)
   Lifetime models are trained only on the OTHER model's runs (MCTS + best-first).
Usage (from analysis/): ~/pkvenv/bin/python flash_ftl_sim.py [--buffer-gb 1] [--utils 0.5,0.8,0.9]
"""
import argparse
import heapq
import json
import math
import pickle
from collections import defaultdict, deque

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from admission_pareto import load_spans
from admission_buffer_sim import E6, score_spans
from rl_cost_regimes import span_feats

CHUNK = 1 << 20
BLOCK_CHUNKS = 64
RUNS = {
    "L3B MCTS": ("llama_3_2_3b_instruct_math500_l5_mcts_k8_hard", "rq1_s4h_spans.csv", 18720, 114695),
    "L3B BFS": ("llama_3_2_3b_instruct_math500_l5_bfs_k8_hard", "rq1_w1b_bfs_k8_hard_spans.csv", 16384, 114695),
    "Llama-8B MCTS": ("meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard", "rq1_llama8b_spans.csv", 16384, 131072),
    "Llama-8B BFS": ("meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard", "rq1_llama8b_spans.csv", 16384, 131072),
}
TESTS = {"L3B MCTS": ["Llama-8B MCTS", "Llama-8B BFS"], "Llama-8B MCTS": ["L3B MCTS", "L3B BFS"]}


def prepare(lab, blind):
    run, csvf, pool, bpt = RUNS[lab]
    spans = load_spans(csvf, run, pool)
    for s in spans:
        s["te"] = s["t_evict"]
    F = span_feats(run, spans)
    p = blind.predict_proba(F)[:, 1]
    return spans, F, p, bpt


def ssd_writes(spans, keep, bpt, buf_bytes):
    """FIFO memory buffer; returns SSD writes [(t_write, t_inv, bytes, span_idx)]."""
    items = []
    for k, s in enumerate(spans):
        if not keep[k]:
            continue
        t_rel = s["t_evict"] + s["pause_s"] if s["came_back"] else s["t_dead"]
        items.append((s["t_evict"], max(t_rel, s["t_evict"]), s["tokens"] * bpt, k))
    items.sort()
    rel, where, fifo, fpos, mem, out = [], {}, [], 0, 0.0, []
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
    return out


def write_feats(writes, spans, F, p):
    X, y = [], []
    for tw, ti, b, k in writes:
        X.append(list(F[k]) + [p[k], math.log(b), math.log1p(tw - spans[k]["t_evict"])])
        y.append(math.log1p(ti - tw))
    return np.array(X, float), np.array(y, float)


class FTL:
    def __init__(self, cap_bytes, nstreams):
        self.nb = max(nstreams + 12, int(cap_bytes // (CHUNK * BLOCK_CHUNKS)))
        self.free = deque(range(self.nb))
        self.state = [0] * self.nb                 # 0 free, 1 open, 2 closed
        self.valid = [0] * self.nb
        self.entries = [dict() for _ in range(self.nb)]
        self.open = {}                             # stream -> [block, used chunks]
        self.loc = defaultdict(dict)               # span -> {block: chunks}
        self.reserve = nstreams + 3
        self.host = self.copied = 0
        self.full = False

    def _new_block(self, st):
        if len(self.free) <= self.reserve and st != "gc":
            self.gc()
        if not self.free:
            self.full = True
            return None
        b = self.free.popleft()
        self.state[b] = 1
        self.open[st] = [b, 0]
        return b

    def _append(self, sid, n, st):
        while n > 0:
            ob = self.open.get(st)
            if ob is None or ob[1] >= BLOCK_CHUNKS:
                if ob is not None:
                    self.state[ob[0]] = 2
                if self._new_block(st) is None:
                    return
                ob = self.open[st]
            take = min(n, BLOCK_CHUNKS - ob[1])
            b = ob[0]
            ob[1] += take; n -= take
            self.valid[b] += take
            self.entries[b][sid] = self.entries[b].get(sid, 0) + take
            self.loc[sid][b] = self.loc[sid].get(b, 0) + take

    def write(self, sid, nbytes, st):
        n = max(1, math.ceil(nbytes / CHUNK))
        self.host += n
        self._append(sid, n, st)

    def invalidate(self, sid):
        for b, c in self.loc.pop(sid, {}).items():
            self.valid[b] -= c
            self.entries[b].pop(sid, None)

    def gc(self):
        while len(self.free) <= self.reserve:
            cand = [b for b in range(self.nb) if self.state[b] == 2]
            if not cand:
                return
            v = min(cand, key=lambda b: self.valid[b])
            if self.valid[v] >= BLOCK_CHUNKS:
                self.full = True
                return
            moved = list(self.entries[v].items())
            self.entries[v] = {}
            self.valid[v] = 0
            self.state[v] = 0
            for sid, c in moved:
                self.loc[sid].pop(v, None)
                self.copied += c
                self._append(sid, c, "gc")
            self.free.append(v)


def run_ftl(writes, assign, cap_bytes, nstreams, window=None, bandit=None):
    """writes: [(t_write, t_inv, bytes, idx)]; assign(widx) -> stream. Returns WAF stats."""
    ftl = FTL(cap_bytes, nstreams)
    ev = []
    for w, (tw, ti, b, k) in enumerate(writes):
        ev.append((tw, 1, w))
        ev.append((ti, 0, w))
    ev.sort()
    cur_win, h0, c0 = None, 0, 0
    for t, kind, w in ev:
        if bandit is not None:
            win = int(t // window)
            if win != cur_win:
                if cur_win is not None:
                    dh, dc = ftl.host - h0, ftl.copied - c0
                    bandit.reward(-(dc / dh) if dh else 0.0)
                bandit.choose()
                cur_win, h0, c0 = win, ftl.host, ftl.copied
        if kind == 1:
            ftl.write(w, writes[w][2], assign(w))
        else:
            ftl.invalidate(w)
    return {"host_GB": ftl.host * CHUNK / 1e9, "gc_GB": ftl.copied * CHUNK / 1e9,
            "WAF": (ftl.host + ftl.copied) / max(1, ftl.host), "blocks": ftl.nb, "full": ftl.full}


class UCB:
    def __init__(self, arms):
        self.arms, self.n, self.s, self.t, self.cur = arms, [0] * len(arms), [0.0] * len(arms), 0, 0

    def choose(self):
        self.t += 1
        for i, c in enumerate(self.n):
            if c == 0:
                self.cur = i
                return
        self.cur = max(range(len(self.arms)),
                       key=lambda i: self.s[i] / self.n[i] + 0.5 * math.sqrt(2 * math.log(self.t) / self.n[i]))

    def reward(self, r):
        self.n[self.cur] += 1
        self.s[self.cur] += r


def peak_live(writes):
    ev = sorted([(tw, b) for tw, ti, b, k in writes] + [(ti, -b) for tw, ti, b, k in writes], key=lambda x: (x[0], x[1]))
    cur = pk = 0.0
    for _, d in ev:
        cur += d; pk = max(pk, cur)
    return pk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer-gb", type=float, default=1.0)
    ap.add_argument("--utils", default="0.5,0.8,0.9")
    ap.add_argument("--probation-s", type=float, default=60.0)
    ap.add_argument("--out", default=str(E6 / "ftl_sim.json"))
    a = ap.parse_args()
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    m_l3b, m_new = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    # blind P(ever reused) for each run, from a model that never saw that model family
    blind_for = {"L3B MCTS": m_new, "L3B BFS": m_new, "Llama-8B MCTS": m_l3b, "Llama-8B BFS": m_l3b}
    data = {lab: prepare(lab, blind_for[lab]) for lab in RUNS}
    print("features ready:", {k: len(v[0]) for k, v in data.items()})
    out = []
    for policy in ("keep_alive", "blind_drop"):
        W = {}
        for lab, (spans, F, p, bpt) in data.items():
            alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
            keep = alive & (p >= 0.1) if policy == "blind_drop" else alive
            W[lab] = ssd_writes(spans, keep, bpt, a.buffer_gb * 1e9)
        for test, train_labs in TESTS.items():
            spans, F, p, bpt = data[test]
            Xtr, ytr = zip(*[write_feats(W[l], *[data[l][i] for i in (0, 1, 2)]) for l in train_labs])
            Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
            q = {a_: HistGradientBoostingRegressor(loss="quantile", quantile=a_, max_iter=200, random_state=0).fit(Xtr, ytr)
                 for a_ in (0.1, 0.5, 0.9)}
            writes = W[test]
            X, y = write_feats(writes, spans, F, p)
            pr = {a_: m.predict(X) for a_, m in q.items()}
            width = pr[0.9] - pr[0.1]
            wtr = q[0.9].predict(Xtr) - q[0.1].predict(Xtr)
            unc_cut = np.quantile(wtr, 0.7)
            edges = {K: np.quantile(ytr, np.linspace(0, 1, K + 1)[1:-1]) for K in (2, 4, 8)}
            cover = float(np.mean((y >= pr[0.1]) & (y <= pr[0.9])))
            rank = float(np.corrcoef(np.argsort(np.argsort(pr[0.5])), np.argsort(np.argsort(y)))[0, 1])
            unc = width > unc_cut
            # probation: uncertain writes wait in memory; those invalidated within the wait are never written
            pw, extra = [], []
            for (tw, ti, b, k), u in zip(writes, unc):
                if u:
                    if ti <= tw + a.probation_s:
                        extra.append((tw, ti, b)); continue
                    extra.append((tw, tw + a.probation_s, b))
                    pw.append((tw + a.probation_s, ti, b, k))
                else:
                    pw.append((tw, ti, b, k))
            pidx = {id(w): i for i, w in enumerate(writes)}
            ev = sorted([(t0, b) for t0, t1, b in extra] + [(t1, -b) for t0, t1, b in extra], key=lambda x: (x[0], x[1]))
            cur = pk_extra = 0.0
            for _, d in ev:
                cur += d; pk_extra = max(pk_extra, cur)
            Xp, _ = write_feats(pw, spans, F, p)
            pmed_p = q[0.5].predict(Xp)
            unc_p = (q[0.9].predict(Xp) - q[0.1].predict(Xp)) > unc_cut
            pl = peak_live(writes)
            print(f"\n== {test} | write policy {policy} | buffer {a.buffer_gb:g} GB | {len(writes)} SSD writes, "
                  f"{sum(w[2] for w in writes) / 1e9:.1f} GB host, peak live {pl / 1e9:.1f} GB | lifetime model "
                  f"(trained on {', '.join(train_labs)}): rank corr {rank:.2f}, 10-90% coverage {cover:.0%}")
            for u in [float(x) for x in a.utils.split(",")]:
                cap = pl / u
                bins = lambda v, K: int(np.searchsorted(edges[K], v))           # noqa: E731
                res = {
                    "1 stream": run_ftl(writes, lambda w: 0, cap, 1),
                    "pred K=4": run_ftl(writes, lambda w: bins(pr[0.5][w], 4), cap, 4),
                    "pred K=4 + unc": run_ftl(writes, lambda w: 4 if unc[w] else bins(pr[0.5][w], 4), cap, 5),
                    "probation 60 s": run_ftl(pw, lambda w: 4 if unc_p[w] else bins(pmed_p[w], 4), cap, 5),
                    "oracle K=4": run_ftl(writes, lambda w: bins(y[w], 4), cap, 4),
                    "oracle K=8": run_ftl(writes, lambda w: bins(y[w], 8), cap, 8),
                }
                arms = [(K, uo) for K in (1, 2, 4, 8) for uo in (False, True)]
                ucb = UCB(arms)

                def assign_b(w, ucb=ucb):
                    K, uo = ucb.arms[ucb.cur]
                    if uo and unc[w]:
                        return 99
                    return 0 if K == 1 else bins(pr[0.5][w], K)
                res["bandit (UCB1)"] = run_ftl(writes, assign_b, cap, 10, window=300.0, bandit=ucb)
                best_arm = max(range(len(arms)), key=lambda i: ucb.s[i] / max(1, ucb.n[i]) if ucb.n[i] else -9)
                print(f"   util {u:.0%} (region {cap / 1e9:.1f} GB):")
                for name, r in res.items():
                    life = 6000 / ((r["host_GB"] / 40) * r["WAF"] * 365) if r["host_GB"] > 0 else float("inf")
                    note = f"  [+{pk_extra / 1e9:.2f} GB memory]" if name.startswith("probation") else ""
                    note += f"  [most-rewarded arm K={arms[best_arm][0]}, unc={arms[best_arm][1]}]" if name.startswith("bandit") else ""
                    print(f"     {name:16s} host {r['host_GB']:7.2f} GB  GC copies {r['gc_GB']:7.2f} GB  WAF {r['WAF']:5.2f}  "
                          f"drive life* {life:6.1f} yr{'  (REGION FULL)' if r['full'] else ''}{note}")
                    out.append({"test": test, "write_policy": policy, "util": u, "placement": name, **r,
                                "life_yr": life, "probation_extra_mem_GB": pk_extra / 1e9 if name.startswith("probation") else None,
                                "lifetime_rank_corr": rank, "lifetime_cover": cover})
    (E6 / "ftl_sim.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {E6 / 'ftl_sim.json'}\n* workbook defaults (4 TB, 1,500 P/E, 1,000 problems/day) with the SIMULATED WAF")


if __name__ == "__main__":
    main()
