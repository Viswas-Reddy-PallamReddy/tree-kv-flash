"""Reuse-aware KV REDUCTION for branching inference (laptop replay): drop / compress / keep each evicted span by the
algorithm-agnostic model's P(ever reused), then place what is kept in a shared memory buffer that spills to the SSD.

Input: rq1_census spans.csv (exact-prefix block replay of a run at one GPU pool size; each row = one evicted span with
its creator node, eviction time, whether and when it came back, and when its subtree died). Every span gets the
creator node's agnostic features (features_engine_only.py Tracker) at the search iteration current at its eviction time, scored by
a model trained ONLY on other models' runs (no algorithm or model knowledge of the test run).

Policies (recompute is not used for kept spans; a dropped span that comes back must be recomputed):
  keep_alive       keep every span still alive at eviction, full size (death signal = subtree closed / problem end)
  drop p<th        keep_alive minus spans with P(ever reused) < th
  drop+cmp r       drop p<th, and spans with p < 0.5 are stored compressed by r (r=2: FP8, r=4: 4-bit; ASSUMED ratios,
                   accuracy effect of reusing compressed KV NOT measured here)
  cmp-all r        keep_alive with every span compressed by r (uniform, KVTC-style)
  oracle           keep only the tokens that come back (lower bound)
Memory buffer: shared, FIFO by eviction time; a span leaves when it comes back or dies; overflow spills the oldest to
the SSD. Reported: kept GB, memory to avoid the SSD entirely (peak live kept bytes), SSD GB written, TB/day,
written-never-read share, tokens that came back but were dropped (recompute; seconds at the measured Llama-3B rate).
Usage: ~/pkvenv/bin/python admission_buffer_sim.py [--buffers 0.5,1,4] [--out ../runs/e6/reduce_sim.json]
"""
import argparse
import bisect
import csv
import heapq
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from features_engine_only import AGN, RUNS as L3B_RUNS, Tracker, born_at, gbdt, load, samples
from admission_no_recompute import wall_of

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
NEW_RUNS = [("gemma-E4B MCTS", "gemma_4_e4b_it_math500_l5_mcts_k8_hard"),
            ("gemma-E4B BFS", "gemma_4_e4b_it_math500_l5_bfs_k8_hard"),
            ("Llama-8B MCTS", "meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard"),
            ("Llama-8B BFS", "meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard")]
# test set: (label, run, spans csv, pool tokens, KV bytes/token and its provenance)
TESTS = [("L3B hard MCTS", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard", "rq1_s4h_spans.csv", 18720, 114695, "measured"),
         ("L3B hard BFS", "llama_3_2_3b_instruct_math500_l5_bfs_k8_hard", "rq1_w1b_bfs_k8_hard_spans.csv", 16384, 114695, "measured"),
         ("gemma-E4B MCTS", "gemma_4_e4b_it_math500_l5_mcts_k8_hard", "rq1_gemma_e4b_spans.csv", 96768, 22184, "measured"),
         ("gemma-E4B BFS", "gemma_4_e4b_it_math500_l5_bfs_k8_hard", "rq1_gemma_e4b_spans.csv", 96768, 22184, "measured"),
         ("Llama-8B MCTS", "meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard", "rq1_llama8b_spans.csv", 16384, 131072, "config"),
         ("Llama-8B BFS", "meta_llama_3_1_8b_instruct_math500_l5_bfs_k8_hard", "rq1_llama8b_spans.csv", 16384, 131072, "config")]
RC_US_PER_TOK = 18.2      # measured recompute, Llama-3.2-3B on the Spark (E1b, K=4); other models not measured


def train(runs):
    Xs, ev = [], []
    for _, run in runs:
        _, trees = load(run)
        X, _, _, e = samples(trees, 8)
        Xs.append(X); ev.append(e)
    return gbdt().fit(np.vstack(Xs), np.concatenate(ev))


def select_times(run):
    st = defaultdict(list)
    for line in open(E6 / run / "events.jsonl"):
        if '"ev": "select"' in line:
            e = json.loads(line)
            st[e["problem"]].append(e["t"])
    return st


def score_spans(run, spans, model):
    """P(ever reused) of each span's creator node at the iteration current at its eviction time."""
    _, trees = load(run)
    st = select_times(run)
    byp = defaultdict(list)
    for k, s in enumerate(spans):
        byp[s["problem"]].append(k)
    p = np.zeros(len(spans))
    for prob, ks in byp.items():
        t = trees.get(prob)
        if t is None:
            continue
        times = st[prob]
        it_of = {k: max(0, bisect.bisect_right(times, spans[k]["t_evict"]) - 1) for k in ks}
        ks.sort(key=lambda k: it_of[k])
        tr, bat = Tracker(t), born_at(t)
        done, feats = -1, []
        for k in ks:
            i = min(it_of[k], len(t["paths"]) - 1)
            while done < i:
                done += 1
                tr.step(done, bat.get(done + 1, []))
            n = spans[k]["node"] if spans[k]["node"] in t["parent"] else "n0"
            feats.append(tr.feats(n, i))
        if feats:
            p[ks] = model.predict_proba(np.array(feats, float))[:, 1]
    return p


def simulate(spans, keep, size_f, buf_bytes, bpt):
    """keep[k]: tokens kept for span k; size_f[k]: stored bytes per token factor (1 = full, 1/r = compressed)."""
    items = []
    for s, kt, f in zip(spans, keep, size_f):
        if not kt:
            continue
        if s["came_back"]:
            tr, rd = s["t_evict"] + s["pause_s"], True
        else:
            tr, rd = s["t_dead"], False
        items.append((s["t_evict"], max(tr, s["t_evict"]), kt * bpt * f, rd))
    items.sort()
    rel, where, size, fifo, fpos = [], {}, {}, [], 0
    mem = ssd = peak_mem = peak_ssd = written = read_back = trimmed = 0.0

    def release_until(t):
        nonlocal mem, ssd, read_back, trimmed
        while rel and rel[0][0] <= t:
            _, i = heapq.heappop(rel)
            w = where.pop(i)
            if w == "mem":
                mem -= size[i]
            else:
                ssd -= size[i]
                if items[i][3]:
                    read_back += size[i]
                else:
                    trimmed += size[i]
    for i, (te, tr, b, rd) in enumerate(items):
        release_until(te)
        size[i] = b; heapq.heappush(rel, (tr, i)); where[i] = "mem"; mem += b; fifo.append(i)
        while mem > buf_bytes:
            j = fifo[fpos]; fpos += 1
            if where.get(j) != "mem":
                continue
            where[j] = "ssd"; mem -= size[j]; ssd += size[j]; written += size[j]
        peak_mem, peak_ssd = max(peak_mem, mem), max(peak_ssd, ssd)
    release_until(float("inf"))
    # memory to avoid the SSD entirely = peak of live kept bytes
    ev = sorted([(x[0], x[2]) for x in items] + [(x[1], -x[2]) for x in items], key=lambda z: (z[0], z[1]))
    cur = peak_live = 0.0
    for _, d in ev:
        cur += d; peak_live = max(peak_live, cur)
    return {"kept_GB": sum(x[2] for x in items) / 1e9, "no_ssd_mem_GB": peak_live / 1e9, "ssd_GB": written / 1e9,
            "never_read": trimmed / written if written else None, "peak_ssd_GB": peak_ssd / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffers", default="0.5,1,4")
    ap.add_argument("--th", default="0.05,0.1,0.2")
    ap.add_argument("--out", default=str(E6 / "reduce_sim.json"))
    a = ap.parse_args()
    bufs = [float(x) for x in a.buffers.split(",")]
    ths = [float(x) for x in a.th.split(",")]
    print("training P(ever reused) models: Llama-3B runs -> tests on other models; other models -> tests on Llama-3B")
    m_from_l3b, m_from_new = train(L3B_RUNS), train(NEW_RUNS)
    out = []
    for lab, run, csvf, pool, bpt, prov in TESTS:
        f = E6 / csvf
        if not f.exists():
            print(f"\n== {lab}: {csvf} missing, skipped"); continue
        spans = []
        for r in csv.DictReader(open(f)):
            if r["run"] != run or int(r["pool_tokens"]) != pool:
                continue
            spans.append({"problem": r["problem"], "node": r["node"], "t_evict": float(r["t_evict"]),
                          "tokens": int(r["tokens"]), "came_back": int(r["came_back"]),
                          "back_tokens": int(r["back_tokens"] or 0), "pause_s": float(r["pause_s"] or 0),
                          "t_dead": float(r["t_dead"])})
        if not spans:
            print(f"\n== {lab}: no spans at pool {pool}, skipped"); continue
        model = m_from_new if lab.startswith("L3B") else m_from_l3b
        p = score_spans(run, spans, model)
        wall = wall_of(run)
        back = np.array([s["back_tokens"] * s["came_back"] for s in spans], float)
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        tok = np.array([s["tokens"] for s in spans], float)
        ev_gb = tok.sum() * bpt / 1e9
        print(f"\n== {lab} | pool {pool} tok ({pool * bpt / 2**30:.1f} GiB) | KV {bpt} B/tok ({prov}) | wall {wall / 60:.0f} min "
              f"| {len(spans)} evicted spans, {ev_gb:.1f} GB evicted, {back.sum() * bpt / 1e9:.1f} GB came back")
        pol = {"keep_alive": (np.where(alive, tok, 0), np.ones(len(spans)))}
        for th in ths:
            k = np.where(alive & (p >= th), tok, 0)
            pol[f"drop p<{th}"] = (k, np.ones(len(spans)))
        th0 = ths[1]
        for r in (2, 4):
            k = np.where(alive & (p >= th0), tok, 0)
            pol[f"drop p<{th0} + cmp x{r}"] = (k, np.where(p < 0.5, 1 / r, 1.0))
            pol[f"cmp-all x{r}"] = (np.where(alive, tok, 0), np.full(len(spans), 1 / r))
        pol["oracle"] = (back, np.ones(len(spans)))
        print(f"   {'policy':22s} {'kept GB':>8s} {'mem, no SSD':>11s} " +
              " ".join(f"{'SSD@' + str(b) + 'GB':>9s} {'TB/day':>6s}" for b in bufs) +
              f" {'never read':>10s} {'lost (recompute)':>17s}")
        for name, (keep, sf) in pol.items():
            lost = float(np.sum(back[keep == 0])) if name != "oracle" else 0.0
            row = {"test": lab, "policy": name, "pool": pool, "bpt": bpt, "bpt_prov": prov, "wall_s": wall,
                   "lost_tokens": lost, "lost_share": lost / back.sum() if back.sum() else 0,
                   "recompute_s_at_L3B_rate": lost * RC_US_PER_TOK / 1e6}
            cells = []
            for b in bufs:
                r = simulate(spans, keep, sf, b * 1e9, bpt)
                row.setdefault("kept_GB", r["kept_GB"]); row.setdefault("no_ssd_mem_GB", r["no_ssd_mem_GB"])
                tbd = r["ssd_GB"] / 1e3 / wall * 86400
                row[f"ssd_GB@{b}"] = r["ssd_GB"]; row[f"TBday@{b}"] = tbd; row[f"never_read@{b}"] = r["never_read"]
                cells.append(f"{r['ssd_GB']:9.2f} {tbd:6.2f}")
            nr = row.get(f"never_read@{bufs[1]}")
            print(f"   {name:22s} {row['kept_GB']:8.2f} {row['no_ssd_mem_GB']:11.2f} " + " ".join(cells) +
                  f" {(f'{nr:.0%}' if nr is not None else '-'):>10s} {row['lost_share']:9.1%} ({row['recompute_s_at_L3B_rate']:5.1f} s)")
            out.append(row)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
