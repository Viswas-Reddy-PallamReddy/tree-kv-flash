"""No-recompute placement: if an evicted KV block may never be recomputed, every block that can come back must be
kept in a memory buffer or on the SSD. How many SSD writes does that force, under three levels of knowledge?

  keep_all    no lifecycle signal: keep every evicted block until its problem ends (the cache cannot tell dead KV)
  keep_alive  death signal (subtree closed / problem ended) at eviction time: drop blocks already dead, TRIM at death
  oracle      future knowledge: keep only the tokens that actually come back (lower bound for any policy)

Memory buffer: shared, FIFO by eviction time; a block leaves the buffer or the SSD when it comes back (reloaded to the
GPU) or is released (death / problem end). When the buffer is full, its oldest block is written to the SSD.
Input: rq1_census spans.csv (exact-prefix block replay); wall time from the run's events.jsonl.
Usage: python analysis/admission_no_recompute.py runs/e6/rq1_s4h_spans.csv [--pools 18720] [--bpt 114695] [--buffers 0,0.25,1,4,16]
"""
import argparse
import csv
import heapq
import json
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs" / "e6"


def wall_of(run):
    t0, t1 = float("inf"), 0.0
    for line in open(RUNS / run / "events.jsonl"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("ev") == "gen":
            t0, t1 = min(t0, e["t_submit"]), max(t1, e["t_end"])
    return t1 - t0


def simulate(spans, mode, buf_bytes, bpt, reload_gbps):
    """spans: dicts with t_evict, tokens, back_tokens, came_back, pause_s, t_dead, t_pend. Returns SSD stats."""
    items = []
    for s in spans:
        if mode == "keep_all":
            keep_tok = s["tokens"]
        elif mode == "keep_alive":
            keep_tok = s["tokens"] if s["t_evict"] < s["t_dead"] else 0
        else:
            keep_tok = s["back_tokens"] if s["came_back"] else 0
        if not keep_tok:
            continue
        if s["came_back"]:
            t_rel, read = s["t_evict"] + s["pause_s"], True
        else:
            t_rel, read = (s["t_pend"] if mode == "keep_all" else s["t_dead"]), False
        items.append((s["t_evict"], max(t_rel, s["t_evict"]), keep_tok * bpt, read))
    items.sort()
    # events: arrivals in time order; releases from a heap
    rel = []                     # (t_rel, id)
    where = {}                   # id -> "mem" | "ssd"
    fifo = []                    # buffer ids in arrival order (lazy deletion)
    fpos = 0
    mem = ssd = peak_mem = peak_ssd = 0.0
    written = read_back = trimmed = 0.0
    resid = []
    t_written = {}
    size = {}

    def release_until(t):
        nonlocal mem, ssd, read_back, trimmed
        while rel and rel[0][0] <= t:
            tr, i = heapq.heappop(rel)
            w = where.pop(i)
            if w == "mem":
                mem -= size[i]
            else:
                ssd -= size[i]
                resid.append(tr - t_written[i])
                if items[i][3]:
                    read_back += size[i]
                else:
                    trimmed += size[i]

    for i, (te, tr, b, rd) in enumerate(items):
        release_until(te)
        size[i] = b
        heapq.heappush(rel, (tr, i))
        where[i] = "mem"
        mem += b
        fifo.append(i)
        while mem > buf_bytes:   # spill the oldest buffered block to the SSD
            j = fifo[fpos]; fpos += 1
            if where.get(j) != "mem":
                continue
            where[j] = "ssd"; mem -= size[j]; ssd += size[j]; written += size[j]; t_written[j] = te
        peak_mem, peak_ssd = max(peak_mem, mem), max(peak_ssd, ssd)
    release_until(float("inf"))
    resid.sort()
    return {"kept_GB": sum(x[2] for x in items) / 1e9, "ssd_written_GB": written / 1e9,
            "ssd_read_GB": read_back / 1e9, "written_never_read": (trimmed / written) if written else None,
            "peak_ssd_GB": peak_ssd / 1e9, "peak_mem_GB": peak_mem / 1e9,
            "ssd_residence_s_p50_p90": [resid[len(resid) // 2], resid[int(0.9 * (len(resid) - 1))]] if resid else None,
            "reload_s": read_back / (reload_gbps * 1e9)}


def no_ssd_memory(spans, mode, bpt):
    """Memory needed to hold every kept block with no SSD at all (peak of live kept bytes)."""
    ev = []
    for s in spans:
        k = (s["tokens"] if mode != "oracle" else s["back_tokens"] * s["came_back"])
        if mode == "keep_alive" and s["t_evict"] >= s["t_dead"]:
            k = 0
        if not k:
            continue
        tr = s["t_evict"] + s["pause_s"] if s["came_back"] else (s["t_pend"] if mode == "keep_all" else s["t_dead"])
        ev += [(s["t_evict"], k * bpt), (max(tr, s["t_evict"]), -k * bpt)]
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = peak = 0.0
    for _, d in ev:
        cur += d; peak = max(peak, cur)
    return peak / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spans", nargs="+")
    ap.add_argument("--pools", default=None, help="only these pool sizes (tokens)")
    ap.add_argument("--bpt", type=float, default=114695.0, help="KV bytes/token (measured)")
    ap.add_argument("--buffers", default="0,0.25,1,4,16", help="shared memory buffer, GB")
    ap.add_argument("--reload-gbps", type=float, default=1.54, help="measured paged 64 KiB QD8 read rate (E1b, Spark)")
    ap.add_argument("--out")
    a = ap.parse_args()
    pools = set(int(x) for x in a.pools.split(",")) if a.pools else None
    groups = defaultdict(list)
    for f in a.spans:
        for r in csv.DictReader(open(f)):
            p = int(r["pool_tokens"])
            if pools and p not in pools:
                continue
            groups[(r["run"], p)].append(r)
    out = []
    for (run, pool), rows in sorted(groups.items()):
        pend = defaultdict(float)
        sp = []
        for r in rows:
            s = {"t_evict": float(r["t_evict"]), "tokens": int(r["tokens"]), "back_tokens": int(r["back_tokens"] or 0),
                 "came_back": int(r["came_back"]), "pause_s": float(r["pause_s"]) if r["pause_s"] else 0.0,
                 "t_dead": float(r["t_dead"]), "problem": r["problem"]}
            pend[s["problem"]] = max(pend[s["problem"]], s["t_dead"])
            sp.append(s)
        for s in sp:
            s["t_pend"] = pend[s["problem"]]
        wall = wall_of(run)
        print(f"\n== {run} | GPU pool {pool} tokens | wall {wall / 60:.1f} min | {len(sp)} evicted spans, "
              f"{sum(s['tokens'] for s in sp) * a.bpt / 1e9:.1f} GB evicted")
        print(f"   memory to avoid the SSD entirely (peak live kept KV): "
              + ", ".join(f"{m} {no_ssd_memory(sp, m, a.bpt):.2f} GB" for m in ("keep_all", "keep_alive", "oracle")))
        print(f"   {'policy':11s} {'buf GB':>6s} {'SSD GB':>8s} {'TB/day':>7s} {'read GB':>8s} {'never read':>10s} "
              f"{'peak SSD':>8s} {'resid p50/p90 s':>16s} {'reload % wall':>13s}")
        for m in ("keep_all", "keep_alive", "oracle"):
            for bg in [float(x) for x in a.buffers.split(",")]:
                r = simulate(sp, m, bg * 1e9, a.bpt, a.reload_gbps)
                r.update(run=run, pool=pool, policy=m, buffer_GB=bg, wall_s=wall,
                         TB_per_day=r["ssd_written_GB"] / 1e3 / wall * 86400)
                out.append(r)
                nr = f"{r['written_never_read']:.0%}" if r["written_never_read"] is not None else "-"
                rs = "/".join(f"{x:.0f}" for x in r["ssd_residence_s_p50_p90"]) if r["ssd_residence_s_p50_p90"] else "-"
                print(f"   {m:11s} {bg:6.2f} {r['ssd_written_GB']:8.2f} {r['TB_per_day']:7.2f} {r['ssd_read_GB']:8.2f} "
                      f"{nr:>10s} {r['peak_ssd_GB']:8.2f} {rs:>16s} {r['reload_s'] / wall:13.2%}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
