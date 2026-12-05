"""[chain-logging copy: also writes runs/e6/chains_<run>_<pool>.json = per request, the span ids (sid = row order
in spans.csv) of its returning blocks in PREFIX order -- for prefix-validity analysis. Window-aware copy of census_prefix_replay.py: spans also carry back_w512 / back_w1024 = returning tokens that lay within
512 / 1024 tokens of the resume point (the only ones whose sliding-window KV is needed again), and node_end_tokens]
RQ1 (laptop): exact-prefix KV census of tree-search runs (e6_tree_search.py) -- does evicted KV ever come back?

Rebuilds every request's KV as a chain of 16-token block hashes from nodes.jsonl (exact token ids), then replays the
run's own request timeline through an LRU block pool of each --pools size:
  submit  the prompt's full blocks are needed; vLLM reuses only the longest resident PREFIX, so everything after the
          first missing block is recomputed. A missing block that had been evicted earlier is RE-MATERIALISED
          (paused-alive KV that came back); one never seen before is cold.
  end     the request's newly completed blocks are written into the pool; its blocks are unpinned.
  evict   least recently used unpinned block. If every resident block is pinned the pool overflows (vLLM would
          preempt); counted, not modelled.
Per pool it reports (the problem statement's falsifiers):
  F1  re-materialised share of evicted bytes
  F2  share of re-materialised tokens that come back in spans >= 256 tokens
  F3  their recompute time as a share of wall time (prefill rate from --prefill-tok-s or an E1 json, labelled)
  F4  pause (evict -> return) distribution in seconds and in logical requests, vs --tstar thresholds
  Pi  pressure ratio = peak live tree KV (blocks of not-yet-closed nodes of running problems) / pool
and writes spans.csv: one row per (creator node, eviction batch) with the controller's state at eviction time
(N, W, PRM value, Q, closed, value rank among open nodes, idle age, hit count) and whether it came back -- the RQ3
signal dataset and RQ2's admission input.
Validation: at an unbounded pool the replayed prefix hits must match the sum of vLLM cached_tokens (printed).

Usage: python census_prefix_replay.py runs/e6/<run> [...] --pools 8192,16384,32768,65536 --bpt 114688
       [--prefill-tok-s 4000 | --e1 runs/e1/<model>_<host>.json] [--tstar 60,360,1800] [--out rq1.json]
       [--classes]   also print the beam (E3) and DeepConf (E2) class rows from the existing runs/ results
"""
import argparse
import csv
import json
import statistics as st
from collections import OrderedDict, defaultdict
from pathlib import Path

BS = 16
ROOT = Path(__file__).resolve().parent.parent


def rows(p):
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def load(run):
    run = Path(run)
    ev = list(rows(run / "events.jsonl"))
    nodes = {}
    for r in rows(run / "nodes.jsonl"):
        nodes[(r["problem"], r["node"])] = r
    # Memory-light: per node keep only the block hashes it CREATED, the hash of its last full block, the leftover
    # (<16) ids, and its block count; a request's full chain is rebuilt through parent pointers when needed.
    own, last, tail, nblk, owner = {}, {}, {}, {}, {}

    def build(key):
        if key in own:
            return
        r = nodes[key]
        par = (key[0], r["parent"]) if r["parent"] else None
        if par:
            build(par)
        ids = (tail[par] if par else []) + r["new_ids"]
        prev = last.get(par) if par else None
        start = nblk.get(par, 0) if par else 0
        hs = []
        for j in range(len(ids) // BS):
            prev = hash((prev, tuple(ids[j * BS:(j + 1) * BS])))
            hs.append(prev)
            owner.setdefault(prev, (key[0], key[1], start + j))
        own[key], last[key], tail[key] = hs, prev, ids[(len(ids) // BS) * BS:]
        nblk[key] = start + len(hs)
        nodes[key]["new_ids"] = None                       # drop the id list once hashed

    import sys
    sys.setrecursionlimit(100000)
    for k in list(nodes):
        build(k)
    tail.clear()
    return ev, nodes, own, owner


class Chains:
    """hashes[key] -> the node's full block-hash chain (ancestors' blocks + its own), rebuilt on demand."""

    def __init__(self, nodes, own):
        self.nodes, self.own = nodes, own

    def get(self, key, default=None):
        if key not in self.own:
            return default if default is not None else []
        out, k = [], key
        parts = []
        while k is not None and k in self.own:
            parts.append(self.own[k])
            par = self.nodes[k]["parent"]
            k = (k[0], par) if par else None
        for p in reversed(parts):
            out.extend(p)
        return out


def timeline(ev):
    tl = []
    for e in ev:
        k = e["ev"]
        if k == "gen":
            tl.append((e["t_submit"], 2, "submit", e))
            tl.append((e["t_end"], 0, "end", e))
        elif k in ("upd", "close", "problem_start", "problem_end"):
            tl.append((e["t"], 1, k, e))
    tl.sort(key=lambda x: (x[0], x[1]))
    return tl


def replay(run_name, ev, nodes, hashes, owner, pool_tokens, bpt, prefill_tok_s, tstars):
    cap = None if pool_tokens <= 0 else pool_tokens // BS
    res = OrderedDict()                                # block -> None, LRU order (first = least recent)
    pins = defaultdict(int)
    last_use, hits_of, evicted_at = {}, defaultdict(int), {}
    state = defaultdict(lambda: [0, 0.0, None, False])  # (problem, node) -> [N, W, value, closed]
    value = {}
    for e in ev:
        if e["ev"] == "prm":
            value[(e["problem"], e["cid"])] = e["score"]
    pnodes = defaultdict(set)                          # problem -> node keys (keeps the rank feature per problem)
    for k, v in value.items():
        state[k][2] = v
        pnodes[k[0]].add(k)
    running = set()
    close_t, pend_t = {}, {}                           # node subtree-closure time; problem end time
    live = defaultdict(set)                            # problem -> blocks of not-closed nodes
    peak_live, overflow, seq = 0, 0, 0
    evicted_tok = cold_tok = hit_tok = recomp_tok = remat_tok = 0
    remat_spans, pauses_s, pauses_seq = [], [], []
    spans = {}                                         # (creator key, batch seq) -> span row
    chains = []                                        # per request: [problem, [sid, ...]] in prefix order
    block_span = {}                                    # evicted block -> span key
    wall0, wall1 = None, None

    def evict_one(now, cause_seq):
        nonlocal overflow, evicted_tok
        for b in res:
            if pins[b] == 0:
                del res[b]
                evicted_at[b] = (now, cause_seq)
                evicted_tok += BS
                p, nid, idx = owner[b]
                key = (p, nid, cause_seq)
                s = spans.get(key)
                if s is None:
                    N, W, val, closed = state[(p, nid)]
                    open_vals = sorted((state[kk][2] or 0.0 for kk in pnodes[p] if not state[kk][3]), reverse=True)
                    rank = (open_vals.index(val) + 1) if (val is not None and val in open_vals) else None
                    s = spans[key] = {"sid": len(spans), "run": run_name, "pool_tokens": pool_tokens, "problem": p, "node": nid,
                                      "depth_tokens": idx * BS, "tokens": 0, "t_evict": round(now, 3),
                                      "seq_evict": cause_seq, "idle_age_s": round(now - last_use.get(b, now), 3),
                                      "hit_count": hits_of[b], "N": N, "W": round(W, 5), "value": val,
                                      "Q": round(W / N, 5) if N else val, "closed": closed, "open_value_rank": rank,
                                      "n_open": len(open_vals), "came_back": 0, "back_tokens": 0, "pause_s": None,
                                      "pause_seq": None, "back_w512": 0, "back_w1024": 0,
                                      "node_end_tokens": len(hashes.get((p, nid), [])) * BS}
                s["tokens"] += BS
                block_span[b] = key
                return True
        overflow += 1
        return False

    def insert(b, now, cause_seq):
        if b in res:
            res.move_to_end(b)
            return
        if cap is not None:
            while len(res) >= cap:
                if not evict_one(now, cause_seq):
                    break
        res[b] = None

    for t, _, kind, e in timeline(ev):
        wall0 = t if wall0 is None else wall0
        wall1 = t
        if kind == "upd":
            for nid, (N, W, val) in e["nodes"].items():
                s = state[(e["problem"], nid)]
                s[0], s[1] = N, W
            continue
        if kind == "close":
            key = (e["problem"], e["node"])
            state[key][3] = True
            close_t.setdefault(key, t)
            live[e["problem"]].difference_update(hashes.own.get(key, []))   # only the blocks this node created
            continue
        if kind == "problem_start":
            running.add(e["problem"])
            continue
        if kind == "problem_end":
            pend_t[e["problem"]] = t
            running.discard(e["problem"])
            live.pop(e["problem"], None)
            continue
        p = e["problem"]
        par, child = (p, e["parent"]), (p, e["node"])
        ph, ch = hashes.get(par, []), hashes.get(child, [])
        if kind == "submit":
            seq += 1
            e["_seq"] = seq
            missed = False
            span_back = 0
            nph = len(ph)
            chain = []
            for j, b in enumerate(ph):
                if not missed and b in res:
                    hit_tok += BS
                    hits_of[b] += 1
                    res.move_to_end(b)
                else:
                    missed = True
                    recomp_tok += BS
                    if b in evicted_at:
                        remat_tok += BS
                        span_back += BS
                        te, se = evicted_at.pop(b)
                        pauses_s.append(t - te)
                        pauses_seq.append(seq - se)
                        sk = block_span.pop(b, None)
                        if sk and sk in spans:
                            sp = spans[sk]
                            sp["came_back"] = 1
                            sp["back_tokens"] += BS
                            if not chain or chain[-1] != sp["sid"]:
                                chain.append(sp["sid"])
                            dist = (nph - j) * BS                # tokens from this block to the resume point
                            if dist <= 512:
                                sp["back_w512"] += BS
                            if dist <= 1024:
                                sp["back_w1024"] += BS
                            if sp["pause_s"] is None:
                                sp["pause_s"], sp["pause_seq"] = round(t - te, 3), seq - se
                    elif b not in res:
                        cold_tok += BS
                    insert(b, t, seq)
                pins[b] += 1
                last_use[b] = t
            if chain:
                chains.append([p, chain])
            if span_back:
                remat_spans.append(span_back)
            live[p].update(ph)
            peak_live = max(peak_live, sum(len(v) for v in live.values()))
        else:                                          # end: write the new full blocks, unpin
            for b in ch[len(ph):]:
                insert(b, t, e.get("_seq", seq))
                last_use[b] = t
            for b in ph:
                pins[b] -= 1
            live[p].update(ch)
            peak_live = max(peak_live, sum(len(v) for v in live.values()))

    wall = (wall1 - wall0) if wall0 is not None else 0.0
    long_back = sum(s for s in remat_spans if s >= 256)
    rec_s = remat_tok / prefill_tok_s if prefill_tok_s else None
    out = {
        "pool_tokens": pool_tokens or "unbounded", "pressure_ratio": round(peak_live * BS / pool_tokens, 2) if pool_tokens else None,
        "peak_live_tree_GB": round(peak_live * BS * bpt / 1e9, 3), "evicted_GB": round(evicted_tok * bpt / 1e9, 3),
        "rematerialised_GB": round(remat_tok * bpt / 1e9, 3),
        "F1_remat_share_of_evicted": round(remat_tok / evicted_tok, 4) if evicted_tok else None,
        "F2_share_in_spans_ge256": round(long_back / remat_tok, 4) if remat_tok else None,
        "F3_remat_recompute_share_of_wall": round(rec_s / wall, 4) if rec_s is not None and wall else None,
        "remat_recompute_s": round(rec_s, 1) if rec_s is not None else None, "wall_s": round(wall, 1),
        "pause_s_p10_p50_p90": [round(x, 1) for x in st.quantiles(pauses_s, n=10)[::4]] if len(pauses_s) > 2 else pauses_s,
        "pause_requests_p50": st.median(pauses_seq) if pauses_seq else None,
        "F4_share_pause_gt": {str(ts): round(sum(1 for x in pauses_s if x > ts) / len(pauses_s), 4) if pauses_s else None
                              for ts in tstars},
        "replay_prefix_hit_tokens": hit_tok, "cold_tokens": cold_tok, "recomputed_after_miss_tokens": recomp_tok,
        "pinned_overflow_events": overflow,
    }
    for s in spans.values():                           # death = the creator's subtree closed, else problem end
        k = (s["problem"], s["node"])
        s["t_dead"] = round(close_t.get(k, pend_t.get(s["problem"], wall1 or 0.0)), 3)
    (ROOT / "runs" / "e6" / f"chains_{run_name}_{pool_tokens}.json").write_text(json.dumps(chains))
    return out, list(spans.values())


def class_rows():
    """Condemned / live-synchronous rows from results already on disk (method labelled)."""
    print("\nclass rows from existing results (not exact-hash replays):")
    for p in sorted((ROOT / "runs").glob("a1_*_b16w4.json")):
        d = json.load(open(p))[0]
        for k, v in d.get("lru_write_on_evict", {}).items():
            print(f"  beam  {p.stem[3:]:45s} pool {k:5s}: evicted {v['evicted_GB']} GB, re-read {v['reread_after_evict_GB']} GB, "
                  f"dead at eviction {v['evicted_dead_share']}  [A1 logical LRU replay]")
    rp = ROOT / "runs" / "e2" / "replay_4gib_validation.json"
    if rp.exists():
        for r in json.load(open(rp)):
            x = r["replay"]
            print(f"  deepconf {r['run'][-12:]} {r['problem']}: 4 GiB preemptions {x['preemptions']}, recompute "
                  f"{x['recompute_tokens']} tok, stall {x['stall_share']:.2f}  [validated vLLM-V1 replay]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--pools", default="8192,16384,32768,65536", help="tokens; 0 = unbounded (validation)")
    ap.add_argument("--bpt", type=float, required=False, default=None, help="KV bytes/token (measured, e.g. E1)")
    ap.add_argument("--prefill-tok-s", type=float, default=None)
    ap.add_argument("--e1", default=None, help="E1 json: prefill rate = largest-span tokens / recompute_ms")
    ap.add_argument("--tstar", default="60,360,1800")
    ap.add_argument("--classes", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    rate, bpt, rate_src = a.prefill_tok_s, a.bpt, "--prefill-tok-s (assumed)"
    if a.e1:
        d = json.load(open(a.e1))
        bpt = bpt or d.get("kv_bytes_per_token")
        r0 = max((r for r in d["rows"] if r["prefix"] == 0), key=lambda r: r["new"])
        rate, rate_src = r0["new"] / (r0["recompute_ms"] / 1e3), f"E1 measured ({Path(a.e1).name}, L={r0['new']})"
    if not bpt and a.runs:
        raise SystemExit("--bpt or --e1 needed")
    tstars = [float(x) for x in a.tstar.split(",") if x]
    allres, allspans = [], []
    for run in a.runs:
        ev, nodes, own, owner = load(run)
        hashes = Chains(nodes, own)
        cached = sum(e.get("cached_tokens") or 0 for e in ev if e["ev"] == "gen")
        name = Path(run).name
        print(f"\n== {name}: {sum(1 for e in ev if e['ev'] == 'gen')} requests, {len(nodes)} nodes; prefill rate "
              f"{rate and round(rate)} tok/s from {rate_src}; {bpt:.0f} B/token")
        for pool in [int(x) for x in a.pools.split(",")] + [0]:
            r, spans = replay(name, ev, nodes, hashes, owner, pool, bpt, rate, tstars)
            r["run"] = name
            allres.append(r)
            if pool:
                allspans += spans
                print(f"  pool {pool:7d} tok (Pi {r['pressure_ratio']}): evicted {r['evicted_GB']} GB, re-materialised "
                      f"{r['rematerialised_GB']} GB -> F1 {r['F1_remat_share_of_evicted']}, F2 {r['F2_share_in_spans_ge256']}, "
                      f"F3 {r['F3_remat_recompute_share_of_wall']}, pause s p10/p50/p90 {r['pause_s_p10_p50_p90']}, "
                      f"F4 >T* {r['F4_share_pause_gt']}, overflow {r['pinned_overflow_events']}")
            else:
                ok = abs(r["replay_prefix_hit_tokens"] - cached) / max(1, cached)
                print(f"  unbounded: replay prefix hits {r['replay_prefix_hit_tokens']} vs vLLM cached_tokens {cached} "
                      f"({ok:.1%} apart; {'OK' if ok <= 0.05 else 'CHECK'} at <=5%)")
    if a.classes:
        class_rows()
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)
        if allspans:
            sp = Path(a.out).with_name(Path(a.out).stem + "_spans.csv")
            with open(sp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(allspans[0].keys()))
                w.writeheader()
                w.writerows(allspans)
            print(f"-> {a.out}, {sp} ({len(allspans)} spans)")


if __name__ == "__main__":
    main()
