"""A2 (laptop): the non-branching contrast for A1's LRU replay -- how much of what an LRU prefix cache evicts is
ever read again, on a public chat / agent block trace?

Input: a PrefixSim `lcp` trace (.lcp or .lcp.zst), e.g. harvardMadsys/2026_prefixcache (arXiv 2609.28870):
  header 8192 B; per request a 68-B record (n_blocks at offset 48) followed by n_blocks 16-B entries
  (block_id u64, next_access_delta i64; the running sum within a request is the block's next access position in
  the whole trace, -1 = never accessed again). Requests are in completion order; a request's blocks are accessed
  (and become reusable) at its completion.
Replay: one LRU cache of --pool-blocks blocks; a hit moves the block to MRU; a miss inserts it; over capacity the LRU
block is evicted. For every eviction the stored next-access position says whether the block is ever read again
(re-read after eviction = it will miss later) or never (dead at eviction). Same metric as A1's E3 replay, here at
16-token block granularity.
Pool sizing (to compare with E3): --pool-x = multiples of the trace's mean request size (blocks per request), so the
cache holds the same number of "average requests" as the E3 pool did (E3 3B: 678 tokens per request; 1/2/4 GiB =
13.8x / 27.6x / 55.2x).

Usage: python lifecycle_chat_trace_contrast.py freeinference.lcp.zst --pool-x 27.6 [--max-req N] [--out a2.json]
"""
import argparse
import json
import struct
import sys
import time
from collections import OrderedDict

import numpy as np

MAGIC = 0x6c63700000000001
ENTRY = np.dtype([("id", "<u8"), ("d", "<i8")])
REQ = struct.Struct("<qqqqqIIIiiii")          # 68 bytes, lcp v1


def opener(path):
    if path.endswith(".zst"):
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(open(path, "rb"), read_size=1 << 22)
    return open(path, "rb")


def read_exact(f, n):
    out = bytearray()
    while len(out) < n:
        b = f.read(n - len(out))
        if not b:
            raise EOFError
        out += b
    return bytes(out)


def header(f):
    h = read_exact(f, 8192)
    m, v = struct.unpack_from("<QQ", h, 0)
    if m != MAGIC or struct.unpack_from("<Q", h, 8184)[0] != MAGIC:
        raise SystemExit("not an lcp file (bad magic)")
    keys = ["stat_version", "n_req", "n_block", "n_unique_block", "n_session", "n_user", "max_blocks_per_req",
            "first_complete_time_us", "last_complete_time_us", "block_size_tokens", "n_type"]
    st = dict(zip(keys, struct.unpack_from("<11q", h, 16)))
    st["version"] = v
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--pool-x", type=float, default=None, help="pool = this many mean-size requests")
    ap.add_argument("--pool-blocks", type=int, default=None)
    ap.add_argument("--max-req", type=int, default=0, help="stop after this many requests (0 = all)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    f = opener(a.trace)
    st = header(f)
    mean_blocks = st["n_block"] / max(st["n_req"], 1)
    cap = a.pool_blocks or int(round((a.pool_x or 27.6) * mean_blocks))
    cache = OrderedDict()
    pos = hits = misses = ev = dead = 0
    skipped = 0
    t0 = time.time()
    nreq = 0
    while not a.max_req or nreq < a.max_req:
        try:
            rec = REQ.unpack(read_exact(f, REQ.size))
        except EOFError:
            break
        n = rec[7]
        e = np.frombuffer(read_exact(f, 16 * n), dtype=ENTRY) if n else np.zeros(0, ENTRY)
        nxt = np.cumsum(e["d"]).tolist()
        ids = e["id"].tolist()
        nreq += 1
        if n > cap:                                  # cannot be resident at once: all misses, nothing cached
            pos += n
            misses += n
            skipped += 1
            continue
        for b, nx in zip(ids, nxt):
            pos += 1
            if b in cache:
                hits += 1
                cache.move_to_end(b)
            else:
                misses += 1
            cache[b] = nx
            if len(cache) > cap:
                _, v = cache.popitem(last=False)
                ev += 1
                if v == -1:
                    dead += 1
        if nreq % 20000 == 0:
            print(f"  {nreq} requests, {pos / 1e6:.0f} M accesses, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    res = {"trace": a.trace.rsplit("/", 1)[-1], "requests": nreq, "of_requests": st["n_req"], "accesses": pos,
           "block_size_tokens": st["block_size_tokens"], "mean_blocks_per_req_trace": round(mean_blocks, 1),
           "pool_blocks": cap, "pool_x_mean_requests": round(cap / mean_blocks, 1),
           "hit_ratio": round(hits / max(pos, 1), 4), "evictions": ev,
           "evicted_dead_share": round(dead / max(ev, 1), 4),
           "evicted_reread_share": round((ev - dead) / max(ev, 1), 4),
           "requests_larger_than_pool": skipped, "seconds": round(time.time() - t0)}
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
