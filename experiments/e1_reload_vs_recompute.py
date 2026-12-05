"""E1: is writing KV to the SSD ever worth it on this machine? Recompute vs SSD reload, measured per model.

For a running vLLM server (serve_vllm.sh start) and the local NVMe drive:
  kv_bytes_per_token   measured: the KV pool size given to vLLM (--kv-bytes, = serve_vllm.sh KV_GB) / the tokens vLLM
                       says the pool holds (/metrics cache_config_info, else the server log). Also the config-derived
                       value (layers x KV heads x head dim x 2 x 2 B), labelled as such.
  recompute_ms(L | P)  time to prefill L new tokens after a cached prefix of P tokens: request P random token ids
                       (warm the prefix cache), then P + L ids with max_tokens=1; minus the fixed per-request
                       overhead (median of tiny requests). cached_tokens from vLLM confirms the prefix hit.
  ssd_read_ms(L)       O_DIRECT read of L x kv_bytes_per_token from a scratch file on the drive (no page cache),
                       1 thread (QD1) and --threads threads; one contiguous region at a random aligned offset
                       (best case), and paged: --chunk-kib chunks at independent random offsets, QD1 and QD
                       --threads (block-granular offload; the realistic case). Run with no other drive traffic.
  ssd_write_GBps       O_DIRECT sequential write while creating the scratch file (--file-gb; default 8 GB).
  h2d_ms (optional)    pinned host -> GPU copy of the same bytes (--h2d; discrete GPUs; the Spark has unified memory).
Writes runs/e1/<model tag>_<host>.json and prints the table: SSD reload pays only where ssd(+h2d) < recompute.

Usage (vLLM venv python, server running):
  python e1_reload_vs_recompute.py --model meta-llama/Llama-3.2-3B-Instruct --kv-gb 16 [--prefix 0,4096,16384]
         [--new 256,1024,4096,16384] [--reps 3] [--scratch ./scratch] [--file-gb 8] [--threads 8] [--h2d]
Drive wear: one --file-gb write per run (8 GB default); the file is deleted at the end unless --keep-file.
  --read-file <existing big file> skips the write entirely (read-only; use on the shared Spark drive).
"""
import argparse
import json
import mmap
import os
import random
import re
import socket
import statistics
import threading
import time
import urllib.request
from pathlib import Path

from common import RUNS, read_metrics, tag_of, wait_up

ALIGN = 4096


def post(server, path, body, timeout=600):
    req = urllib.request.Request(server.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return time.perf_counter() - t0, r


def complete(server, model, ids):
    dt, r = post(server, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0})
    u = r.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dt, u.get("prompt_tokens"), cached


def kv_bytes_per_token(server, kv_bytes, log_path):
    _, cfg = read_metrics(server)
    tokens, src = None, None
    if cfg.get("num_gpu_blocks") and cfg.get("block_size"):
        tokens, src = int(cfg["num_gpu_blocks"]) * int(cfg["block_size"]), "metrics cache_config_info"
    if tokens is None and log_path and Path(log_path).exists():
        m = re.findall(r"KV cache size:\s*([\d,]+)\s*tokens", Path(log_path).read_text(errors="ignore"))
        if m:
            tokens, src = int(m[-1].replace(",", "")), "server log"
    return (kv_bytes / tokens if tokens else None), tokens, src, cfg


def config_bpt(model):
    try:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(model)
        c = getattr(c, "text_config", c)
        L = c.num_hidden_layers
        kvh = getattr(c, "num_key_value_heads", c.num_attention_heads)
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        sw = getattr(c, "sliding_window", None)
        return {"layers": L, "kv_heads": kvh, "head_dim": hd, "bytes_per_token_bf16": L * kvh * hd * 2 * 2,
                "sliding_window": sw, "note": "config-derived; sliding-window layers hold at most the window"}
    except Exception as e:
        return {"error": repr(e)[:200]}


def vocab_ids(model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    special = set(tok.all_special_ids or [])
    lo, hi = 1000, max(2000, len(tok) - 1000)
    return [i for i in range(lo, hi) if i not in special]


# ---------------------------------------------------------------------------------------------------- SSD
def aligned_buf(n):
    return mmap.mmap(-1, n)                         # anonymous mmap: page-aligned, as O_DIRECT requires


def make_file(path, gb):
    size = int(gb * 1e9) // ALIGN * ALIGN
    chunk = 64 << 20
    buf = aligned_buf(chunk)
    buf.write(os.urandom(chunk))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o600)
    t0, done = time.perf_counter(), 0
    try:
        while done < size:
            n = min(chunk, size - done)
            done += os.pwrite(fd, memoryview(buf)[:n], done)
        os.fsync(fd)
    finally:
        os.close(fd)
    return size, size / (time.perf_counter() - t0) / 1e9


def read_once(path, size, nbytes, threads):
    nbytes = max(ALIGN, (nbytes + ALIGN - 1) // ALIGN * ALIGN)
    nbytes = min(nbytes, size - ALIGN)
    off0 = random.randrange(0, (size - nbytes) // ALIGN) * ALIGN
    per = max(ALIGN, (nbytes // threads + ALIGN - 1) // ALIGN * ALIGN)
    parts = [(off0 + i, min(per, nbytes - i)) for i in range(0, nbytes, per)]

    def worker(off, n):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        buf = aligned_buf(n)
        try:
            got = 0
            while got < n:
                got += os.preadv(fd, [memoryview(buf)[got:n]], off + got) or n
        finally:
            os.close(fd)
            buf.close()

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=p) for p in parts]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0, nbytes


def read_scattered(path, size, nbytes, chunk, threads):
    """Paged reload: nbytes as chunk-sized O_DIRECT reads at independent random aligned offsets, spread over
    `threads` workers (queue depth = threads). This is how a block-granular KV offload tier reads, unlike read_once."""
    chunk = max(ALIGN, chunk // ALIGN * ALIGN)
    n = max(1, -(-nbytes // chunk))
    slots = (size - chunk) // ALIGN
    offs = [random.randrange(0, slots) * ALIGN for _ in range(n)]
    groups = [g for g in (offs[i::threads] for i in range(threads)) if g]

    def worker(lst):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        buf = aligned_buf(chunk)
        try:
            for off in lst:
                got = 0
                while got < chunk:
                    got += os.preadv(fd, [memoryview(buf)[got:chunk]], off + got) or chunk
        finally:
            os.close(fd)
            buf.close()

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(g,)) for g in groups]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0, n * chunk


def h2d_ms(nbytes, reps=3):
    import torch
    x = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    y = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y.copy_(x, non_blocking=True)
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8100")
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-gb", type=float, required=True, help="the KV_GB the server was started with")
    ap.add_argument("--server-log", default=None, help="default logs/server_<tag>_p<port>.log")
    ap.add_argument("--prefix", default="0,4096,16384")
    ap.add_argument("--new", default="64,256,1024,4096,16384")
    ap.add_argument("--read-file", default=None, help="probe reads on this EXISTING file (e.g. a safetensors blob), "
                    "O_RDONLY|O_DIRECT, no scratch write -- for shared drives that must not be written")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--scratch", default=str(Path(__file__).resolve().parent.parent / "scratch"))
    ap.add_argument("--file-gb", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk-kib", default="64,2048", help="paged-reload chunk sizes in KiB (64 KiB ~ one 16-token "
                    "block of one layer; 2048 KiB ~ one 16-token block of all layers for an 8B model); '' = off")
    ap.add_argument("--h2d", action="store_true")
    ap.add_argument("--keep-file", action="store_true")
    a = ap.parse_args()
    random.seed(0)
    wait_up(a.server, a.model)
    tag = tag_of(a.model)
    port = a.server.rsplit(":", 1)[-1].strip("/")
    log = a.server_log or str(Path(__file__).resolve().parent.parent / "logs" / f"server_{tag}_p{port}.log")
    bpt, pool_tokens, src, cache_cfg = kv_bytes_per_token(a.server, a.kv_gb * 1024 ** 3, log)
    cfg_bpt = config_bpt(a.model)
    print(f"{a.model}: KV pool {a.kv_gb} GiB = {pool_tokens} tokens ({src}) -> {bpt and round(bpt)} B/token measured; "
          f"config-derived {cfg_bpt.get('bytes_per_token_bf16')} B/token (sliding window {cfg_bpt.get('sliding_window')})")
    if not bpt:
        bpt = cfg_bpt.get("bytes_per_token_bf16")
        print("  measured bytes/token unavailable: using the config-derived value (labelled in the output)")
    ids = vocab_ids(a.model)
    rnd = lambda n: [random.choice(ids) for _ in range(n)]      # noqa: E731

    # fixed per-request overhead
    over = statistics.median(complete(a.server, a.model, rnd(16))[0] for _ in range(5))
    rows = []
    prefixes = [int(x) for x in a.prefix.split(",")]
    news = [int(x) for x in a.new.split(",")]
    for P in prefixes:
        for L in news:
            if P + L + 2 > a.max_len:
                continue
            dts, cached = [], []
            for _ in range(a.reps):
                pre = rnd(P)
                if P:
                    complete(a.server, a.model, pre)                 # warm the prefix cache
                dt, pt, c = complete(a.server, a.model, pre + rnd(L))
                dts.append(dt)
                cached.append(c)
            rows.append({"prefix": P, "new": L, "recompute_ms_raw": round(statistics.median(dts) * 1e3, 1),
                         "recompute_ms": round(max(0.0, statistics.median(dts) - over) * 1e3, 1),
                         "cached_tokens": cached})
            print(f"  recompute P={P:6d} L={L:6d}: {rows[-1]['recompute_ms']:8.1f} ms (cached {cached})")

    chunks = [int(x) for x in a.chunk_kib.split(",") if x.strip()]
    if a.read_file:                                   # read-only probe of an existing file: no writes to the drive
        f = str(Path(a.read_file).resolve())
        size, wbw = os.path.getsize(f) // ALIGN * ALIGN, None
        need = max(int(r["new"] * bpt) for r in rows) if rows else 0
        if size < 2 * need:
            raise SystemExit(f"--read-file {f} is {size / 1e9:.1f} GB; need >= {2 * need / 1e9:.1f} GB for the largest span")
        print(f"  read-only SSD probe on existing file {f} ({size / 1e9:.1f} GB); no write measured")
    else:
        Path(a.scratch).mkdir(parents=True, exist_ok=True)
        f = str(Path(a.scratch) / "kv_probe.bin")
        size, wbw = make_file(f, a.file_gb)
        print(f"  SSD sequential O_DIRECT write: {wbw:.2f} GB/s over {size / 1e9:.1f} GB")
    try:
        for r in rows:
            nb = int(r["new"] * bpt)
            q1 = [read_once(f, size, nb, 1)[0] for _ in range(a.reps)]
            qn = [read_once(f, size, nb, a.threads)[0] for _ in range(a.reps)]
            r.update({"bytes": nb, "ssd_read_ms_qd1": round(statistics.median(q1) * 1e3, 2),
                      f"ssd_read_ms_x{a.threads}": round(statistics.median(qn) * 1e3, 2)})
            for ck in chunks:
                for qd in (1, a.threads):
                    ts = [read_scattered(f, size, nb, ck * 1024, qd)[0] for _ in range(a.reps)]
                    r[f"ssd_paged{ck}k_ms_qd{qd}"] = round(statistics.median(ts) * 1e3, 2)
            if a.h2d:
                r["h2d_ms"] = round(h2d_ms(nb), 2)
    finally:
        if not a.keep_file and not a.read_file:
            os.remove(f)

    out = {"model": a.model, "host": socket.gethostname(), "kv_pool_GiB": a.kv_gb, "kv_pool_tokens": pool_tokens,
           "kv_bytes_per_token": bpt, "kv_bpt_source": src or "config-derived", "config": cfg_bpt,
           "cache_config_info": cache_cfg, "request_overhead_ms": round(over * 1e3, 1),
           "ssd_write_GBps_seq": round(wbw, 2) if wbw else None, "read_file": a.read_file, "threads": a.threads, "paged_chunk_kib": chunks, "rows": rows}
    p = RUNS / "e1" / f"{tag}_{socket.gethostname()}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    k = f"ssd_read_ms_x{a.threads}"
    print(f"\n{'P':>6} {'L':>6} {'MB':>8} {'recompute ms':>13} {'SSD QD1 ms':>11} {'SSD x' + str(a.threads) + ' ms':>11}"
          f"{'  h2d ms' if a.h2d else ''}  SSD pays?")
    for r in rows:
        ssd = r[k] + r.get("h2d_ms", 0.0)
        print(f"{r['prefix']:6d} {r['new']:6d} {r['bytes'] / 1e6:8.1f} {r['recompute_ms']:13.1f} {r['ssd_read_ms_qd1']:11.2f}"
              f" {r[k]:11.2f}{'  %6.2f' % r['h2d_ms'] if a.h2d else ''}  {'yes' if ssd < r['recompute_ms'] else 'no'}")
    if chunks:
        print(f"\npaged reload (random {','.join(map(str, chunks))} KiB chunks; SSD pays? judged on the smallest chunk "
              f"at QD{a.threads}, the realistic block-granular case)")
        cols = [f"ssd_paged{ck}k_ms_qd{qd}" for ck in chunks for qd in (1, a.threads)]
        print(f"{'P':>6} {'L':>6} {'recompute':>10} " + " ".join(f"{c[9:]:>16}" for c in cols) + "  SSD pays?")
        for r in rows:
            ssd = r[f"ssd_paged{chunks[0]}k_ms_qd{a.threads}"] + r.get("h2d_ms", 0.0)
            print(f"{r['prefix']:6d} {r['new']:6d} {r['recompute_ms']:10.1f} " + " ".join(f"{r[c]:16.2f}" for c in cols)
                  + f"  {'yes' if ssd < r['recompute_ms'] else 'no'}")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
