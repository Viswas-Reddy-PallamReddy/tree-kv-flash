"""E1b: measure the cost parameters the RL placement study uses, on THIS machine, each repeated --reps times
(default 12) and reported as mean +- std (and p50 / p90).

What it measures (all MEASURED; nothing assumed):
  1. recompute   prefill latency of L new tokens on top of a cached prefix of P tokens (max_tokens=1), minus the fixed
                 per-request overhead; for each concurrency level in --loads: 0 = idle server, K = K other sequences
                 decoding at the same time (the realistic case: a returning branch is recomputed while other trees run).
                 Fit per (P, load): recompute_s(L) = a + b * L  (least squares over the L grid).
  2. load cost   with K background decoders: their generation rate alone vs while recompute requests keep arriving
                 -> how much decoding a recompute steals (the GPU-time cost of recompute under concurrency).
  3. NVMe read   O_DIRECT reads of L x bytes/token from an EXISTING file (--read-file; read-only, nothing written):
                 contiguous at QD1 and QD-threads, and paged (--chunk-kib random chunks at QD-threads, how a block tier
                 reads). Fit: reload_s(bytes) = c + bytes / BW.
  4. memory tier copy of the same bytes in host / unified memory (numpy), the cost of a hit in the memory buffer;
                 plus pinned host->GPU copy with --h2d on a discrete GPU.
Output: runs/e1/params_<model tag>_<host>.json, read by analysis/rl_three_tier.py --params.

Usage (vLLM venv python; server running; GPU and drive otherwise idle):
  python e1b_reload_recompute_params.py --model unsloth/Llama-3.2-3B-Instruct --kv-gb 20 --read-file <big existing file> \
      [--lens 16,64,256,1024,4096] [--prefixes 0,4096] [--loads 0,4,8] [--reps 12]
"""
import argparse
import json
import random
import socket
import statistics as st
import threading
import time
from pathlib import Path

import numpy as np

from e1_reload_vs_recompute import ALIGN, complete, kv_bytes_per_token, post, read_once, read_scattered, vocab_ids
from common import RUNS, read_metrics, tag_of, wait_up


def summ(xs):
    xs = sorted(xs)
    return {"mean": st.mean(xs), "std": st.stdev(xs) if len(xs) > 1 else 0.0, "p50": xs[len(xs) // 2],
            "p90": xs[min(len(xs) - 1, int(0.9 * len(xs)))], "n": len(xs)}


def fit_line(xs, ys):
    A = np.vstack([np.ones(len(xs)), np.array(xs, dtype=float)]).T
    (a, b), *_ = np.linalg.lstsq(A, np.array(ys, dtype=float), rcond=None)
    return float(a), float(b)


class Background:
    """K sequences decoding continuously (ignore_eos, long max_tokens); restarted as they finish."""

    def __init__(self, server, model, ids_fn, k, gen=1024):
        self.server, self.model, self.ids_fn, self.k, self.gen = server, model, ids_fn, k, gen
        self.stop = threading.Event()
        self.ts = []

    def _loop(self):
        while not self.stop.is_set():
            try:
                post(self.server, "/v1/completions", {"model": self.model, "prompt": self.ids_fn(64),
                                                      "max_tokens": self.gen, "temperature": 1.0,
                                                      "ignore_eos": True}, timeout=3600)
            except Exception:
                time.sleep(1)

    def __enter__(self):
        for _ in range(self.k):
            t = threading.Thread(target=self._loop, daemon=True)
            t.start()
            self.ts.append(t)
        time.sleep(5)                                            # let them reach steady decode
        return self

    def __exit__(self, *a):
        self.stop.set()                                          # threads end when their current request ends


def drain(server, timeout=600):
    """Wait until the server has no running or waiting requests (background decoders finished)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        m, _ = read_metrics(server)
        if m.get("running", 0) == 0 and m.get("waiting", 0) == 0:
            return True
        time.sleep(2)
    return False


def gen_rate(server, seconds):
    m0, _ = read_metrics(server)
    t0 = time.time()
    time.sleep(seconds)
    m1, _ = read_metrics(server)
    return (m1.get("gen_tokens", 0) - m0.get("gen_tokens", 0)) / (time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8100")
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-gb", type=float, required=True)
    ap.add_argument("--server-log", default=None)
    ap.add_argument("--lens", default="16,64,256,1024,4096")
    ap.add_argument("--prefixes", default="0,4096")
    ap.add_argument("--loads", default="0,4,8", help="background decoding sequences during recompute")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--read-file", required=True, help="EXISTING large file, read with O_DIRECT only")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk-kib", type=int, default=64)
    ap.add_argument("--h2d", action="store_true")
    ap.add_argument("--load-window-s", type=float, default=20.0)
    a = ap.parse_args()
    random.seed(0)
    wait_up(a.server, a.model)
    tag, host = tag_of(a.model), socket.gethostname()
    port = a.server.rsplit(":", 1)[-1].strip("/")
    log = a.server_log or str(Path(__file__).resolve().parent.parent / "logs" / f"server_{tag}_p{port}.log")
    bpt, pool_tokens, src, _ = kv_bytes_per_token(a.server, a.kv_gb * 1024 ** 3, log)
    print(f"{a.model}: {bpt and round(bpt)} B/token ({src}); pool {pool_tokens} tokens; reps {a.reps}")
    if not bpt:
        raise SystemExit("could not measure bytes/token from the server; check --kv-gb and the server log")
    pool_tokens = pool_tokens or 10 ** 9
    vocab = vocab_ids(a.model)
    rnd = lambda n: [random.choice(vocab) for _ in range(n)]     # noqa: E731
    lens = [int(x) for x in a.lens.split(",")]
    prefixes = [int(x) for x in a.prefixes.split(",")]
    over = st.median(complete(a.server, a.model, rnd(16))[0] for _ in range(a.reps))
    out = {"model": a.model, "host": host, "kv_bytes_per_token": bpt, "kv_bpt_source": src, "reps": a.reps,
           "request_overhead_ms": over * 1e3, "recompute": {}, "load_cost": {}, "nvme": {}, "memory": {}}

    # 1 + 2. recompute vs span length, prefix depth and concurrency
    for K in [int(x) for x in a.loads.split(",")]:
        ctx = Background(a.server, a.model, rnd, K) if K else None
        if ctx:
            ctx.__enter__()
            base_rate = gen_rate(a.server, a.load_window_s)
        for P in prefixes:
            rows = []
            for L in lens:
                if P + L + 2 > pool_tokens:
                    continue
                ts = []
                for _ in range(a.reps):
                    pre = rnd(P)
                    if P:
                        complete(a.server, a.model, pre)               # warm the prefix
                    dt, _, cached = complete(a.server, a.model, pre + rnd(L))
                    ts.append(max(0.0, dt - over))
                s = summ(ts)
                rows.append({"L": L, **{k: round(v, 6) if isinstance(v, float) else v for k, v in s.items()}})
                print(f"  load {K} P={P:5d} L={L:5d}: recompute {s['mean'] * 1e3:8.2f} +- {s['std'] * 1e3:6.2f} ms "
                      f"(p90 {s['p90'] * 1e3:.2f}) -> {L / max(1e-9, s['mean']):8.0f} tok/s")
            if rows:
                aa, bb = fit_line([r["L"] for r in rows], [r["mean"] for r in rows])
                out["recompute"][f"load{K}_P{P}"] = {"rows": rows, "a_s": aa, "b_s_per_tok": bb,
                                                     "tok_per_s_marginal": 1 / bb if bb > 0 else None}
                print(f"  fit load {K} P={P}: recompute_s(L) = {aa * 1e3:.2f} ms + L x {bb * 1e3:.4f} ms "
                      f"(marginal {1 / bb if bb > 0 else float('nan'):.0f} tok/s)")
        if ctx:
            stop = threading.Event()

            def churn():                                           # recompute requests arriving continuously
                while not stop.is_set():
                    complete(a.server, a.model, rnd(lens[len(lens) // 2]))
            ct = threading.Thread(target=churn, daemon=True)
            ct.start()
            loaded_rate = gen_rate(a.server, a.load_window_s)
            stop.set()
            ctx.__exit__()
            out["load_cost"][f"load{K}"] = {"decode_tok_s_alone": base_rate, "decode_tok_s_with_recompute": loaded_rate,
                                            "decode_slowdown": 1 - loaded_rate / base_rate if base_rate else None}
            print(f"  load {K}: background decode {base_rate:.0f} tok/s alone, {loaded_rate:.0f} tok/s while "
                  f"recompute requests arrive ({(1 - loaded_rate / base_rate) * 100 if base_rate else 0:.1f}% slower)")
            if not drain(a.server):                                # the next level must start from an idle server
                print("  WARNING: background requests did not drain within 600 s")

    # 3. NVMe read (read-only)
    f = str(Path(a.read_file).resolve())
    size = Path(f).stat().st_size // ALIGN * ALIGN
    print(f"  NVMe: O_DIRECT reads of {f} ({size / 1e9:.1f} GB, read-only)")
    xs, ys = [], []
    for L in lens:
        nb = int(L * bpt)
        q1 = summ([read_once(f, size, nb, 1)[0] for _ in range(a.reps)])
        qn = summ([read_once(f, size, nb, a.threads)[0] for _ in range(a.reps)])
        pg = summ([read_scattered(f, size, nb, a.chunk_kib * 1024, a.threads)[0] for _ in range(a.reps)])
        out["nvme"][str(L)] = {"bytes": nb, "qd1": q1, f"qd{a.threads}": qn, f"paged{a.chunk_kib}k_qd{a.threads}": pg}
        xs.append(nb); ys.append(pg["mean"])
        print(f"  L={L:5d} ({nb / 1e6:7.2f} MB): QD1 {q1['mean'] * 1e3:7.2f} ms, QD{a.threads} {qn['mean'] * 1e3:7.2f} ms, "
              f"paged {pg['mean'] * 1e3:7.2f} +- {pg['std'] * 1e3:5.2f} ms")
    c, d = fit_line(xs, ys)
    out["nvme"]["fit_paged"] = {"c_s": c, "GBps": (1 / d / 1e9) if d > 0 else None}
    print(f"  fit paged reload: {c * 1e3:.2f} ms + bytes / {1 / d / 1e9 if d > 0 else float('nan'):.2f} GB/s")

    # 4. memory tier
    xs, ys = [], []
    for L in lens:
        nb = int(L * bpt)
        src_a, dst = np.ones(nb, dtype=np.uint8), np.empty(nb, dtype=np.uint8)
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            np.copyto(dst, src_a)
            ts.append(time.perf_counter() - t0)
        s = summ(ts)
        out["memory"][str(L)] = {"bytes": nb, "copy": s}
        xs.append(nb); ys.append(s["mean"])
        if a.h2d:
            from e1_reload_vs_recompute import h2d_ms
            out["memory"][str(L)]["h2d_ms"] = h2d_ms(nb, reps=a.reps)
    c, d = fit_line(xs, ys)
    out["memory"]["fit"] = {"c_s": c, "GBps": (1 / d / 1e9) if d > 0 else None}
    print(f"  memory copy: {c * 1e6:.1f} us + bytes / {1 / d / 1e9 if d > 0 else float('nan'):.1f} GB/s")

    p = RUNS / "e1" / f"params_{tag}_{host}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f"-> {p}")


if __name__ == "__main__":
    main()
