"""E2 pool-pressure replay (laptop): what a small KV pool does to DeepConf branching on vLLM.

Replays the logged traces of an E2 run through a model of vLLM's V1 scheduler (FCFS) with a KV block pool of a
chosen size, then reports preemptions, recomputed tokens and time. Trace lengths, phases and the client's order of
events come from events.jsonl:
  per problem: submit the warmup traces together -> when all of them end, submit the main traces together ->
  when all of them end, the next problem starts (e2_deepconf_sampling.py with --par 1).
  A trace leaves the server after n_tokens generated tokens (completion, length cap, or the client's abort).

Scheduler model (vLLM V1, block size 16, prefix caching on):
  each step: running requests in order get their new tokens (decode = 1; a resumed request recomputes its prompt +
  output in chunks of at most --budget tokens per step). When the pool has no free block, the LAST running request
  is preempted: all its blocks are freed and it goes to the front of the waiting queue (recompute, no swap).
  Waiting requests are admitted only in steps without a preemption, in order, while blocks are free.
  Freed blocks keep their content hash until reused (LRU, a request's tail blocks first), so a resumed request
  can hit its own old blocks; the shared prompt blocks are hit by every trace of a problem.
Preemption and recompute counts depend only on token order, not on time.
Time (labelled model): step = t_dec + prefill tokens in the step / --prefill-rate. t_dec is measured per problem
from the run's own vLLM metrics (median of running / generation rate over seconds with no waiting and no
preemption); the prefill rate is a parameter (unmeasured).

Validation: replay a run at its own pool size and compare with the measured preemption counter, mean
running/waiting gauges and wall time per problem. Only after that do the what-if rows count.

Usage: python replay_vllm_scheduler.py runs/e2/<run> [...] --pool-tokens 32768 [--whatif 16384,32768,65536,262144]
       [--max-seqs-whatif 2,4] [--budget 8192] [--prefill-rate 4000] [--out replay.json]
"""
import argparse
import json
import math
import statistics as st
from collections import OrderedDict, deque
from pathlib import Path

BS = 16


def rows(p):
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            yield json.loads(line)


class Pool:
    def __init__(self, n_tokens):
        n = n_tokens // BS
        self.free = OrderedDict((b, None) for b in range(1, n))  # block 0 is vLLM's null block
        self.ref = [0] * n
        self.hash_of = [None] * n
        self.cache = {}

    def nfree(self):
        return len(self.free)

    def touch(self, b):
        if self.ref[b] == 0:
            del self.free[b]
        self.ref[b] += 1

    def alloc(self):
        b, _ = self.free.popitem(last=False)
        h = self.hash_of[b]
        if h is not None:
            if self.cache.get(h) == b:
                del self.cache[h]
            self.hash_of[b] = None
        self.ref[b] = 1
        return b

    def release(self, blocks):
        for b in reversed(blocks):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free[b] = None

    def register(self, b, h):
        if self.hash_of[b] is None and h not in self.cache:
            self.hash_of[b] = h
            self.cache[h] = b


class Req:
    def __init__(self, problem, trace, phase, prompt, target):
        self.problem, self.trace, self.phase = problem, trace, phase
        self.prompt, self.target = prompt, max(1, target)
        self.gen = 0
        self.computed = 0
        self.blocks = []
        self.hashed = 0
        self.n_preempt = 0
        self.t_submit = self.t_end = None

    def ntok(self):
        return self.prompt + self.gen

    def bhash(self, i):
        if (i + 1) * BS <= self.prompt:
            return ("P", self.problem, i)
        return ("T", self.problem, self.trace, i)


def load_problems(run):
    ev = list(rows(Path(run) / "events.jsonl"))
    order = [e["problem"] for e in ev if e["ev"] == "problem_start"]
    done = {e["problem"] for e in ev if e["ev"] == "problem_end"}
    probs = []
    for p in order:
        if p not in done:
            continue
        tr = [e for e in ev if e["ev"] == "trace" and e["problem"] == p]
        prompt = max(e.get("prompt_tokens") or 0 for e in tr)  # aborted traces carry no usage; one prompt/problem
        phases = []
        for ph in ("warmup", "main"):
            ts = sorted((e for e in tr if e["phase"] == ph), key=lambda e: (e["t_submit"], e["trace"]))
            if ts:
                phases.append([(e["trace"], prompt, e["n_tokens"]) for e in ts])
        probs.append((p, phases))
    return ev, probs


def measured(run, ev):
    me = list(rows(Path(run) / "metrics.jsonl"))
    out = {}
    starts = {e["problem"]: e["t"] for e in ev if e["ev"] == "problem_start"}
    ends = {e["problem"]: e["t"] for e in ev if e["ev"] == "problem_end"}
    for p in ends:
        t0, t1 = starts[p], ends[p]
        m = [x for x in me if t0 - 1 <= x["t"] <= t1 + 1]
        sd = []
        for x, y in zip(m, m[1:]):
            dt = y["t"] - x["t"]
            if 0.5 < dt < 2 and y["running"] >= 1 and y["waiting"] == 0 and y["preemptions"] == x["preemptions"]:
                r = (y["gen_tokens"] - x["gen_tokens"]) / dt
                if r > 0:
                    sd.append(y["running"] / r)
        tr = [e for e in ev if e["ev"] == "trace" and e["problem"] == p]
        t_dec = st.median(sd)
        span = sum(e["t_end"] - e["t_submit"] for e in tr)
        out[p] = {
            "wall_s": t1 - t0,
            "preemptions": m[-1]["preemptions"] - m[0]["preemptions"],
            "running_mean": st.mean(x["running"] for x in m),
            "waiting_mean": st.mean(x["waiting"] for x in m),
            "t_dec_ms": 1000 * t_dec,
            "t_dec_p10_p90_ms": [1000 * x for x in st.quantiles(sd, n=10)[::8]],
            "stall_share": 1 - sum(e["n_tokens"] for e in tr) * t_dec / span,
            "gen_tokens": sum(e["n_tokens"] for e in tr),
        }
    return out


def replay(phases, pool_tokens, budget, max_seqs, t_dec, prefill_rate, problem, full_fit=True, watermark=0.0):
    pool = Pool(pool_tokens)
    wm_blocks = int(watermark * (pool_tokens // BS))
    running, waiting = [], deque()
    t = 0.0
    steps = preempt = recompute = rec_hit = prefill_tok = 0
    area_run = area_wait = 0.0
    done = []
    for ph in phases:
        reqs = [Req(problem, tr, None, pr, n) for tr, pr, n in ph]
        for r in reqs:
            r.t_submit = t
            waiting.append(r)
        live = set(reqs)
        while live:
            tb = budget
            sched = []
            pre_now = False
            i = 0
            while i < len(running) and tb > 0:
                r = running[i]
                n = min(r.ntok() - r.computed, tb)
                while True:
                    need = math.ceil((r.computed + n) / BS) - len(r.blocks)
                    if need <= pool.nfree():
                        for _ in range(max(0, need)):
                            r.blocks.append(pool.alloc())
                        break
                    v = running.pop()
                    pool.release(v.blocks)
                    v.blocks, v.computed, v.hashed = [], 0, 0
                    v.n_preempt += 1
                    waiting.appendleft(v)
                    preempt += 1
                    pre_now = True
                    if v is r:
                        n = 0
                        break
                if n == 0:
                    break
                sched.append((r, n))
                tb -= n
                i += 1
            if not pre_now:
                while waiting and tb > 0 and len(running) < max_seqs:
                    r = waiting[0]
                    hb = []
                    for j in range((r.ntok() - 1) // BS):
                        b = pool.cache.get(r.bhash(j))
                        if b is None:
                            break
                        hb.append(b)
                    nc = len(hb) * BS
                    n = min(r.ntok() - nc, tb)
                    need = math.ceil((nc + n) / BS) - len(hb)
                    # vLLM scheduler_reserve_full_isl (default True): the whole sequence must fit to be admitted
                    check = math.ceil(r.ntok() / BS) - len(hb) if full_fit else need
                    if check > pool.nfree() - sum(1 for b in hb if pool.ref[b] == 0) - wm_blocks:
                        break
                    waiting.popleft()
                    for b in hb:
                        pool.touch(b)
                    r.blocks = hb + [pool.alloc() for _ in range(need)]
                    r.computed = r.hashed = nc
                    if r.n_preempt:
                        rec_hit += nc
                    running.append(r)
                    sched.append((r, n))
                    tb -= n
            if not sched:
                raise RuntimeError(f"stuck: pool {pool_tokens} tok cannot fit the head request")
            pf = sum(n for r, n in sched if r.ntok() - r.computed > 1 or r.computed == 0 or n > 1)
            dt = t_dec + pf / prefill_rate
            area_run += len(running) * dt
            area_wait += len(waiting) * dt
            t += dt
            steps += 1
            prefill_tok += pf
            for r, n in sched:
                if r.n_preempt and n > 1:
                    recompute += n
                r.computed += n
                while (r.hashed + 1) * BS <= r.computed:
                    j = r.hashed // BS
                    pool.register(r.blocks[j], r.bhash(j))
                    r.hashed += BS
                if r.computed == r.ntok():
                    r.gen += 1
                    if r.gen >= r.target:
                        r.t_end = t
                        pool.release(r.blocks)
                        r.blocks = []
                        running.remove(r)
                        live.discard(r)
                        done.append(r)
    span = sum(r.t_end - r.t_submit for r in done)
    gen = sum(r.target for r in done)
    return {
        "wall_s": t, "steps": steps, "preemptions": preempt,
        "preempted_traces": sum(1 for r in done if r.n_preempt),
        "max_preempts_one_trace": max(r.n_preempt for r in done),
        "recompute_tokens": recompute, "recompute_hit_tokens": rec_hit,
        "running_mean": area_run / t, "waiting_mean": area_wait / t,
        "stall_share": 1 - gen * t_dec / span, "gen_tokens": gen,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pool-tokens", type=int, default=32768, help="the run's own pool (vLLM 'GPU KV cache size')")
    ap.add_argument("--budget", type=int, default=8192, help="max_num_batched_tokens")
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--prefill-rate", type=float, default=4000.0, help="tok/s, unmeasured")
    ap.add_argument("--no-full-fit", action="store_true",
                    help="admit when the first chunk fits (vLLM scheduler_reserve_full_isl=False)")
    ap.add_argument("--watermark", type=float, default=0.0)
    ap.add_argument("--whatif", default="", help="comma list of pool sizes in tokens")
    ap.add_argument("--max-seqs-whatif", default="", help="comma list of caps at --pool-tokens")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = []
    for run in a.runs:
        ev, probs = load_problems(run)
        meas = measured(run, ev)
        print(f"\n== {Path(run).name}  (pool {a.pool_tokens} tok, budget {a.budget}, full-fit {not a.no_full_fit}, wm {a.watermark}, prefill {a.prefill_rate:.0f} tok/s)")
        for p, phases in probs:
            m = meas[p]
            td = m["t_dec_ms"] / 1000
            r = replay(phases, a.pool_tokens, a.budget, a.max_seqs, td, a.prefill_rate, p, not a.no_full_fit, a.watermark)
            row = {"run": Path(run).name, "problem": p, "measured": m, "replay": r, "whatif": {}}
            print(f"{p}: t_dec {m['t_dec_ms']:.0f} ms (p10/p90 {m['t_dec_p10_p90_ms'][0]:.0f}/{m['t_dec_p10_p90_ms'][1]:.0f})")
            for k in ("preemptions", "running_mean", "waiting_mean", "stall_share", "wall_s"):
                print(f"   {k:13s} measured {m[k]:9.2f}   replay {r[k]:9.2f}")
            print(f"   replay: {r['preempted_traces']} traces preempted (max {r['max_preempts_one_trace']} times), "
                  f"recompute {r['recompute_tokens']} tok (+{r['recompute_hit_tokens']} prefix hits), steps {r['steps']}")
            cases = [("pool", int(x), a.max_seqs) for x in a.whatif.split(",") if x]
            cases += [("cap", a.pool_tokens, int(x)) for x in a.max_seqs_whatif.split(",") if x]
            for kind, pt, ms in cases:
                w = replay(phases, pt, a.budget, ms, td, a.prefill_rate, p, not a.no_full_fit, a.watermark)
                key = f"pool{pt}" if kind == "pool" else f"cap{ms}"
                row["whatif"][key] = w
                print(f"   what-if {key:11s}: preempt {w['preemptions']:4d}, recompute {w['recompute_tokens']:7d} tok, "
                      f"stall {w['stall_share']:.2f}, wall {w['wall_s']/60:6.1f} min (at this problem's t_dec)")
            res.append(row)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
