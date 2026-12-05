"""E2: confidence-gated parallel sampling (DeepConf-online style) with every branch's lifecycle logged.

Per problem:
  1. warmup: --warmup traces run to completion; each trace's lowest group confidence (min over sliding windows of
     --window tokens of the mean token confidence) is recorded. Token confidence = -(1/k) sum of the top-k
     log-probs at that position (k = --topk), as in DeepConf.
  2. threshold s = the (100 - keep)th percentile of the warmup minima (--keep 90 lenient ... 10 aggressive).
  3. main: --traces - --warmup traces stream concurrently; a trace is ABORTED as soon as its current window mean
     drops below s (the stream is closed, so vLLM frees it). --no-abort runs plain self-consistency instead.
  4. vote: confidence-weighted majority over finished traces (weight = lowest group confidence), and plain majority.
Logged (runs/e2/<tag>_<problems>_<label>/): one "trace" row per branch (submit / first-token / end times, tokens,
progress points every --prog tokens, abort point, confidences, answer, text), "threshold", "vote" and "problem_end"
rows, and metrics.jsonl (the server's own KV usage, preemptions, prefix-cache hits, every second).

Usage (client venv python; server from serve_vllm.sh with RP unset so <think> stays in the text):
  python e2_deepconf_sampling.py --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B --problems aime25 --n 30 \
      [--traces 32 --warmup 8 --keep 90 --window 1024 --topk 5 --max-tokens 16384 --par 1] [--no-abort]
"""
import argparse
import asyncio
import json
import time

from common import RUNS, EventLog, final_answer, is_equiv, load_problems, sample_metrics, tag_of, wait_up

SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def run_trace(cl, a, sem, log, prob, idx, phase, thr):
    """One streamed branch. thr=None: never abort."""
    msgs = [{"role": "user", "content": prob["question"] + SUFFIX}]
    confs, text, prog = [], [], []
    win_sum, min_group, aborted, abort_tok = 0.0, None, False, None
    usage, finish = None, None
    async with sem:
        t_submit = time.time()
        t_first = None
        stream = await cl.chat.completions.create(
            model=a.model, messages=msgs, max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p,
            logprobs=True, top_logprobs=a.topk, stream=True, stream_options={"include_usage": True})
        try:
            async for ch in stream:
                if ch.usage is not None:
                    usage = ch.usage
                if not ch.choices:
                    continue
                c = ch.choices[0]
                if c.delta and c.delta.content:
                    text.append(c.delta.content)
                if c.finish_reason:
                    finish = c.finish_reason
                for tl in (c.logprobs.content if c.logprobs and c.logprobs.content else []):
                    if t_first is None:
                        t_first = time.time()
                    top = [x.logprob for x in (tl.top_logprobs or [])] or [tl.logprob]
                    cf = -sum(top) / len(top)
                    confs.append(cf)
                    win_sum += cf
                    if len(confs) > a.window:
                        win_sum -= confs[-a.window - 1]
                    if len(confs) >= a.window:
                        g = win_sum / a.window
                        min_group = g if min_group is None else min(min_group, g)
                        if thr is not None and g < thr:
                            aborted, abort_tok = True, len(confs)
                            break
                    if len(confs) % a.prog == 0:
                        prog.append([round(time.time(), 3), len(confs)])
                if aborted:
                    break
        finally:
            if aborted:
                try:
                    await stream.close()
                except Exception:
                    pass
        t_end = time.time()
    n = len(confs)
    if min_group is None and confs:                                      # shorter than one window
        min_group = sum(confs) / n
    full = "".join(text)
    ans = None if aborted else final_answer(full)
    det = getattr(usage, "prompt_tokens_details", None) if usage else None
    row = log.write("trace", problem=prob["pid"], trace=idx, phase=phase, t_submit=round(t_submit, 3),
                    t_first=t_first and round(t_first, 3), t_end=round(t_end, 3), n_tokens=n,
                    prompt_tokens=usage.prompt_tokens if usage else None,
                    cached_tokens=getattr(det, "cached_tokens", None) if det else None,
                    completion_tokens=usage.completion_tokens if usage else None,
                    finish_reason="abort" if aborted else finish, aborted=aborted, abort_token=abort_tok,
                    threshold=thr, min_group_conf=min_group, mean_conf=(sum(confs) / n if n else None),
                    answer=ans, correct=(None if aborted else is_equiv(ans, prob["answer"])),
                    prog=prog + [[round(t_end, 3), n]], text=full if a.save_text else full[-1500:])
    return row


def vote(rows):
    w, c = {}, {}
    keys = []
    for r in rows:
        if r["aborted"] or r["answer"] is None:
            continue
        k = next((x for x in keys if is_equiv(r["answer"], x)), None)
        if k is None:
            keys.append(r["answer"])
            k = r["answer"]
        w[k] = w.get(k, 0.0) + (r["min_group_conf"] or 0.0)
        c[k] = c.get(k, 0) + 1
    if not w:
        return None, None
    return max(w, key=w.get), max(c, key=c.get)


async def run_problem(cl, a, sem, log, prob):
    log.write("problem_start", problem=prob["pid"], answer=prob["answer"])
    warm = await asyncio.gather(*[run_trace(cl, a, sem, log, prob, i, "warmup", None) for i in range(a.warmup)])
    mins = [r["min_group_conf"] for r in warm if r["min_group_conf"] is not None]
    thr = None if a.no_abort else pct(mins, 100 - a.keep)
    log.write("threshold", problem=prob["pid"], threshold=thr, warmup_min_confs=mins, keep=a.keep)
    main = await asyncio.gather(*[run_trace(cl, a, sem, log, prob, i, "main", thr)
                                  for i in range(a.warmup, a.traces)])
    rows = warm + main
    wv, mv = vote(rows)
    tot = sum(r["n_tokens"] for r in rows)
    ab = sum(r["n_tokens"] for r in rows if r["aborted"])
    log.write("vote", problem=prob["pid"], gold=prob["answer"], answer=wv, correct=is_equiv(wv, prob["answer"]),
              majority=mv, majority_correct=is_equiv(mv, prob["answer"]), n_traces=len(rows),
              n_aborted=sum(r["aborted"] for r in rows), tokens=tot, tokens_aborted=ab)
    log.write("problem_end", problem=prob["pid"])
    print(f"{prob['pid']}: vote {'OK ' if is_equiv(wv, prob['answer']) else 'BAD'} ({wv} vs {prob['answer']}), "
          f"{sum(r['aborted'] for r in rows)}/{len(rows)} aborted, {tot} tokens ({ab} in aborted traces)", flush=True)


async def main_async(a):
    from openai import AsyncOpenAI
    wait_up(a.server, a.model)
    label = "noabort" if a.no_abort else f"keep{a.keep}"
    out = RUNS / "e2" / f"{tag_of(a.model)}_{a.problems}_{label}{a.suffix}"
    log = EventLog(out, vars(a))
    done = log.done()
    probs = [p for p in load_problems(a.problems, a.n, a.start) if p["pid"] not in done]
    print(f"{len(probs)} problems to run ({len(done)} already done) -> {out}", flush=True)
    cl = AsyncOpenAI(base_url=a.server.rstrip("/") + "/v1", api_key="x", timeout=24 * 3600)
    sem = asyncio.Semaphore(a.conc)
    stop = asyncio.Event()
    mt = asyncio.create_task(sample_metrics(a.server, out / "metrics.jsonl", 1.0, stop))
    psem = asyncio.Semaphore(a.par)

    async def one(p):
        async with psem:
            await run_problem(cl, a, sem, log, p)
    try:
        await asyncio.gather(*[one(p) for p in probs])
    finally:
        stop.set()
        await mt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8100")
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems", default="aime25")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--traces", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--keep", type=float, default=90)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--par", type=int, default=1, help="problems at once")
    ap.add_argument("--prog", type=int, default=256, help="log (time, tokens) every this many tokens")
    ap.add_argument("--no-abort", action="store_true")
    ap.add_argument("--save-text", action="store_true", help="keep the full text of every trace (default: last 1.5k chars)")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
