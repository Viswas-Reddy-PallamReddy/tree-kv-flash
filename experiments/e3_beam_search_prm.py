"""E3: PRM-guided step-level beam search (search-and-learn semantics) with every branch's lifecycle logged.

Each iteration: every kept beam is extended by --beams / --width candidate steps (iteration 0: --beams samples from
the question). A step ends at a blank line ("\n\n"). Each candidate is scored by a process reward model; candidates
that finished (EOS or a \\boxed answer) join the completed pool; of the rest, the top --width by PRM score are KEPT
and the others PRUNED. Stops when the pool holds --beams solutions, nothing is kept, or after --max-steps.
Final answer: the completed solution with the highest last-step score; also the PRM-weighted majority.

Every candidate is its own request (n=1), so prompt / cached / completion tokens per branch are exact (vLLM usage).
Logged (runs/e3/<tag>_<problems>/): "gen" (one per candidate step), "prm" (one per scoring call), "select" (kept,
pruned and completed ids with the decision time = the controller's declared death of the pruned branches), "vote",
"problem_end", plus metrics.jsonl for both servers.

PRM: RLHFlow/Llama3.1-8B-PRM-Deepseek-Data format (from its model card, as we understand it -- check with
--prm-sanity first): steps as user turns (the first prefixed by the question), each answered "+"; the score of the
last step = P("+") / (P("+") + P("-")) of the next token after the last user turn.

Usage (client venv python; policy server :8100, PRM server :8101):
  python e3_beam_search_prm.py --model meta-llama/Llama-3.2-3B-Instruct --prm-server http://localhost:8101 --prm-sanity
  python e3_beam_search_prm.py --model meta-llama/Llama-3.2-3B-Instruct --prm-server http://localhost:8101 \
      --problems math500 --n 100 [--beams 16 --width 4 --max-steps 40 --step-tokens 512 --par 2]
"""
import argparse
import asyncio
import json
import math
import time
import urllib.request

from common import RUNS, EventLog, is_equiv, last_boxed, load_problems, sample_metrics, tag_of, wait_up

SYSTEM = ("Solve the following math problem efficiently and clearly:\n\n- For simple problems (2 steps or fewer):\n"
          "Provide a concise solution with minimal explanation.\n\n- For complex problems (3 steps or more):\n"
          "Use this step-by-step format:\n\n## Step 1: [Concise description]\n[Brief explanation and calculations]\n\n"
          "## Step 2: [Concise description]\n[Brief explanation and calculations]\n\n...\n\n"
          "Regardless of the approach, always conclude with:\n\nTherefore, the final answer is: $\\boxed{answer}$. "
          "I hope it is correct.\n\nWhere [answer] is just the final number or expression that solves the problem.")


def extra(ch, key):
    v = getattr(ch, key, None)
    if v is None and getattr(ch, "model_extra", None):
        v = ch.model_extra.get(key)
    return v


def _post(server, path, body):
    req = urllib.request.Request(server.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def prompt_head(a, question):
    """The chat-templated prompt up to the assistant's first token, as raw text (rendered by the server's own
    template). Partial solutions are appended to it verbatim and sent to /v1/completions: chat templates such as
    Llama 3's trim message content, which would drop the "\\n\\n" step separator under continue_final_message (the
    model then emits "\\n\\n" or EOS at once -> empty steps, answer-less completions)."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    ids = _post(a.server, "/tokenize", {"model": a.model, "messages": msgs, "add_generation_prompt": True})["tokens"]
    head = _post(a.server, "/detokenize", {"model": a.model, "tokens": ids})["prompt"]
    back = _post(a.server, "/tokenize", {"model": a.model, "prompt": head, "add_special_tokens": False})["tokens"]
    if back != ids:
        raise SystemExit(f"prompt head does not round-trip through the tokenizer ({len(ids)} vs {len(back)} ids): "
                         f"{head[:300]!r}")
    return head


async def gen_step(cl, a, sem, log, prob, cid, parent, it, partial):
    async with sem:
        t0 = time.time()
        r = await cl.completions.create(model=a.model, prompt=prob["head"] + partial, max_tokens=a.step_tokens,
                                        temperature=a.temperature, top_p=a.top_p, stop=["\n\n"],
                                        extra_body={"add_special_tokens": False})
        t1 = time.time()
    ch = r.choices[0]
    step = (ch.text or "")
    stop_reason = extra(ch, "stop_reason")
    eos = ch.finish_reason == "stop" and stop_reason is None
    text = partial + step + ("" if eos else "\n\n")
    done = eos or last_boxed(step) is not None
    det = getattr(r.usage, "prompt_tokens_details", None)
    log.write("gen", problem=prob["pid"], cid=cid, parent=parent, it=it, t_submit=round(t0, 3), t_end=round(t1, 3),
              prompt_tokens=r.usage.prompt_tokens, cached_tokens=getattr(det, "cached_tokens", None) if det else None,
              completion_tokens=r.usage.completion_tokens, finish_reason=ch.finish_reason, stop_reason=stop_reason,
              completed=done, step=step)
    return {"cid": cid, "parent": parent, "text": text, "done": done, "truncated": ch.finish_reason == "length"}


def prm_messages(question, text):
    steps = [s for s in text.split("\n\n") if s.strip()]
    msgs = []
    for k, s in enumerate(steps):
        msgs.append({"role": "user", "content": (question + " " + s) if k == 0 else s})
        if k < len(steps) - 1:
            msgs.append({"role": "assistant", "content": "+"})
    return msgs


async def prm_score(pcl, a, sem, log, prob, cid, text):
    msgs = prm_messages(prob["question"], text)
    async with sem:
        t0 = time.time()
        r = await pcl.chat.completions.create(model=a.prm_model, messages=msgs, max_tokens=1, temperature=0.0,
                                              logprobs=True, top_logprobs=20)
        t1 = time.time()
    lp = {}
    content = r.choices[0].logprobs.content if r.choices[0].logprobs else None
    for x in (content[0].top_logprobs if content else []):
        lp.setdefault(x.token.strip(), x.logprob)
    pp, pm = math.exp(lp.get("+", -1e9)), math.exp(lp.get("-", -1e9))
    score = pp / (pp + pm) if pp + pm > 0 else 0.0
    det = getattr(r.usage, "prompt_tokens_details", None)
    log.write("prm", problem=prob["pid"], cid=cid, t_submit=round(t0, 3), t_end=round(t1, 3),
              prompt_tokens=r.usage.prompt_tokens, cached_tokens=getattr(det, "cached_tokens", None) if det else None,
              score=score, found=("+" in lp) or ("-" in lp))
    return score


async def run_problem(cl, pcl, a, sem, log, prob):
    prob = {**prob, "head": await asyncio.to_thread(prompt_head, a, prob["question"])}
    log.write("problem_start", problem=prob["pid"], answer=prob["answer"], level=prob.get("level"))
    per = max(1, a.beams // a.width)
    active = [{"cid": "root", "text": ""}]
    completed = []
    for it in range(a.max_steps):
        jobs = []
        for b in active:
            k = a.beams if it == 0 else per
            for j in range(k):
                cid = f"{it}:{len(jobs)}"
                jobs.append(gen_step(cl, a, sem, log, prob, cid, b["cid"], it, b["text"]))
        cands = await asyncio.gather(*jobs)
        scores = await asyncio.gather(*[prm_score(pcl, a, sem, log, prob, c["cid"], c["text"]) for c in cands])
        for c, s in zip(cands, scores):
            c["score"] = s
        done = [c for c in cands if c["done"]]
        live = sorted([c for c in cands if not c["done"]], key=lambda c: -c["score"])
        last = it == a.max_steps - 1
        room = a.beams - len(completed) - len(done)
        kept = [] if last or room <= 0 else live[:a.width]
        pruned = [c for c in live if c not in kept]
        completed += done
        log.write("select", problem=prob["pid"], it=it, kept=[c["cid"] for c in kept],
                  pruned=[c["cid"] for c in pruned], completed=[c["cid"] for c in done],
                  cut=last, scores={c["cid"]: round(c["score"], 5) for c in cands})
        active = kept
        if not active or len(completed) >= a.beams:
            break
    best = max(completed, key=lambda c: c["score"]) if completed else None
    best_ans = last_boxed(best["text"]) if best else None
    w, keys = {}, []
    for c in completed:
        ans = last_boxed(c["text"])
        if ans is None:
            continue
        k = next((x for x in keys if is_equiv(ans, x)), None)
        if k is None:
            keys.append(ans)
            k = ans
        w[k] = w.get(k, 0.0) + c["score"]
    wmaj = max(w, key=w.get) if w else None
    log.write("vote", problem=prob["pid"], gold=prob["answer"], best=best_ans, best_cid=best and best["cid"],
              correct=is_equiv(best_ans, prob["answer"]), weighted=wmaj, weighted_correct=is_equiv(wmaj, prob["answer"]),
              n_completed=len(completed), iterations=it + 1)
    log.write("problem_end", problem=prob["pid"])
    print(f"{prob['pid']}: best {'OK ' if is_equiv(best_ans, prob['answer']) else 'BAD'} ({best_ans} vs "
          f"{prob['answer']}), {len(completed)} completed, {it + 1} iterations", flush=True)


async def sanity(pcl, a):
    # Beam search scores each candidate when its step is the LAST one, so the test must end at the erroneous step.
    # (Scoring a full solution marks every earlier step "+" -- including the wrong one -- so its final step looks
    # consistent; that score is printed for information only.)
    q = "What is 12 times 13?"
    s1 = "12 times 13 equals 12 times 10 plus 12 times 3."
    S = lambda cid, t: prm_score(pcl, a, asyncio.Semaphore(1), _Null(), {"pid": "sanity", "question": q}, cid, t)  # noqa: E731
    good = await S("good", f"{s1}\n\n120 + 36 = 156.")
    bad = await S("bad", f"{s1}\n\n120 + 36 = 146.")
    bad2 = await S("bad2", "12 times 13 equals 12 times 10 plus 12 times 4.")
    full_good = await S("fg", f"{s1}\n\n120 + 36 = 156.\n\nTherefore, the final answer is: $\\boxed{{156}}$.")
    full_bad = await S("fb", f"{s1}\n\n120 + 36 = 146.\n\nTherefore, the final answer is: $\\boxed{{146}}$.")
    print(f"PRM sanity, error step last: correct {good:.3f}, wrong sum {bad:.3f}, wrong decomposition {bad2:.3f}")
    print(f"  (info) full solutions, earlier steps all marked '+': correct {full_good:.3f}, wrong {full_bad:.3f}")
    # Gate on the arithmetic error only: a broken format scores everything alike; a working but imperfect PRM can
    # still miss the subtler decomposition error (RLHFlow 8B, 26 Nov: correct 0.989, sum 0.562, decomposition 0.915).
    print("PASS" if good > bad + 0.2 else "FAIL: check the PRM prompt format against its model card",
          "| decomposition error caught" if good > bad2 + 0.2 else "| decomposition error missed (PRM limit, info only)")


class _Null:
    def write(self, *a, **k):
        pass


async def main_async(a):
    from openai import AsyncOpenAI
    wait_up(a.prm_server, a.prm_model)
    pcl = AsyncOpenAI(base_url=a.prm_server.rstrip("/") + "/v1", api_key="x", timeout=24 * 3600)
    if a.prm_sanity:
        await sanity(pcl, a)
        return
    wait_up(a.server, a.model)
    cl = AsyncOpenAI(base_url=a.server.rstrip("/") + "/v1", api_key="x", timeout=24 * 3600)
    out = RUNS / "e3" / f"{tag_of(a.model)}_{a.problems}_b{a.beams}w{a.width}{a.suffix}"
    log = EventLog(out, vars(a))
    done = log.done()
    probs = [p for p in load_problems(a.problems, a.n, a.start) if p["pid"] not in done]
    print(f"{len(probs)} problems to run ({len(done)} already done) -> {out}", flush=True)
    sem = asyncio.Semaphore(a.conc)
    stop = asyncio.Event()
    mts = [asyncio.create_task(sample_metrics(a.server, out / "metrics.jsonl", 1.0, stop)),
           asyncio.create_task(sample_metrics(a.prm_server, out / "metrics_prm.jsonl", 1.0, stop))]
    psem = asyncio.Semaphore(a.par)

    async def one(p):
        async with psem:
            await run_problem(cl, pcl, a, sem, log, p)
    try:
        await asyncio.gather(*[one(p) for p in probs])
    finally:
        stop.set()
        await asyncio.gather(*mts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8100")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prm-server", default="http://localhost:8101")
    ap.add_argument("--prm-model", default="RLHFlow/Llama3.1-8B-PRM-Deepseek-Data")
    ap.add_argument("--prm-sanity", action="store_true")
    ap.add_argument("--problems", default="math500")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--beams", type=int, default=16)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--step-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
