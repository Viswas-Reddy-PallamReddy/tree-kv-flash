"""GoT (spcl/graph-of-thoughts) on a vLLM server, every model call and every operation logged.

Runs the library's own graphs of operations for sorting_032 (io, cot, tot, tot2, got) unchanged; only the language
model (VllmLM) and the controller loop (CTX tagging) are ours. Per shard folder it writes:
  calls.jsonl   one row per model call, same fields as llmr_hook.LoggingLM (conv_llmr.py turns it into KV blocks)
  got.jsonl     an `iter` row per executed operation; a `tree` row per problem (operations are the nodes)
  graphs/<id>.json  the library's own output_graph;  config.json
Usage: python run_got.py --method got --model Qwen/Qwen2.5-7B-Instruct --n 100 --shard 0/8 --out .../shard_00
"""
import argparse
import csv
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import requests

REPO = Path(os.environ.get("GOT_REPO", Path.home() / "amcas_data" / "raw" / "graph-of-thoughts"))
sys.path.insert(0, str(REPO))
from graph_of_thoughts import controller as got_controller            # noqa: E402
from graph_of_thoughts.language_models import AbstractLanguageModel   # noqa: E402

CTX = {"problem": -1, "it": -1, "op": "init", "mnode": None, "mparent": None, "mdepth": None}


class VllmLM(AbstractLanguageModel):
    """vLLM /v1/completions as a GoT language model. The chat template is applied here, so the logged prompt is
    exactly what the server cached. Every call is logged like llmr_hook.LoggingLM."""

    def __init__(self, url, model, tok, calls_path, temperature, max_tokens, timeout=1800):
        self.logger = logging.getLogger("VllmLM")      # the base __init__ would read a config file
        self.config, self.model_name, self.cache = {}, model, False
        self.prompt_tokens, self.completion_tokens, self.cost = 0, 0, 0.0
        self.url = url.rstrip("/") + "/v1/completions"
        self.model, self.tok = model, tok
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.s = requests.Session()
        self.f = open(calls_path, "a", encoding="utf-8")
        self.call = 0

    def _post(self, body):
        for attempt in range(4):                       # connection drops and 5xx: retry; 4xx: raise at once
            try:
                r = self.s.post(self.url, json=body, timeout=self.timeout)
            except requests.ConnectionError:
                if attempt == 3:
                    raise
                time.sleep(5 * 2 ** attempt)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code < 500 or attempt == 3:
                raise RuntimeError(f"vLLM {r.status_code}: {r.text[:500]}")
            time.sleep(5 * 2 ** attempt)

    def query(self, query, num_responses=1):
        prompt = self.tok.apply_chat_template([{"role": "user", "content": query}], tokenize=False,
                                              add_generation_prompt=True)
        t0 = time.time()
        d = self._post({"model": self.model, "prompt": prompt, "n": num_responses, "max_tokens": self.max_tokens,
                        "temperature": self.temperature, "top_p": 1.0, "skip_special_tokens": True})
        texts = [c["text"] for c in sorted(d["choices"], key=lambda c: c["index"])]
        u = d.get("usage") or {}
        self.prompt_tokens += u.get("prompt_tokens", 0)
        self.completion_tokens += u.get("completion_tokens", 0)
        t = time.time()
        self.f.write(json.dumps({"call": self.call, "kind": "gen", "prompts": [prompt] * num_responses,
                                 "outputs": texts, **CTX, "t": round(t, 3), "dt": round(t - t0, 3)},
                                ensure_ascii=False) + "\n")
        self.f.flush()
        self.call += 1
        return texts

    def get_response_texts(self, query_responses):
        return list(query_responses)


def depths(ops):
    """Longest path from a root, per operation."""
    d = {}

    def f(op):
        if op not in d:
            d[op] = 0 if not op.predecessors else 1 + max(f(p) for p in op.predecessors)
        return d[op]
    for op in ops:
        f(op)
    return d


class GoTController(got_controller.Controller):
    """Controller.run() unchanged, except that each operation sets CTX (read by VllmLM) and writes an iter row."""

    def __init__(self, *args, side, **kw):
        super().__init__(*args, **kw)
        self.side = side

    def run(self):
        ops = self.graph.operations
        self.idx = {op: i for i, op in enumerate(ops)}
        self.depth = depths(ops)
        queue = [op for op in ops if op.can_be_executed()]
        while queue:
            op = queue.pop(0)
            CTX.update(it=CTX["it"] + 1, op=op.operation_type.name, mnode=self.idx[op],
                       mparent=self.idx[op.predecessors[0]] if op.predecessors else None, mdepth=self.depth[op])
            op.execute(self.lm, self.prompter, self.parser, **self.problem_parameters)
            self.side.write(json.dumps({"type": "iter", "problem": CTX["problem"], "it": CTX["it"],
                                        "op": CTX["op"], "path": [self.idx[op]]}) + "\n")
            self.side.flush()
            for s in op.successors:
                if s.can_be_executed():
                    queue.append(s)
        self.run_executed = True


def tree_row(pid, ctrl, sec, solved):
    nodes = []
    for op in ctrl.graph.operations:
        th = op.get_thoughts()
        sc = [t.score for t in th if getattr(t, "scored", False) and t.score is not None]
        nodes.append({"id": ctrl.idx[op], "parent": ctrl.idx[op.predecessors[0]] if op.predecessors else None,
                      "parents": [ctrl.idx[p] for p in op.predecessors], "depth": ctrl.depth[op],
                      "op": op.operation_type.name, "n_thoughts": len(th),
                      "fast_reward": sum(sc) / len(sc) if sc else None})      # mean score (sorting: errors, lower is better)
    return {"type": "tree", "problem": pid, "sec": sec, "t": round(time.time(), 1), "nodes": nodes, "solved": solved}


def jl(path):
    for line in open(path, encoding="utf-8"):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def finished(out):
    """Problems with a final tree. Both logs are cut back to those (a stopped run leaves one partial problem)."""
    side = out / "got.jsonl"
    done = {r["problem"] for r in jl(side) if r.get("type") == "tree"} if side.exists() else set()
    for name in ("calls.jsonl", "got.jsonl"):
        p = out / name
        if p.exists():
            keep = [json.dumps(r) + "\n" for r in jl(p) if r.get("problem") in done]
            p.write_text("".join(keep), encoding="utf-8")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["io", "cot", "tot", "tot2", "got"], default="got")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--resume", type=int, default=0, help="first problem index")
    ap.add_argument("--shard", default="0/1", help="i/k: this process runs the problems with index %% k == i")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import examples.sorting.sorting_032 as S
    from transformers import AutoTokenizer
    data = []
    with open(Path(S.__file__).with_name("sorting_032.csv")) as f:
        r = csv.reader(f)
        next(r)
        data = [[int(x[0]), x[1], x[2]] for x in r]
    method = {"io": S.io, "cot": S.cot, "tot": S.tot, "tot2": S.tot2, "got": S.got}[args.method]
    i, k = map(int, args.shard.split("/"))
    out = Path(args.out)
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    done = finished(out)
    todo = [p for p in range(args.resume, min(args.n, len(data))) if p % k == i and p not in done]
    json.dump({"model": args.model, "method": args.method, "task": "sorting_032", "temperature": args.temperature,
               "max_tokens": args.max_tokens, "backend": "vllm completions + chat template"},
              open(out / "config.json", "w"))
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    lm = VllmLM(args.server, args.model, tok, out / "calls.jsonl", args.temperature, args.max_tokens)
    side = open(out / "got.jsonl", "a", encoding="utf-8")
    print(f"{args.method}: {len(done)} done, {len(todo)} to run -> {out}", flush=True)
    for pid in todo:
        CTX.update(problem=pid, it=-1, op="root", mnode=None, mparent=None, mdepth=0)
        ctrl = GoTController(lm, method(), S.SortingPrompter(), S.SortingParser(),
                             {"original": data[pid][1], "current": "", "phase": 0, "method": args.method}, side=side)
        t0 = time.time()
        try:
            ctrl.run()
        except Exception:
            err = traceback.format_exc()
            print(err, flush=True)
            side.write(json.dumps({"type": "fail", "problem": pid, "error": err[-500:]}) + "\n")
            side.flush()
            continue
        sec = round(time.time() - t0, 1)
        try:
            solved = any(bool(getattr(t, "solved", False)) for ts in ctrl.get_final_thoughts() for t in ts)
        except Exception:
            solved = None
        ctrl.output_graph(str(out / "graphs" / f"{pid}.json"))
        side.write(json.dumps(tree_row(pid, ctrl, sec, solved)) + "\n")
        side.flush()
        print(f"problem {pid}: {sec}s, {lm.call} calls so far, solved={solved}", flush=True)


if __name__ == "__main__":
    main()
