"""E6 (RQ1): step-level tree search with exact token-id continuation, every node's KV lineage logged.

Why: beam search (E3) never revisits a branch, so everything it evicts is dead. Priority-driven tree search can pause
a branch and resume it many expansions later ("paused but alive"). This run produces the traces that tell how much
evicted KV comes back as an EXACT prefix, after how long, and what the search controller knew at the time.

Search (--algo):
  mcts  UCT from the root: Q = mean backed-up PRM value, U = c * sqrt(ln(N_parent + 1) / (N_child + 1)); the selected
        leaf is expanded into --expand children, each scored by the PRM, and each value is backed up the path.
  bfs   best-first: always expand the unexpanded node with the highest PRM value (a frontier priority queue).
  dfs   control: LIFO stack (children pushed worst-first, so the best is expanded next) -- revisits are short-range.
A node is terminal when its step ends with EOS, contains \\boxed{}, or depth reaches --max-depth. A node is CLOSED
when it is terminal or all its children are closed (a "close" event = its subtree's KV can never be needed again).
Stops after --expansions expansions, --solutions terminal answers, or when the root closes.

Exactness: prompts are sent as token-id lists (head ids + every ancestor's generated ids), so a child's prompt is the
parent's exact token sequence and vLLM's prefix cache can hit it block for block. Generated ids come from vLLM
(return_token_ids, else logprobs with return_tokens_as_token_ids; retokenizing text is the labelled last resort).

Logged (runs/e6/<tag>_<problems>_<algo>_k<par>[suffix]/):
  events.jsonl  gen (one per child request: node, parent, depth, iteration, seq, times, prompt/cached/completion
                tokens), prm, select (iteration, chosen node, path), upd (N, W of the nodes on the backed-up path),
                close, vote, problem_end
  nodes.jsonl   node -> parent + its NEW token ids (the root carries the head ids): rebuilds every block hash
  metrics.jsonl / metrics_prm.jsonl  vLLM /metrics every second

Usage (client venv python; policy server :8100, PRM server :8101, as for E3):
  python e6_tree_search.py --model unsloth/Llama-3.2-3B-Instruct --prm-sanity
  python e6_tree_search.py --model unsloth/Llama-3.2-3B-Instruct --algo mcts --problems math500 --n 2 --par 2 --suffix _smoke
  python e6_tree_search.py --model unsloth/Llama-3.2-3B-Instruct --algo mcts --problems math500 --n 50 --par 4
"""
import argparse
import asyncio
import heapq
import itertools
import json
import math
import time
import urllib.request
from collections import OrderedDict

from e3_beam_search_prm import SYSTEM, extra, prm_score, sanity
from common import RUNS, EventLog, is_equiv, last_boxed, load_problems, sample_metrics, tag_of, wait_up

SEQ = itertools.count()
# Client-side shadow of the engine prefix cache (LRU over node spans, all trees share it), used only by
# --cache-bonus: MoE "cache-conditional routing" (prefer children whose KV is still resident).
SHADOW, SHADOW_SIZE = OrderedDict(), [0]


def shadow_touch(key, ntok, cap):
    if key in SHADOW:
        SHADOW.move_to_end(key)
        return
    SHADOW[key] = ntok; SHADOW_SIZE[0] += ntok
    while SHADOW_SIZE[0] > cap and SHADOW:
        _, t = SHADOW.popitem(last=False); SHADOW_SIZE[0] -= t


def _post(server, path, body):
    req = urllib.request.Request(server.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def head_ids(a, question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return _post(a.server, "/tokenize", {"model": a.model, "messages": msgs, "add_generation_prompt": True})["tokens"]


def _req_kwargs(a, method):
    kw = {"extra_body": {"include_stop_str_in_output": True}}
    if method == "return_token_ids":
        kw["extra_body"]["return_token_ids"] = True
    elif method == "logprobs":
        kw["logprobs"] = 1
        kw["extra_body"]["return_tokens_as_token_ids"] = True
    return kw


async def _ids_of(a, method, ch, text):
    if method == "return_token_ids":
        ids = extra(ch, "token_ids")
        return list(ids) if ids is not None else None
    if method == "logprobs":
        toks = getattr(ch.logprobs, "tokens", None) if ch.logprobs else None
        if not toks:
            return None
        try:
            return [int(t.split(":", 1)[1]) for t in toks]
        except (ValueError, IndexError):
            return None
    r = await asyncio.to_thread(_post, a.server, "/tokenize", {"model": a.model, "prompt": text,
                                                              "add_special_tokens": False})
    return r["tokens"]


async def probe_method(cl, a):
    """Which way does this vLLM return generated token ids? (checked once, recorded in config.json)."""
    ids = await asyncio.to_thread(head_ids, a, "What is 2 + 2?")
    for method in ("return_token_ids", "logprobs"):
        try:
            r = await cl.completions.create(model=a.model, prompt=ids, max_tokens=8, temperature=0.0,
                                            stop=["\n\n"], **_req_kwargs(a, method))
            got = await _ids_of(a, method, r.choices[0], r.choices[0].text)
            if got:
                return method
        except Exception as e:                                   # unsupported parameter -> try the next way
            print(f"  token-id method {method} unavailable: {repr(e)[:120]}")
    return "retokenize"


class Node:
    __slots__ = ("nid", "parent", "ids", "text", "depth", "value", "N", "W", "children", "terminal", "closed",
                 "expanded", "answer", "ntok")

    def __init__(self, nid, parent, ids, text, depth, value=0.0, terminal=False, answer=None):
        self.nid, self.parent, self.ids, self.text, self.depth = nid, parent, ids, text, depth
        self.value, self.N, self.W = value, 0, 0.0
        self.children, self.terminal, self.closed, self.expanded, self.answer = [], terminal, False, False, answer
        self.ntok = 0

    def q(self):
        return self.W / self.N if self.N else self.value


class Tree:
    def __init__(self, cl, pcl, a, sem, log, nlog, prob, method):
        self.cl, self.pcl, self.a, self.sem, self.log, self.nlog, self.prob, self.m = cl, pcl, a, sem, log, nlog, prob, method
        self.nodes, self.next_id, self.it = {}, 0, 0
        self.solutions = []

    def new_id(self):
        self.next_id += 1
        return f"n{self.next_id}"

    def node_row(self, n, new_ids):
        self.nlog.write(json.dumps({"problem": self.prob["pid"], "node": n.nid, "parent": n.parent and n.parent.nid,
                                    "depth": n.depth, "new_ids": new_ids}) + "\n")
        self.nlog.flush()

    async def child(self, parent):
        a = self.a
        if a.cache_bonus and a.shadow_tokens:                       # the request reads its whole path
            n_ = parent
            while n_ is not None:
                shadow_touch((self.prob["pid"], n_.nid), n_.ntok, a.shadow_tokens)
                n_ = n_.parent
        async with self.sem:
            seq, t0 = next(SEQ), time.time()
            r = await self.cl.completions.create(model=a.model, prompt=parent.ids, max_tokens=a.step_tokens,
                                                 temperature=a.temperature, top_p=a.top_p, stop=["\n\n"],
                                                 **_req_kwargs(a, self.m))
            t1 = time.time()
        ch = r.choices[0]
        step = ch.text or ""
        new = await _ids_of(a, self.m, ch, step)
        eos = ch.finish_reason == "stop" and extra(ch, "stop_reason") is None
        ans = last_boxed(step)
        nid = self.new_id()
        depth = parent.depth + 1
        terminal = eos or ans is not None or depth >= a.max_depth
        n = Node(nid, parent, parent.ids + new, parent.text + step + ("" if step.endswith("\n\n") or eos else "\n\n"),
                 depth, terminal=terminal, answer=ans)
        n.ntok = len(new)
        if a.cache_bonus and a.shadow_tokens:
            shadow_touch((self.prob["pid"], nid), n.ntok, a.shadow_tokens)
        det = getattr(r.usage, "prompt_tokens_details", None)
        self.log.write("gen", problem=self.prob["pid"], node=nid, parent=parent.nid, depth=depth, it=self.it, seq=seq,
                       t_submit=round(t0, 3), t_end=round(t1, 3), prompt_tokens=r.usage.prompt_tokens,
                       cached_tokens=getattr(det, "cached_tokens", None) if det else None,
                       completion_tokens=r.usage.completion_tokens, new_ids=len(new), finish_reason=ch.finish_reason,
                       terminal=terminal, step=step)
        self.node_row(n, new)
        n.value = await prm_score(self.pcl, a, self.sem, self.log, self.prob, nid, n.text)
        self.nodes[nid] = n
        if terminal:
            self.solutions.append(n)
        return n

    async def expand(self, leaf, k=None):
        kids = await asyncio.gather(*[self.child(leaf) for _ in range(k or self.a.expand)])
        leaf.children.extend(kids)
        leaf.expanded = True
        for k in kids:
            if k.terminal:
                self.close(k)
        return kids

    def close(self, n):
        while n is not None and not n.closed:
            if not (n.terminal or (n.expanded and n.children and all(c.closed for c in n.children))):
                return
            n.closed = True
            self.log.write("close", problem=self.prob["pid"], node=n.nid, it=self.it, terminal=n.terminal)
            n = n.parent

    def backup(self, leaf, values):
        path, n = [], leaf
        while n is not None:
            n.N += len(values)
            n.W += sum(values)
            path.append(n)
            n = n.parent
        self.log.write("upd", problem=self.prob["pid"], it=self.it,
                       nodes={p.nid: [p.N, round(p.W, 5), round(p.value, 5)] for p in path})

    def path_of(self, n):
        p = []
        while n is not None:
            p.append(n.nid)
            n = n.parent
        return p[::-1]

    def prune(self, n):
        """Beam pruning: the node is dropped from the search, so its KV can never be needed again."""
        n.closed = True
        self.log.write("close", problem=self.prob["pid"], node=n.nid, it=self.it, terminal=False, pruned=True)
        self.close(n.parent)

    def log_select(self, leaf, frontier):
        self.log.write("select", problem=self.prob["pid"], it=self.it, node=leaf.nid, depth=leaf.depth,
                       path=self.path_of(leaf), frontier=frontier)
        self.it += 1

    async def run_beam(self, root):
        """PRM beam search: every step expands each of the (<= --beam-width) beams into --expand children, scores all
        children with the PRM, keeps the best --beam-width non-terminal ones and prunes the rest. Budget: --expansions
        expansion calls, or --solutions terminal answers."""
        a = self.a
        beams = [root]
        while beams and self.it < a.expansions and len(self.solutions) < a.solutions:
            leaves = beams[: a.expansions - self.it]
            for leaf in leaves:
                self.log_select(leaf, len(beams))
            kid_lists = await asyncio.gather(*[self.expand(leaf) for leaf in leaves])
            cands = []
            for leaf, kids in zip(leaves, kid_lists):
                self.backup(leaf, [k.value for k in kids])
                cands += [k for k in kids if not k.terminal]
            cands.sort(key=lambda k: k.value, reverse=True)
            beams = cands[: a.beam_width]
            for n in cands[a.beam_width:]:
                self.prune(n)
            for leaf in leaves:
                self.close(leaf)

    async def run_bon(self, root):
        """Best-of-N: --bon-n independent chains from the root, each extended one step at a time until it answers
        (or --max-depth); no pruning; the answer is the PRM-weighted vote over the chains. Budget: --expansions
        ROUNDS (one round extends every unfinished chain by one step)."""
        a = self.a
        self.log_select(root, 0)
        kids = await self.expand(root, a.bon_n)
        self.backup(root, [k.value for k in kids])
        active, rounds = [k for k in kids if not k.terminal], 1
        while active and rounds < a.expansions:
            for leaf in active:
                self.log_select(leaf, len(active))
            nxt = await asyncio.gather(*[self.expand(leaf, 1) for leaf in active])
            new = []
            for leaf, ks in zip(active, nxt):
                self.backup(leaf, [k.value for k in ks])
                self.close(leaf)
                new += [k for k in ks if not k.terminal]
            active, rounds = new, rounds + 1

    def uct_pick(self, n):
        c = self.a.c_uct
        open_kids = [k for k in n.children if not k.closed]
        if not open_kids:
            return None
        plain = lambda k: k.q() + c * math.sqrt(math.log(n.N + 1) / (k.N + 1))     # noqa: E731
        best = max(open_kids, key=plain)
        lam = self.a.cache_bonus
        if lam and self.a.shadow_tokens:
            pid = self.prob["pid"]
            biased = max(open_kids, key=lambda k: plain(k) + (lam if (pid, k.nid) in SHADOW else 0.0))
            if biased is not best:
                self.log.write("cache_flip", problem=pid, it=self.it, node=n.nid, chosen=biased.nid, plain=best.nid)
            best = biased
        return best

    async def run(self):
        a = self.a
        root_ids = await asyncio.to_thread(head_ids, a, self.prob["question"])
        warm = []
        if a.warm_tokens:
            async with self.sem:
                r = await self.cl.completions.create(model=a.model, prompt=root_ids, max_tokens=a.warm_tokens,
                                                     temperature=a.temperature, top_p=a.top_p,
                                                     **_req_kwargs(a, self.m))
            warm = await _ids_of(a, self.m, r.choices[0], r.choices[0].text) or []
            wtext = r.choices[0].text or ""
            # the root must not already contain the answer (else the tree ends at once): stop before the first
            # </think> or \boxed, and if the trace finished early, keep only its first half
            stop_at = min([i for i in (wtext.find("</think>"), wtext.find("\\boxed")) if i >= 0] or [len(wtext)])
            if r.choices[0].finish_reason == "stop":
                stop_at = min(stop_at, len(wtext) // 2)
            cut = wtext.rfind("\n\n", 0, stop_at)                 # root ends at a step boundary
            if cut > 0 and self.m != "retokenize":
                wtext = wtext[:cut + 2]
                warm = await _ids_of(a, "retokenize", None, wtext)   # ids of the trimmed text (labelled in log)
        root = Node("n0", None, root_ids + warm, "" if not a.warm_tokens else wtext, 0)
        root.ntok = len(root_ids) + len(warm)
        self.nodes["n0"] = root
        self.node_row(root, root_ids + warm)
        self.log.write("problem_start", problem=self.prob["pid"], answer=self.prob["answer"], level=self.prob.get("level"),
                       head_tokens=len(root_ids), warm_tokens=len(warm), algo=a.algo)
        if a.algo in ("beam", "bon"):
            await (self.run_beam(root) if a.algo == "beam" else self.run_bon(root))
            self.finish()
            return
        frontier = [(-0.0, 0, root)]                              # bfs: max-heap on value; dfs: list used as stack
        stack = [root]
        tie = itertools.count(1)
        while self.it < a.expansions and len(self.solutions) < a.solutions and not root.closed:
            if a.algo == "mcts":
                path, n = [root.nid], root
                while n.expanded and not n.terminal:
                    k = self.uct_pick(n)
                    if k is None:
                        self.close(n)
                        break
                    n = k
                    path.append(n.nid)
                if n.closed and n is not root:
                    if n.terminal:                                # re-select a solution: back it up again
                        self.backup(n, [n.value])
                        self.it += 1
                    continue
                if root.closed:
                    break
                leaf = n
            elif a.algo == "bfs":
                while frontier and (frontier[0][2].expanded or frontier[0][2].closed):
                    heapq.heappop(frontier)
                if not frontier:
                    break
                leaf = heapq.heappop(frontier)[2]
                path = [leaf.nid]
            else:                                                 # dfs
                while stack and (stack[-1].expanded or stack[-1].closed):
                    stack.pop()
                if not stack:
                    break
                leaf = stack.pop()
                path = [leaf.nid]
            self.log.write("select", problem=self.prob["pid"], it=self.it, node=leaf.nid, depth=leaf.depth, path=path,
                           frontier=len(frontier) if a.algo == "bfs" else len(stack) if a.algo == "dfs" else None)
            kids = await self.expand(leaf)
            self.backup(leaf, [k.value for k in kids])
            for k in kids:
                if not k.terminal:
                    heapq.heappush(frontier, (-k.value, next(tie), k))
            for k in sorted(kids, key=lambda x: x.value):
                if not k.terminal:
                    stack.append(k)
            self.close(leaf)
            self.it += 1
        self.finish()

    def finish(self):
        p = self.prob
        sols = [s for s in self.solutions if s.answer is not None]
        best = max(sols, key=lambda s: s.value) if sols else None
        w, keys = {}, []
        for s in sols:
            k = next((x for x in keys if is_equiv(s.answer, x)), None)
            if k is None:
                keys.append(s.answer)
                k = s.answer
            w[k] = w.get(k, 0.0) + s.value
        wmaj = max(w, key=w.get) if w else None
        self.log.write("vote", problem=p["pid"], gold=p["answer"], best=best and best.answer, best_node=best and best.nid,
                       correct=is_equiv(best and best.answer, p["answer"]), weighted=wmaj,
                       weighted_correct=is_equiv(wmaj, p["answer"]), n_solutions=len(self.solutions),
                       expansions=self.it, nodes=len(self.nodes), root_closed=self.nodes["n0"].closed)
        self.log.write("problem_end", problem=p["pid"])
        print(f"{p['pid']}: {'OK ' if is_equiv(best and best.answer, p['answer']) else 'BAD'} ({best and best.answer} vs "
              f"{p['answer']}), {self.it} expansions, {len(self.nodes)} nodes, {len(self.solutions)} solutions", flush=True)


async def main_async(a):
    from openai import AsyncOpenAI
    wait_up(a.prm_server, a.prm_model)
    pcl = AsyncOpenAI(base_url=a.prm_server.rstrip("/") + "/v1", api_key="x", timeout=24 * 3600)
    if a.prm_sanity:
        await sanity(pcl, a)
        return
    wait_up(a.server, a.model)
    cl = AsyncOpenAI(base_url=a.server.rstrip("/") + "/v1", api_key="x", timeout=24 * 3600)
    method = await probe_method(cl, a)
    print(f"generated token ids via: {method}" + ("  (RETOKENIZED: prefixes may not be exact)" if method == "retokenize" else ""))
    warm = f"_w{a.warm_tokens}" if a.warm_tokens else ""
    out = RUNS / "e6" / f"{tag_of(a.model)}_{a.problems}_{a.algo}_k{a.par}{warm}{a.suffix}"
    log = EventLog(out, {**vars(a), "token_id_method": method})
    done = log.done()
    probs = [p for p in load_problems(a.problems, a.n, a.start) if p["pid"] not in done]
    print(f"{len(probs)} problems to run ({len(done)} already done) -> {out}", flush=True)
    sem = asyncio.Semaphore(a.conc)
    stop = asyncio.Event()
    mts = [asyncio.create_task(sample_metrics(a.server, out / "metrics.jsonl", 1.0, stop)),
           asyncio.create_task(sample_metrics(a.prm_server, out / "metrics_prm.jsonl", 1.0, stop))]
    psem = asyncio.Semaphore(a.par)
    nlog = open(out / "nodes.jsonl", "a", encoding="utf-8")

    async def one(p):
        async with psem:
            if a.stop_at and time.time() > a.stop_at:   # deadline: start no new problem; in-flight ones finish
                return
            await Tree(cl, pcl, a, sem, log, nlog, p, method).run()
    try:
        await asyncio.gather(*[one(p) for p in probs])
    finally:
        stop.set()
        await asyncio.gather(*mts)
        nlog.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8100")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prm-server", default="http://localhost:8101")
    ap.add_argument("--prm-model", default="RLHFlow/Llama3.1-8B-PRM-Deepseek-Data")
    ap.add_argument("--prm-sanity", action="store_true")
    ap.add_argument("--algo", choices=["mcts", "bfs", "dfs", "beam", "bon"], default="mcts")
    ap.add_argument("--beam-width", type=int, default=4, help="beam: beams kept per step (each expands into --expand)")
    ap.add_argument("--bon-n", type=int, default=16, help="bon: number of independent chains")
    ap.add_argument("--problems", default="math500")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--expansions", type=int, default=64)
    ap.add_argument("--expand", type=int, default=3, help="children per expansion")
    ap.add_argument("--solutions", type=int, default=8, help="stop after this many terminal answers")
    ap.add_argument("--max-depth", type=int, default=40)
    ap.add_argument("--c-uct", type=float, default=1.0)
    ap.add_argument("--cache-bonus", type=float, default=0.0,
                    help="mcts: add this to the UCT score of children whose KV is in the client-side shadow cache")
    ap.add_argument("--shadow-tokens", type=int, default=0, help="capacity of the shadow cache (tokens), ~ engine KV pool")
    ap.add_argument("--step-tokens", type=int, default=512)
    ap.add_argument("--warm-tokens", type=int, default=0, help="root = head + one sampled trace cut to N tokens")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--par", type=int, default=4, help="concurrent trees (K)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--stop-at", type=float, default=0, help="unix time: start no new problem after this (resumable)")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
