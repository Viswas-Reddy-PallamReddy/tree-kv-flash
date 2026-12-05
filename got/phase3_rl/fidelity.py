"""Phase 3a: does compacting a human-labelled failed attempt keep the model's behaviour? (the compaction go/no-go)

For every human retraction verdict v (ReasoningFlow v0_human_1, QwQ-32B-Preview's own traces) with targets T:
  prefix       = the trace up to the end of the verdict unit v
  human span   = units [min(T), v-1]      (the rejected material and everything after it, up to the verdict)
  attn span    = units [p, v-1], p = the online attention prediction (target_select.py, T1_attn_best_LOTO)
  recency span = unit v-1 only
  random span  = same token length as the human span, the nearest window before it containing no labelled target
The span's KV is edited (am_span.py), then the real continuation (up to --cont tokens) is teacher-forced and compared
with the unedited ("full") cache: per-token KL(full || edited), top-1 agreement and signed delta-NLL of the actual
tokens, overall and by distance from the verdict.

Conditions (human span; r in --ratios):
  drop, textdel (span deleted from the text and re-prefilled: positions close up), keepends_r, topmass_r (most
  attended keys, no beta/refit), am_b_r (PRIMARY: Attention Matching, highest-attention keys, fit on queries 'b'),
  am_oracle_r (fit on the real continuation's queries: upper bound), am_a_8, am_c_8, omp_b_8, am_b_8_reindex.
  Other spans: drop, topmass_8, am_b_8 (+ textdel for random; no topmass for recency).
Fit queries:  a = the span's own queries + the next <= 64 tokens (inside the prefix);
              b = a, plus copies re-rotated to positions end_v + {64, 512, 2048, 8192} (future distances);
              c = the span re-fed after the prefix ("repeat-prefill"); oracle = continuation queries.

Usage:
  python fidelity.py --units data/units_rf_v0_human_1.jsonl --select outputs/target_select_units_rf_v0_human_1.json \
      --am-repo am_repo --limit 5                        # timing pilot; re-running resumes
  python fidelity.py --summarize --units data/units_rf_v0_human_1.jsonl      # gates G3a-c and the kill criterion
  python fidelity.py ... --generate                       # free generation, failed vs control span (Spark)
  python fidelity.py --summarize --generate --units ...   # its table and paired differences
Writes: outputs/fidelity_<units stem>.jsonl, outputs/fidelity_<stem>_summary.json, outputs/fidelity_<stem>_gen.jsonl,
        outputs/fidelity_<stem>_gen_summary.json
"""
import argparse
import gc
import json
import math
import random
import re
import time
import zlib
from pathlib import Path

import numpy as np
import torch

import config
from am_span import (QCapture, Rope, extend, fit_span, install_attention, load_am, make_algorithm, make_cache,
                     prefill, reindex, splice, STATE)
from common import read_jsonl
from target_select import boot_ci, verdicts_of

OFFSETS = (64, 512, 2048, 8192)
BINS = (0, 64, 256, 512, 1024)
PRIMARY = "am_b_8"
NI_MARGIN = 0.10      # G3b/G3c non-inferiority: the CI upper end of the KL difference must stay below 10% of PRIMARY's KL


def conditions(ratios, ridge_sweep):
    C = [dict(name="drop", span="human", how="drop"), dict(name="textdel", span="human", how="textdel")]
    for r in ratios:
        C += [dict(name=f"keepends_{r}", span="human", how="keepends", r=r),
              dict(name=f"topmass_{r}", span="human", how="topmass", r=r, q="a"),
              dict(name=f"am_b_{r}", span="human", how="hak", r=r, q="b"),
              dict(name=f"am_oracle_{r}", span="human", how="hak", r=r, q="oracle")]
    C += [dict(name="am_a_8", span="human", how="hak", r=8, q="a"),
          dict(name="am_c_8", span="human", how="hak", r=8, q="c"),
          dict(name="omp_b_8", span="human", how="omp", r=8, q="b"),
          dict(name="am_b_8_reindex", span="human", how="hak", r=8, q="b", reindex=True)]
    for lam in ridge_sweep:
        C.append(dict(name=f"am_b_8_ridge{lam:g}", span="human", how="hak", r=8, q="b", ridge=lam))
    for st in ("attn", "random", "recency"):
        C.append(dict(name=f"{st}:drop", span=st, how="drop"))
        if st != "recency":
            C.append(dict(name=f"{st}:topmass_8", span=st, how="topmass", r=8, q="a"))
        C.append(dict(name=f"{st}:am_b_8", span=st, how="hak", r=8, q="b"))
    C.append(dict(name="random:textdel", span="random", how="textdel"))
    C += [dict(name="anchor:drop", span="anchor", how="drop"),
          dict(name="anchor:topmass_8", span="anchor", how="topmass", r=8, q="a"),
          dict(name="anchor:am_b_8", span="anchor", how="hak", r=8, q="b")]
    return C


# ----------------------------------------------------------------------------------------------- segments
def tokenize(tr, tok):
    from signals import tokenize as tk
    return tk(tr, tok)


def segments(tr, tok, preds, args):
    """Per human verdict: token ranges of the prefix, continuation and each span type."""
    ids, cols = tokenize(tr, tok)
    first, last = {}, {}
    for p, c in enumerate(cols):
        first.setdefault(c, p)
        last[c] = p
    reason0 = first.get(1, len(ids))

    def tok_range(a, b):                                  # units a..b inclusive -> [s0, s1) in tokens
        cs = [c for c in range(a + 1, b + 2) if c in first]
        return (first[cs[0]], last[cs[-1]] + 1) if cs else None

    target_tok = np.zeros(len(ids), bool)                 # tokens of any labelled target unit in the trace
    for r in tr["retractions"]:
        rg = tok_range(r["target_u"], r["target_u"])
        if rg:
            target_tok[rg[0]:rg[1]] = True
    csum = np.concatenate([[0], np.cumsum(target_tok)])
    verdict_units = {r["verdict_u"] for r in tr["retractions"]}
    target_units = {r["target_u"] for r in tr["retractions"]}

    out = []
    for v, targets, near in verdicts_of(tr):
        if v < 1 or (v + 1) not in last:
            continue
        end_v = last[v + 1] + 1
        n_cont = min(args.cont, len(ids) - end_v)
        human = tok_range(min(targets), v - 1)
        if human is None or n_cont < args.min_cont or not args.min_span <= human[1] - human[0] <= args.max_span:
            continue
        spans = {"human": human}
        p = preds.get((tr["trace_id"], v))
        if p is not None and tok_range(p, v - 1):
            spans["attn"] = tok_range(p, v - 1)
        if tok_range(v - 1, v - 1):
            spans["recency"] = tok_range(v - 1, v - 1)
        n = human[1] - human[0]
        for e in range(human[0], reason0 + n - 1, -1):    # nearest clean window ending at or before the span start
            if csum[e] - csum[e - n] == 0:
                spans["random"] = (e - n, e)
                break
        seg = dict(trace_id=tr["trace_id"], v=v, near=near, end_v=end_v, n_cont=n_cont, spans=spans,
                   ids=ids[:end_v + n_cont], rest=len(ids) - end_v)
        # Anchor control: the same number of tokens ending right before an ordinary sentence u (not a verdict, not
        # a target), i.e. equally recent text that is NOT a failed attempt. It has its own prefix and continuation.
        # The window starts after the verdict, so it never contains the verdict or the failed span.
        for u in range(v + 1, len(tr["units"])):
            if u in verdict_units or u in target_units or (u + 1) not in first:
                continue
            a1, end_u = first[u + 1], last[u + 1] + 1
            n_cont_u = min(args.cont, len(ids) - end_u)
            if a1 - n >= end_v and csum[a1] - csum[a1 - n] == 0 and n_cont_u >= args.min_cont:
                seg["anchor"] = dict(trace_id=tr["trace_id"], v=v, u=u, end_v=end_u, n_cont=n_cont_u,
                                     spans={"anchor": (a1 - n, a1)}, ids=ids[:end_u + n_cont_u])
                break
        out.append(seg)
    return out


# ----------------------------------------------------------------------------------------------- one segment
def proxy_queries(rope, cap, l, s0, s1, end_v, kind, G, max_q, dev):
    """Deployable fit queries for span [s0, s1) of layer l, post-RoPE [H, n, D] on dev.
    a: the span's own queries plus those of the next <= 64 tokens before end_v (all inside the prefix);
    b: a, plus the same pre-RoPE queries rotated to start at end_v + each of OFFSETS (future distances)."""
    q, p = cap.get(l)
    sel = (p >= s0) & (p < min(end_v, s1 + 64))
    q, p = q[:, sel], p[sel]
    copies = [p] if kind == "a" else [p] + [p - p.min() + end_v + o for o in OFFSETS]
    per = math.ceil(max_q / G / len(copies))              # positions kept per copy, so rows per KV head ~ max_q
    keep = torch.randperm(p.shape[0], generator=torch.Generator().manual_seed(s0))[:per]
    return torch.cat([rope(q[:, keep], pc[keep], dev) for pc in copies], 1)


def score(lp_iter, ref, cont):
    """Per-token KL(full || edited), top-1 agreement and signed delta-NLL of the actual next tokens."""
    kl, agree, dnll, off = [], [], [], 0
    tgt = torch.tensor(cont)
    for lp in lp_iter:
        n = lp.shape[0]
        r = ref[off:off + n].to(lp.device).float()
        kl.append((r.exp() * (r - lp)).sum(-1).clamp_min(0).cpu())
        agree.append((r.argmax(-1) == lp.argmax(-1)).float().cpu())
        t = tgt[off + 1:off + n + 1].to(lp.device)
        k = t.shape[0]
        dnll.append((r[:k].gather(1, t[:, None]) - lp[:k].gather(1, t[:, None]))[:, 0].cpu())
        off += n
    kl, agree, dnll = torch.cat(kl), torch.cat(agree), torch.cat(dnll)
    res = {"kl": float(kl.mean()), "top1": float(agree.mean()), "dnll": float(dnll.mean())}
    for name, x in (("kl", kl), ("dnll", dnll)):
        res[f"{name}_bins"] = [float(x[a:b].mean()) if a < len(x) else None
                               for a, b in zip(BINS, BINS[1:] + (10 ** 9,))]
    return res


def run_segment(model, rope, seg, args, conds):
    end_v, ids = seg["end_v"], seg["ids"]
    P, cont = ids[:end_v], ids[end_v:]
    spans = seg["spans"]
    lo = min(s0 for s0, _ in spans.values())
    G = model.config.num_attention_heads // model.config.num_key_value_heads
    L = model.config.num_hidden_layers
    t0 = time.time()

    cap = QCapture(model, lo, end_v)                      # proxy queries of every span (a, b)
    try:
        kv = prefill(model, P, args.chunk, cap)
    finally:
        cap.remove()
    capo = QCapture(model, end_v, end_v + len(cont))      # oracle queries, captured during the full pass
    ref = []
    try:
        for lp in extend(model, kv, None, cont, end_v, args.chunk, capo):
            ref.append(lp.cpu())                          # float32: fp16 would put a ~1e-4 nat floor under KL
    finally:
        capo.remove()
    ref = torch.cat(ref)
    caps = {"a": cap, "oracle": capo, "c": {}}
    out = {"prefill_s": round(time.time() - t0, 1), "conds": {}}
    full_dev = [k.device for k, _ in kv]

    def fitq(l, kind, s0, s1):
        dev = full_dev[l]
        if kind == "oracle":
            q, p = capo.get(l)
            return rope(q, p, dev)
        if kind == "c":
            q, p = caps["c"][(s0, s1)].get(l)
            return rope(q, p, dev)
        return proxy_queries(rope, cap, l, s0, s1, end_v, kind, G, args.max_q, dev)

    fits = {}

    def parts_for(c, s0, s1):
        n = s1 - s0
        m = max(1, math.ceil(n / c["r"]))
        key = (c["span"], c["how"], c["r"], c.get("q"), c.get("ridge", 0.0))
        if key in fits:
            return fits[key]
        if c.get("q") == "c" and (s0, s1) not in caps["c"]:
            capc = QCapture(model, end_v, end_v + n)
            try:
                for _ in extend(model, kv, None, P[s0:s1], end_v, args.chunk, capc, want_logits=False):
                    pass
            finally:
                capc.remove()
            caps["c"][(s0, s1)] = capc
        algo = make_algorithm(c["how"], c.get("ridge", 0.0)) if c["how"] in ("hak", "omp") else None
        parts = []
        for l in range(L):
            K, V = kv[l]
            Q = fitq(l, c["q"], s0, s1) if c.get("q") else None
            parts.append(fit_span(K, V, Q, s0, s1, m, c["how"], algo, args.max_q))
        fits[key] = parts
        return parts

    def run_condition(c, s0, s1):
        t1 = time.time()
        fit_s = None
        if c["how"] == "textdel":
            P2 = P[:s0] + P[s1:]
            lp_iter = extend(model, prefill(model, P2, args.chunk), None, cont, len(P2), args.chunk)
            kept = len(P2)
        else:
            if c["how"] == "drop":
                kv2, bias = splice(kv, s0, s1, [(None, None, None)] * L)
            else:
                parts = parts_for(c, s0, s1)
                kv2, bias = reindex(kv, s0, s1, parts, rope) if c.get("reindex") else splice(kv, s0, s1, parts)
                fit_s = round(time.time() - t1, 1)
            kept = kv2[0][0].shape[2]
            pos0 = kept if c.get("reindex") else end_v
            lp_iter = extend(model, kv2, bias, cont, pos0, args.chunk)
        res = score(lp_iter, ref, cont)
        res.update(kept_tokens=kept, span_tokens=s1 - s0, removed=end_v - kept, run_s=round(time.time() - t1, 1))
        if fit_s is not None:
            res["fit_s"] = fit_s
        return res

    for c in conds:
        if c["span"] not in spans:
            continue
        s0, s1 = spans[c["span"]]
        for attempt in (0, 1):                            # one retry after an out-of-memory, with half the chunk
            try:
                out["conds"][c["name"]] = run_condition(c, s0, s1)
                break
            except FloatingPointError as e:               # recorded; shows up as a missing value in the summary
                out["conds"][c["name"]] = {"error": str(e)}
                print(f"  {c['name']}: {e}", flush=True)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if attempt == 1:
                    out["conds"][c["name"]] = {"error": "out of GPU memory"}
                    print(f"  {c['name']}: out of GPU memory", flush=True)
                else:
                    args.chunk = max(32, args.chunk // 2)
        torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------------------------- free generation
_BOX = re.compile(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")
_NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_OPT = re.compile(r"\(([A-E])\)|\b(?:option|choice|answer is)\s*\(?([A-E])\b")
_TUP = re.compile(rf"\(\s*({_NUM})\s*,\s*({_NUM})\s*(?:,\s*({_NUM})\s*)?\)")
_FRAC = re.compile(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}")
_SCI = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:[eE]|(?:x|×|\\times)\s*10\s*\^\s*\{?)\s*(-?\d+)\}?")


def _num(x):
    return float(x.replace(",", ""))


def final_answer(text, tail=600):
    """Final answer of a reasoning text as a comparable key, or None. \\boxed{} if present, else the last part of
    the text: an option letter if one appears, otherwise whichever tuple or number comes last (1.2 x 10^17 and
    1.2e17 count as one number). Keys: ('opt', 'D'), ('tup', (1.0, 7.0)), ('num', -9.0) or ('text', 'tuesday').
    The same rule is applied to every condition, so its errors do not favour one condition."""
    if not text:
        return None
    boxed = _BOX.findall(text)
    s = boxed[-1] if boxed else text[-tail:]
    s = _FRAC.sub(lambda m: str(int(m.group(1)) / int(m.group(2))), s)
    s = _SCI.sub(lambda m: repr(float(m.group(1)) * 10.0 ** int(m.group(2))), s)
    opts = [a or b for a, b in _OPT.findall(s)]
    if opts:
        return ("opt", opts[-1])
    cands = [(m.end(), ("tup", tuple(_num(x) for x in m.groups() if x))) for m in _TUP.finditer(s)]
    cands += [(m.end(), ("num", _num(m.group()))) for m in re.finditer(rf"{_NUM}(?:[eE][-+]?\d+)?", s)]
    if cands:                                             # last one wins; a tuple beats the number it ends with
        end = max(e for e, _ in cands)
        last = [k for e, k in cands if e >= end - 1]
        return next((k for k in last if k[0] == "tup"), last[-1])
    if boxed:
        return ("text", re.sub(r"[^a-z0-9]+", " ", s.lower()).replace("text ", "").strip())
    return None


def same_answer(a, b):
    """Numbers within 1% (or 1e-6), tuples elementwise, options exactly, text by character similarity >= 0.85."""
    if a is None or b is None or a[0] != b[0]:
        return False
    def close(x, y):                                      # integers exactly (112 != 113), decimals within 1%
        if float(x).is_integer() and float(y).is_integer() and max(abs(x), abs(y)) < 1e9:
            return x == y
        return math.isclose(x, y, rel_tol=1e-2, abs_tol=1e-30)
    if a[0] == "num":
        return close(a[1], b[1])
    if a[0] == "tup":
        return len(a[1]) == len(b[1]) and all(close(x, y) for x, y in zip(a[1], b[1]))
    if a[0] == "text":
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a[1], b[1]).ratio() >= 0.85
    return a[1] == b[1]


def _sentences(text):
    return [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 20]


def _ngrams(text, n=8):
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


@torch.no_grad()
def sample_from(model, kv, bias, first_id, pos, S, max_new, eos, seed, log=None, every=256):
    """Sample S continuations from an (edited) cache. first_id at logical position pos is fed first.
    log: prefix for a progress line every `every` steps (None = silent)."""
    t0 = time.time()
    dev = model.get_input_embeddings().weight.device
    cache = make_cache(kv, batch=S)
    cpos = kv[0][0].shape[2]
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.full((S, 1), first_id, device=dev)
    toks = torch.zeros(S, 0, dtype=torch.long, device=dev)
    done = torch.zeros(S, dtype=torch.bool, device=dev)
    T, top_p, top_k = config.SAMPLING["temperature"], config.SAMPLING["top_p"], config.SAMPLING["top_k"]
    STATE.update(on=True, bias=bias)
    try:
        for _ in range(max_new):
            o = model(input_ids=x, past_key_values=cache, use_cache=True,
                      position_ids=torch.full((S, 1), pos, device=dev), cache_position=torch.tensor([cpos], device=dev))
            logits = o.logits[:, -1].float().to(dev) / T    # lm_head may sit on another GPU
            v, i = logits.topk(top_k, -1)
            p = v.softmax(-1)
            p[(p.cumsum(-1) - p) > top_p] = 0
            nxt = i.gather(1, torch.multinomial(p / p.sum(-1, keepdim=True), 1, generator=g))
            nxt[done] = eos[0]
            toks = torch.cat([toks, nxt], 1)
            done |= torch.isin(nxt[:, 0], torch.tensor(eos, device=dev))
            if bool(done.all()):
                break
            if log and toks.shape[1] % every == 0:
                dt = time.time() - t0
                print(f"    {log}: {toks.shape[1]}/{max_new} steps, {dt:.0f}s ({toks.shape[1] / dt:.1f} steps/s), "
                      f"finished {int(done.sum())}/{S}", flush=True)
            x, pos, cpos = nxt, pos + 1, cpos + 1
    finally:
        STATE.update(on=False, bias=None)
    return toks.cpu(), done.cpu()


GEN_CONDS = ("full", "textdel", "am_b_8", "random:textdel", "random:am_b_8")


def spread(segs, k):
    """Up to k segments, taken round-robin over traces so a few long traces do not dominate."""
    by = {}
    for s in segs:
        by.setdefault(s["trace_id"], []).append(s)
    out, i = [], 0
    while len(out) < k and any(i < len(v) for v in by.values()):
        out += [v[i] for v in by.values() if i < len(v)][:k - len(out)]
        i += 1
    return out


def generate(model, rope, tok, segs, trs, args, out_path):
    """Free generation from the end of the verdict, S samples per condition, run to the final answer.
    Failed (human) span vs a same-length span just before it with no labelled target ("random"), each removed from
    the text (textdel, Feng et al.) or compacted 8x (am_b_8). No gold answers exist for these traces, so answers are
    compared with the trace's own final answer and with the majority answer of the full-cache samples."""
    done_keys = {json.loads(l)["key"] for l in open(out_path, encoding="utf-8")} if out_path.exists() else set()
    eos = [t for t in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(t, int) and t >= 0]
    has_answer = {t for t, tr in trs.items() if final_answer(tr["reasoning"]) is not None}   # else nothing to compare
    for seg in spread([s for s in segs if "random" in s["spans"] and s["trace_id"] in has_answer], args.gen_segments):
        key = f"{seg['trace_id']}:{seg['v']}"
        if key in done_keys:
            continue
        t0 = time.time()
        tr = trs[seg["trace_id"]]
        end_v = seg["end_v"]
        P = seg["ids"][:end_v]
        max_new = min(args.gen_max, max(1024, 2 * seg["rest"]))   # the original needed `rest` tokens to finish
        print(f"gen {key}: prefix {end_v} tokens, up to {max_new} new tokens per sample", flush=True)
        spans = {"": seg["spans"]["human"], "random:": seg["spans"]["random"]}
        row = {"key": key, "trace_id": seg["trace_id"], "v": seg["v"], "near": seg["near"], "end_v": end_v,
               "rest": seg["rest"], "max_new": max_new, "spans": {k.rstrip(":") or "human": list(v) for k, v in spans.items()},
               "orig_answer": final_answer(tr["reasoning"]), "orig_tail": tr["reasoning"][-2000:], "conds": {}}
        cap = QCapture(model, min(s0 for s0, _ in spans.values()), end_v - 1)   # cache P[:-1]; P[-1] fed first
        t1 = time.time()
        try:
            kv = prefill(model, P[:-1], args.chunk, cap)
        finally:
            cap.remove()
        print(f"  {key}: prefill {len(P) - 1} tokens in {time.time() - t1:.1f}s", flush=True)
        for name in args.gen_conds:
            try:
                row["conds"][name] = _gen_condition(model, rope, tok, kv, cap, P, spans, end_v, max_new, eos, key,
                                                    name, args)
            except torch.OutOfMemoryError:                # e.g. the longest prefixes on T4s: record and go on
                row.setdefault("errors", {})[name] = "out of GPU memory"
                print(f"  {key} {name}: out of GPU memory", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"gen {key} ({time.time() - t0:.0f}s, orig {row['orig_answer']}): " +
              ", ".join(f"{k}: {[s['answer'] for s in v]}" for k, v in row["conds"].items()), flush=True)


def _gen_condition(model, rope, tok, kv, cap, P, spans, end_v, max_new, eos, key, name, args):
    """One free-generation condition: build the (edited) cache, sample, and describe each sample."""
    pre, how = name.split(":") if ":" in name else ("", name)
    s0, s1 = spans[pre + ":" if pre else ""] if how != "full" else (0, 0)
    pos, t1 = end_v - 1, time.time()
    if how == "textdel":
        P2 = P[:s0] + P[s1:]
        kv2, bias, pos = prefill(model, P2[:-1], args.chunk), None, len(P2) - 1
    elif how == "full":
        kv2, bias = kv, None
    elif how == "drop":
        kv2, bias = splice(kv, s0, s1, [(None, None, None)] * len(kv))
    else:
        kv2, bias = _fit_b8(model, rope, kv, cap, s0, s1, end_v - 1, args)
    print(f"  {key} {name}: cache ready in {time.time() - t1:.1f}s (edit / fit / re-prefill)", flush=True)
    t1 = time.time()
    toks, fin = sample_from(model, kv2, bias, P[-1], pos, args.gen_samples, max_new, eos,
                            seed=zlib.crc32(key.encode()), log=f"{key} {name}")
    del kv2
    dt = time.time() - t1
    print(f"  {key} {name}: {toks.shape[1]} steps x {args.gen_samples} samples in {dt:.0f}s "
          f"({toks.shape[1] / max(dt, 1e-9):.1f} steps/s), finished {int(fin.sum())}/{len(fin)}", flush=True)
    span_grams = _ngrams(seg_text(tok, P[s0:s1])) if how != "full" else set()
    samples = []
    for t, f in zip(toks, fin):
        text = tok.decode(t, skip_special_tokens=True)
        sents = _sentences(text)
        samples.append({"answer": final_answer(text), "tokens": int((~torch.isin(t, torch.tensor(eos))).sum()),
                        "finished": bool(f),
                        "loop": round(1 - len(set(sents)) / max(len(sents), 1), 3),
                        "rederive": round(len(span_grams & _ngrams(text)) / max(len(span_grams), 1), 3),
                        "text": text})
    return samples


def summarize_gen(path, out):
    """Per condition: answer agreement (with the trace's answer and with the full-cache majority), finished rate,
    tokens, loop and re-derivation rates; paired differences vs full and failed-vs-control, trace-bootstrap CIs."""
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    groups = np.array([r["trace_id"] for r in rows])
    names = [c for c in GEN_CONDS + ("drop", "random:drop") if any(c in r["conds"] for r in rows)]

    for r in rows:                                        # re-extract answers from the saved text (rule may change)
        r["orig_key"] = final_answer(r.get("orig_tail", ""))
        for S in r["conds"].values():
            for smp in S:
                smp["key"] = final_answer(smp.get("text", ""))

    def per_row(r, name):
        S = r["conds"].get(name)
        if not S:
            return None
        full = [s["key"] for s in r["conds"].get("full", []) if s["key"] is not None]
        maj = max(full, key=lambda a: sum(same_answer(a, b) for b in full)) if full else None
        m = lambda f: float(np.mean([f(s) for s in S]))
        return {"agree_orig": m(lambda s: same_answer(s["key"], r["orig_key"])),
                "agree_full_majority": m(lambda s: same_answer(s["key"], maj)),
                "answered": m(lambda s: s["key"] is not None), "finished": m(lambda s: s["finished"]),
                "tokens": m(lambda s: s["tokens"]), "loop": m(lambda s: s["loop"]), "rederive": m(lambda s: s["rederive"])}

    metrics = ("agree_orig", "agree_full_majority", "answered", "finished", "tokens", "loop", "rederive")
    col = lambda name, k: np.array([np.nan if per_row(r, name) is None else per_row(r, name)[k] for r in rows])
    rep = {"segments": len(rows), "traces": int(len(set(groups))),
           "samples_per_condition": max((len(r["conds"].get("full", [])) for r in rows), default=0),
           "errors": sum(len(r.get("errors", {})) for r in rows), "conditions": {}, "paired": {}}
    for nm in names:
        rep["conditions"][nm] = {k: round(float(np.nanmean(col(nm, k))), 3) for k in metrics}

    def paired(a, b, k):
        xa, xb = col(a, k), col(b, k)
        ok = ~np.isnan(xa) & ~np.isnan(xb)
        if not ok.any():
            return None
        d = xa[ok] - xb[ok]
        return {"diff": round(float(d.mean()), 4), "CI95": boot_ci(d, groups[ok], digits=4), "n": int(ok.sum())}

    pairs = [(c, "full") for c in names if c != "full"] + [("textdel", "random:textdel"), ("am_b_8", "random:am_b_8")]
    for a, b in pairs:
        if a in names and b in names:
            rep["paired"][f"{a} - {b}"] = {k: paired(a, b, k) for k in metrics}
    rep["note"] = ("Feng et al. predict that removing failed attempts helps: vs full, fewer tokens / loops at equal or "
                   "better answer agreement. Failed-minus-random isolates whether the failed span matters; without "
                   "gold answers, agree_orig only says whether the model reaches the answer it originally reached.")
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")

    print(f"{rep['segments']} segments from {rep['traces']} traces, {rep['samples_per_condition']} samples each\n")
    print("| condition | " + " | ".join(metrics) + " |")
    print("|---|" + "---|" * len(metrics))
    for nm, d in rep["conditions"].items():
        print(f"| {nm} | " + " | ".join(str(d[k]) for k in metrics) + " |")
    print("\nPaired differences (mean, trace-bootstrap 95% CI):")
    for pk, d in rep["paired"].items():
        print(f"  {pk}: " + "; ".join(f"{k} {v['diff']} {v['CI95']}" for k, v in d.items() if v))
    print(f"\nfull summary -> {out}")


def seg_text(tok, ids):
    return tok.decode(ids, skip_special_tokens=True)


def _fit_b8(model, rope, kv, cap, s0, s1, end_v, args):
    """Primary AM fit (queries b) on a prefix cache that ends at position end_v - 1."""
    G = model.config.num_attention_heads // model.config.num_key_value_heads
    algo = make_algorithm("hak")
    m = max(1, math.ceil((s1 - s0) / 8))
    parts = [fit_span(K, V, proxy_queries(rope, cap, l, s0, s1, end_v, "b", G, args.max_q, K.device),
                      s0, s1, m, "hak", algo, args.max_q) for l, (K, V) in enumerate(kv)]
    return splice(kv, s0, s1, parts)


# ----------------------------------------------------------------------------------------------- summary and gates
def summarize(path, out):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r.get("conds")]
    anchor_path = path.with_name(path.stem + "_anchor.jsonl")
    n_overlap = 0
    if anchor_path.exists():                              # anchor controls live in their own file, keyed like rows
        anchors = {a["key"]: a for a in map(json.loads, open(anchor_path, encoding="utf-8")) if a.get("conds")}
        for r in rows:
            a = anchors.get(r["key"])
            if a is None:
                continue
            if a["spans"]["anchor"][0] < r["end_v"]:      # run-2 anchors could reach back over the verdict: unusable
                n_overlap += 1
                continue
            r["conds"].update(a["conds"])
    groups = np.array([r["trace_id"] for r in rows])
    names = sorted({k for r in rows for k in r["conds"]})
    rep = {"segments": len(rows), "traces": int(len(set(groups))), "conditions": {},
           "anchors_dropped_overlapping_verdict": n_overlap}

    def col(name, metric):
        if metric == "kl100":                             # KL per 100 removed tokens: compares spans of different size
            return np.array([r["conds"].get(name, {}).get("kl", np.nan) * 100 /
                             max(r["conds"].get(name, {}).get("removed", 0), 1) for r in rows], float)
        return np.array([r["conds"].get(name, {}).get(metric, np.nan) for r in rows], float)

    for nm in names:
        d = {}
        for metric in ("kl", "kl100", "top1", "dnll"):
            x = col(nm, metric)
            ok = ~np.isnan(x)
            d[metric] = round(float(x[ok].mean()), 4) if ok.any() else None
            d[metric + "_CI95"] = boot_ci(x[ok], groups[ok], digits=5) if ok.any() else None
        bins = np.array([r["conds"][nm]["kl_bins"] for r in rows if "kl_bins" in r["conds"].get(nm, {})], float)
        d["kl_by_distance"] = {f"{a}-{b}": (None if not len(bins) or np.isnan(bins[:, i]).all()
                                            else round(float(np.nanmean(bins[:, i])), 4))
                               for i, (a, b) in enumerate(zip(BINS, BINS[1:] + ("end",)))}
        d["errors"] = sum("error" in r["conds"].get(nm, {}) for r in rows)
        d["n"] = int((~np.isnan(col(nm, "kl"))).sum())
        d["removed_tokens_mean"] = round(float(np.nanmean(col(nm, "removed"))), 1)
        rep["conditions"][nm] = d

    def paired(a, b, metric="kl"):                        # mean(a - b) with trace-bootstrap CI, on segments having both
        xa, xb = col(a, metric), col(b, metric)
        ok = ~np.isnan(xa) & ~np.isnan(xb)
        if not ok.any():
            return None
        diff = xa[ok] - xb[ok]
        ci = boot_ci(diff, groups[ok], digits=None)       # decisions use the unrounded interval
        return {"diff": float(diff.mean()), "CI95": ci, "n": int(ok.sum()), "n_missing": int((~ok).sum())}

    primary_kl = rep["conditions"].get(PRIMARY, {}).get("kl")
    margin = NI_MARGIN * primary_kl if primary_kl else 0.0

    def verdict(p, want):
        """positive: a > b (CI above 0). noninferior: a - b < margin (CI upper end below the pre-set margin)."""
        if p is None:
            return "n/a"
        lo, hi = p["CI95"]
        if want == "positive":
            return "PASS" if lo > 0 else "FAIL"
        return "PASS" if hi < margin else "FAIL"

    g = {"noninferiority_margin_kl": margin}
    g["G3a_topmass8_minus_am"] = paired("topmass_8", PRIMARY)
    g["G3a_drop_minus_am"] = paired("drop", PRIMARY)
    va = [verdict(g["G3a_topmass8_minus_am"], "positive"), verdict(g["G3a_drop_minus_am"], "positive")]
    g["G3a"] = "n/a" if "n/a" in va else ("PASS" if va == ["PASS", "PASS"] else "FAIL")
    g["G3b_human_minus_random"] = paired(PRIMARY, "random:am_b_8")
    g["G3b"] = verdict(g["G3b_human_minus_random"], "noninferior")
    # The random span lies further from the verdict than the human span; the anchor control is equally recent
    g["G3b_anchor_human_minus_anchor"] = paired(PRIMARY, "anchor:am_b_8")
    g["G3b_anchor"] = verdict(g["G3b_anchor_human_minus_anchor"], "noninferior")
    g["G3c_attn_minus_human"] = paired("attn:am_b_8", PRIMARY)
    g["G3c"] = verdict(g["G3c_attn_minus_human"], "noninferior")
    # Spans differ in size (the attn span is usually shorter), so also compare KL per 100 removed tokens (info only)
    g["info_kl100_attn_minus_human"] = paired("attn:am_b_8", PRIMARY, "kl100")
    g["info_kl100_human_minus_anchor"] = paired(PRIMARY, "anchor:am_b_8", "kl100")
    g["info_kl100_drop_human_minus_anchor"] = paired("drop", "anchor:drop", "kl100")
    g["KILL_topmass4_minus_amoracle4"] = paired("topmass_4", "am_oracle_4")
    vk = verdict(g["KILL_topmass4_minus_amoracle4"], "positive")
    g["KILL"] = {"n/a": "n/a (topmass_4 or am_oracle_4 missing)", "PASS": "no (AM-oracle beats top-mass)"}.get(
        vk, "YES: oracle-fit AM does not beat top-mass at 4x")
    for k, v in g.items():
        if isinstance(v, dict):
            v["diff"], v["CI95"] = round(v["diff"], 5), [round(x, 5) for x in v["CI95"]]
    g["dnll_drop"] = rep["conditions"].get("drop", {}).get("dnll")
    g["dnll_textdel"] = rep["conditions"].get("textdel", {}).get("dnll")
    g["note"] = ("negative dNLL = the edited cache predicts the real continuation BETTER than the full cache "
                 "(cf. Feng et al. 2509.19284: removing failed branches can help)")
    rep["gates"] = g
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")

    print(f"{rep['segments']} segments from {rep['traces']} traces; "
          f"{n_overlap} anchor rows dropped (window overlapped the verdict)\n")
    print("| condition | n | KL | 95% CI | KL per 100 removed | top-1 | dNLL | removed tokens | errors |")
    print("|---|---|---|---|---|---|---|---|---|")
    for nm, d in rep["conditions"].items():
        print(f"| {nm} | {d['n']} | {d['kl']} | {d['kl_CI95']} | {d['kl100']} | {d['top1']} | {d['dnll']} | "
              f"{d['removed_tokens_mean']} | {d['errors']} |")
    print("\nKL by distance from the verdict (tokens):")
    for nm in ("drop", "textdel", "topmass_8", PRIMARY, "am_a_8", "am_oracle_8"):
        if nm in rep["conditions"]:
            print(f"  {nm}: {rep['conditions'][nm]['kl_by_distance']}")
    print("\nGates:")
    for k, v in g.items():
        print(f"  {k}: {v}")
    print(f"\nfull summary -> {out}")


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--select", help="target_select.py or target_rank.py JSON with per-verdict predictions (attn span)")
    ap.add_argument("--select-key", default="T1_attn_best_LOTO", help="which predictor in --select defines the attn span")
    ap.add_argument("--am-repo", default="am_repo", help="clone of github.com/adamzweiger/compaction")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--cont", type=int, default=1024, help="continuation tokens scored")
    ap.add_argument("--min-cont", type=int, default=256)
    ap.add_argument("--min-span", type=int, default=32)
    ap.add_argument("--max-span", type=int, default=2048)
    ap.add_argument("--max-q", type=int, default=4096, help="fit queries per KV head")
    ap.add_argument("--ratios", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--ridge-sweep", type=float, nargs="*", default=[], help="extra ridge lambdas for am_b_8")
    ap.add_argument("--limit", type=int, default=0, help="segments to run (0 = all)")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--generate", action="store_true", help="free-generation check instead of teacher forcing")
    ap.add_argument("--gen-segments", type=int, default=24, help="retractions, spread round-robin over traces")
    ap.add_argument("--gen-samples", type=int, default=8, help="samples per condition (decoded as one batch)")
    ap.add_argument("--gen-max", type=int, default=4096, help="cap on new tokens (also <= 2x what the original used)")
    ap.add_argument("--gen-conds", nargs="+", default=list(GEN_CONDS),
                    help="full, textdel, drop, am_b_8, each optionally prefixed random: (control span)")
    args = ap.parse_args()

    stem = Path(args.units).stem
    out_path = config.OUT_DIR / f"fidelity_{stem}.jsonl"
    if args.summarize and args.generate:
        summarize_gen(out_path.with_name(out_path.stem + "_gen.jsonl"),
                      config.OUT_DIR / f"fidelity_{stem}_gen_summary.json")
        return
    if args.summarize:
        summarize(out_path, config.OUT_DIR / f"fidelity_{stem}_summary.json")
        return

    from signals import load_model
    random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    load_am(Path(args.am_repo).resolve())
    install_attention()
    model, tok = load_model()
    rope = Rope(model)
    preds = {}
    if args.select:
        sel = json.loads(Path(args.select).read_text(encoding="utf-8"))
        preds = {(r["trace_id"], r["v"]): r[args.select_key] for r in sel.get("per_verdict", []) if args.select_key in r}
        if not preds:
            print("warning: --select has no per_verdict predictions; re-run target_select.py. No attn spans.")
    trs = {tr["trace_id"]: tr for tr in read_jsonl(args.units)}
    segs = [s for tr in trs.values() for s in segments(tr, tok, preds, args)]
    print(f"{len(segs)} segments (human spans {args.min_span}-{args.max_span} tokens, >= {args.min_cont} continuation)")
    if args.limit:
        segs = segs[:args.limit]
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.generate:
        generate(model, rope, tok, segs, trs, args, config.OUT_DIR / f"fidelity_{stem}_gen.jsonl")
        return

    conds = conditions(args.ratios, args.ridge_sweep)
    anchor_path = config.OUT_DIR / f"fidelity_{stem}_anchor.jsonl"
    keys_in = lambda p: {json.loads(l)["key"] for l in open(p, encoding="utf-8")} if p.exists() else set()
    done, done_anchor = keys_in(out_path), keys_in(anchor_path)
    print(f"{sum('anchor' in s for s in segs)} segments have an anchor control")
    for i, seg in enumerate(segs):
        key = f"{seg['trace_id']}:{seg['v']}"
        jobs = [] if key in done else [(seg, out_path)]
        if "anchor" in seg and key not in done_anchor:   # added after the first run: filled in for finished rows too
            jobs.append((seg["anchor"], anchor_path))
        for s, path in jobs:
            t0 = time.time()
            try:
                res = run_segment(model, rope, s, args, conds)
            except torch.OutOfMemoryError:                # e.g. the prefill of a long trace: record and move on
                torch.cuda.empty_cache()
                res = {"error": "out of GPU memory", "conds": {}}
            row = {"key": key, "trace_id": s["trace_id"], "v": s["v"], "end_v": s["end_v"], "n_cont": s["n_cont"],
                   "spans": {k: list(v) for k, v in s["spans"].items()}, **res}
            if path == out_path:
                row["near"] = seg["near"]
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            c = res["conds"]
            kl = lambda nm: c.get(nm, {}).get("kl", float("nan"))
            pre = "" if path == out_path else "anchor:"
            print(f"[{i + 1}/{len(segs)}] {key}{' (anchor)' if pre else ''}: {time.time() - t0:.0f}s | KL drop "
                  f"{kl(pre + 'drop'):.3f}  topmass_8 {kl(pre + 'topmass_8'):.3f}  am_b_8 {kl(pre + 'am_b_8'):.3f}"
                  + (f"  [{res['error']}]" if "error" in res else ""), flush=True)


if __name__ == "__main__":
    main()
