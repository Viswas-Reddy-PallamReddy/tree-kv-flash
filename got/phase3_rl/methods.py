"""Cheap tree-construction methods that need no GPU: M0, M1, M3, M6.

M0  locality baseline: a paragraph opening with a transition word retracts the most recent attempt.
M1  rules (Retro-Search-style markers + negative cues) + content anchoring for the retraction target
    + LCoT2Tree-style placement (a new attempt becomes a sibling of the retracted one).
M3  embedding similarity (ThinkProbe-style): low similarity to the previous paragraph = boundary,
    high similarity to an older paragraph = resume / retraction target. Needs sentence-transformers.
M6  entropy spikes: paragraphs whose max token entropy exceeds the trace's Tukey fence are branch points.
    Needs top_logprobs saved by generate_traces.py.

Usage:  python methods.py --traces data/traces_s2.jsonl --methods M0 M1 M3 M6
Writes: outputs/trees_<method>_<tracesname>.jsonl
"""
import argparse
import math
import re
from pathlib import Path

import config
from common import (ANSWER, CONTINUE, CREATE, RESUME, RETRACT, SETUP, VERIFY, FAILED_ABANDONED,
                    FAILED_REJECTED, RESUMED, UNKNOWN, USED, VERIFICATION, candidate_answer,
                    empty_tree, load_traces, write_jsonl)

TRANSITION = ("wait", "alternatively", "but", "hmm", "however", "actually", "hold on", "no,", "no.",
              "not sure", "going back", "another", "oh,", "oops")
NEW_APPROACH = ("alternatively", "another approach", "another way", "let me try", "let's try", "instead",
                "maybe i should", "perhaps i should", "let me think differently", "a different approach",
                "let me approach", "let me consider another")
NEGATIVE = ("wrong", "mistake", "incorrect", "not correct", "isn't correct", "doesn't work", "does not work",
            "can't be", "cannot be", "contradict", "invalid", "not possible", "impossible", "that's not",
            "isn't right", "not right", "error", "miscalculat", "doesn't make sense", "not valid", "fails",
            "doesn't hold", "not true", "can't be right", "messed up")
VERIFY_CUES = ("let me check", "let me verify", "double-check", "double check", "verify", "to confirm",
               "sanity check", "let me confirm", "check again", "re-check", "recheck")
RESUME_CUES = ("going back to", "back to the", "return to", "returning to", "as before", "the earlier approach",
               "my first approach", "the first approach", "the original approach")


def _starts(text, words):
    t = text.lstrip().lower()
    return any(t.startswith(w) for w in words)


def _contains(text, words):
    t = text.lower()
    return any(w in t for w in words)


def is_answer(text):
    return "\\boxed" in text or "final answer" in text.lower()


_ANCHOR_RX = re.compile(r"-?\d+(?:\.\d+)?|[A-Z][a-z]{3,}|[a-z]{6,}")
_STOP = {"because", "therefore", "actually", "alternatively", "however", "should", "would", "number",
         "numbers", "answer", "problem", "approach", "maybe", "think", "let", "since", "something", "that's",
         "wrong", "correct", "mistake", "again", "first", "second", "another", "different", "instead",
         "wait", "then", "hmm", "let's", "hold", "actually", "however", "check"}


def anchors(text):
    """Distinctive tokens a verdict may name: numbers and long words (crude, by design)."""
    return {a.lower() for a in _ANCHOR_RX.findall(text) if a.lower() not in _STOP}


class TreeBuilder:
    """Keeps attempts as paragraph ranges. The verdict paragraph is not part of the attempt it retracts."""

    def __init__(self, trace, method):
        self.trace, self.tree = trace, empty_tree(trace.trace_id, method)
        self.cur = None

    def open(self, p, parent=None, status=UNKNOWN):
        a = {"id": len(self.tree["attempts"]), "start_p": p, "end_p": p, "parent": parent,
             "status": status, "retracted_by_p": None}
        self.tree["attempts"].append(a)
        self.cur = a
        return a

    def extend(self, p):
        if self.cur is None:
            self.open(p)
        self.cur["end_p"] = p

    def attempt_at(self, p):
        for a in reversed(self.tree["attempts"]):
            if a["start_p"] <= p <= a["end_p"]:
                return a
        return None

    def text_of(self, a):
        return "\n".join(par.text for par in self.trace.paragraphs[a["start_p"]:a["end_p"] + 1])

    def retract(self, verdict_p, target):
        if target is not None:
            target["status"] = FAILED_REJECTED
            target["retracted_by_p"] = verdict_p
            self.tree["retractions"].append({"verdict_p": verdict_p, "target_attempt": target["id"]})
        self.cur = None

    def finish(self):
        paras = self.trace.paragraphs
        ans_ps = [p.idx for p in paras if is_answer(p.text)]
        final = candidate_answer(paras[ans_ps[-1]].text) if ans_ps else None
        for a in self.tree["attempts"]:
            if a["status"] in (UNKNOWN, FAILED_ABANDONED) and final is not None:
                if any(candidate_answer(paras[i].text) == final for i in range(a["start_p"], a["end_p"] + 1)):
                    a["status"] = USED
        if ans_ps:
            last = self.attempt_at(ans_ps[-1])
            if last is not None and last["status"] != VERIFICATION:
                last["status"] = USED
        return self.tree


def build_m0(trace):
    b = TreeBuilder(trace, "M0")
    pending_new = False
    for par in trace.paragraphs:
        p = par.idx
        if p == 0:
            b.tree["events"].append({"p": p, "event": SETUP})
            b.open(p)
            continue
        if _starts(par.text, TRANSITION) and b.cur is not None:
            b.tree["events"].append({"p": p, "event": RETRACT})
            b.retract(p, b.cur)
            pending_new = True
            continue
        # a second transition right after a verdict ("Wait ... wrong." then "Alternatively, ...") opens the new attempt
        if pending_new or b.cur is None:
            prev = b.tree["attempts"][-1] if b.tree["attempts"] else None
            b.open(p, parent=prev["parent"] if prev else None)
            b.tree["events"].append({"p": p, "event": CREATE})
            pending_new = False
        else:
            b.extend(p)
            b.tree["events"].append({"p": p, "event": ANSWER if is_answer(par.text) else CONTINUE})
    return b.finish()


def classify_m1(text, answered):
    if is_answer(text):
        return ANSWER
    if _starts(text, TRANSITION) and _contains(text, NEGATIVE):
        return RETRACT
    if _contains(text, RESUME_CUES):
        return RESUME
    if _starts(text, NEW_APPROACH):
        return CREATE
    if _contains(text, VERIFY_CUES) and (answered or _starts(text, TRANSITION)):
        return VERIFY
    return CONTINUE


def anchor_target(b, verdict_text, candidates):
    """Most recent attempt sharing the most anchor tokens with the verdict; None if nothing overlaps."""
    va = anchors(verdict_text)
    best, best_score = None, 0
    for a in reversed(candidates):
        s = len(va & anchors(b.text_of(a)))
        if s > best_score:
            best, best_score = a, s
    return best


def build_m1(trace):
    b = TreeBuilder(trace, "M1")
    answered, pending_parent, need_new = False, None, False
    for par in trace.paragraphs:
        p = par.idx
        if p == 0:
            b.tree["events"].append({"p": p, "event": SETUP})
            b.open(p)
            continue
        ev = classify_m1(par.text, answered)
        closed = [a for a in b.tree["attempts"] if a["end_p"] < p]
        if ev == RETRACT:
            target = anchor_target(b, par.text, closed[-6:]) or b.cur or (closed[-1] if closed else None)
            b.retract(p, target)
            pending_parent = target["parent"] if target else None      # LCoT2Tree: new attempt is a sibling
            need_new = True
        elif ev == RESUME:
            old = anchor_target(b, par.text, closed)
            if old is not None:
                old["status"] = RESUMED
            b.open(p, parent=old["id"] if old else None)
            need_new = False
        elif ev == CREATE:
            if b.cur is not None and b.cur["status"] == UNKNOWN:
                b.cur["status"] = FAILED_ABANDONED
            parent = b.cur["parent"] if b.cur else pending_parent
            b.open(p, parent=parent)
            need_new = False
        elif ev == VERIFY:
            b.open(p, parent=b.cur["id"] if b.cur else None, status=VERIFICATION)
            need_new = False
        else:  # CONTINUE or ANSWER
            if need_new or b.cur is None:
                b.open(p, parent=pending_parent)
                ev = CREATE if ev == CONTINUE else ev
                need_new = False
            else:
                b.extend(p)
            answered = answered or ev == ANSWER
        b.tree["events"].append({"p": p, "event": ev})
    return b.finish()


def _tukey_hi(xs):
    s = sorted(xs)
    if len(s) < 4:
        return float("inf")
    q1, q3 = s[len(s) // 4], s[(3 * len(s)) // 4]
    return q3 + 1.5 * (q3 - q1)


def _boundary_tree(trace, method, boundary_ps, resume_links=None):
    """Turn a set of boundary paragraphs into a tree: each boundary retracts the previous attempt,
    unless resume_links maps it to an older paragraph, in which case that attempt is the target."""
    resume_links = resume_links or {}
    b = TreeBuilder(trace, method)
    for par in trace.paragraphs:
        p = par.idx
        if p == 0:
            b.open(p)
            b.tree["events"].append({"p": p, "event": SETUP})
        elif p in boundary_ps:
            old_p = resume_links.get(p)
            target = b.attempt_at(old_p) if old_p is not None else b.cur
            b.retract(p, target)
            b.open(p, parent=target["parent"] if target else None)
            b.tree["events"].append({"p": p, "event": RETRACT})
        else:
            b.extend(p)
            b.tree["events"].append({"p": p, "event": ANSWER if is_answer(par.text) else CONTINUE})
    return b.finish()


def token_entropy(top_lps):
    """Lower-bound entropy (nats) from top-k log-probs; leftover probability mass is one extra bucket."""
    ps = [math.exp(lp) for lp in top_lps]
    rest = max(0.0, 1.0 - sum(ps))
    h = -sum(p * math.log(p) for p in ps if p > 0)
    return h - (rest * math.log(rest) if rest > 1e-12 else 0.0)


def build_m6(trace):
    if not trace.top_logprobs or not trace.token_ids:
        return None
    # token_char_end is saved by generate_traces.py: cumulative character end of each generated token
    ends = getattr(trace, "token_char_end", None)
    if not ends:
        return None
    ents = [token_entropy(t) for t in trace.top_logprobs]
    per_para = []
    j = 0
    for par in trace.paragraphs:
        mx = 0.0
        while j < len(ends) and ends[j] <= par.char_end:
            if ends[j] > par.char_start:
                mx = max(mx, ents[j])
            j += 1
        per_para.append(mx)
    fence = _tukey_hi(per_para)
    bps = {i for i, h in enumerate(per_para) if i > 0 and h > fence}
    tree = _boundary_tree(trace, "M6", bps)
    tree["para_max_entropy"] = per_para
    return tree


def build_m3(trace, encoder):
    texts = [p.text for p in trace.paragraphs]
    if len(texts) < 3:
        return _boundary_tree(trace, "M3", set())
    emb = encoder.encode(texts, normalize_embeddings=True)
    sims = [float(emb[i] @ emb[i - 1]) for i in range(1, len(texts))]
    cut = sorted(sims)[max(0, int(0.2 * len(sims)) - 1)]       # lowest 20% of adjacent similarities
    bps = {i for i in range(1, len(texts)) if sims[i - 1] <= cut}
    links = {}
    for i in bps:
        best_j, best = None, 0.65                                 # ThinkProbe revision-arc threshold
        for j in range(0, i - 2):
            s = float(emb[i] @ emb[j])
            if s > best:
                best_j, best = j, s
        if best_j is not None:
            links[i] = best_j
    return _boundary_tree(trace, "M3", bps, links)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--methods", nargs="+", default=["M0", "M1"])
    args = ap.parse_args()
    import json
    raw = {json.loads(l)["trace_id"]: json.loads(l) for l in open(args.traces, encoding="utf-8") if l.strip()}
    traces = load_traces(args.traces)
    for t in traces:
        t.token_char_end = raw[t.trace_id].get("token_char_end")
    encoder = None
    if "M3" in args.methods:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading MiniLM for M3 on {device}...", flush=True)
        encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    name = Path(args.traces).stem
    for m in args.methods:
        fn = {"M0": build_m0, "M1": build_m1, "M6": build_m6}.get(m)
        if m == "M3":
            trees = []
            for idx, t in enumerate(traces):
                if (idx + 1) % 25 == 0 or idx == len(traces) - 1:
                    print(f"  [M3] Processed trace {idx + 1}/{len(traces)}...", flush=True)
                trees.append(build_m3(t, encoder))
        else:
            trees = [fn(t) for t in traces]
        trees = [t for t in trees if t is not None]
        out = config.OUT_DIR / f"trees_{m}_{name}.jsonl"
        write_jsonl(out, trees)
        print(f"{m}: {len(trees)} trees -> {out}")


if __name__ == "__main__":
    main()
