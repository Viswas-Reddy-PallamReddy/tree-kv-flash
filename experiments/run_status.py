"""Progress of every run under runs/: problems done, branches, tokens, aborted / pruned share, accuracy, preemptions.

Usage: python run_status.py [runs/e2 ...]
"""
import json
import sys
from pathlib import Path

from common import RUNS, is_equiv


def rows(p):
    for line in open(p, encoding="utf-8"):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def last_metrics(d):
    p = d / "metrics.jsonl"
    if not p.exists():
        return {}
    first, last, peak = None, {}, 0.0
    for r in rows(p):
        if "error" not in r:
            first = first or r
            last = r
            peak = max(peak, r.get("kv_usage", 0.0))
    if not last:
        return {}
    # server counters are cumulative since the server started: report this run's share
    return {**last, "kv_peak": peak, "preemptions": last.get("preemptions", 0) - first.get("preemptions", 0)}


def main():
    roots = [Path(x) for x in sys.argv[1:]] or [RUNS]
    for ev in sorted(p for r in roots for p in r.rglob("events.jsonl")):
        d = ev.parent
        R = list(rows(ev))
        if not R:
            continue
        span = (max(r["t"] for r in R) - min(r["t"] for r in R)) / 3600
        done = sum(r["ev"] == "problem_end" for r in R)
        votes = [r for r in R if r["ev"] == "vote"]
        # re-grade with the current grader (fixes in orch_common apply to old runs too)
        regrade = lambda r: is_equiv(r.get("best", r.get("answer")), r.get("gold"))  # noqa: E731
        acc = sum(regrade(r) for r in votes) / len(votes) if votes else float("nan")
        m = last_metrics(d)
        line = f"{d.relative_to(RUNS) if RUNS in d.parents else d}: {done} problems, {span:.2f} h, accuracy {acc:.3f}"
        tr = [r for r in R if r["ev"] == "trace"]
        if tr:
            tok = sum(r["n_tokens"] for r in tr)
            ab = sum(r["n_tokens"] for r in tr if r["aborted"])
            line += (f" | {len(tr)} traces, {sum(r['aborted'] for r in tr)} aborted, {tok / 1e6:.2f} M tokens "
                     f"({ab / max(tok, 1):.0%} in aborted), {tok / max(span * 3600, 1):.0f} tok/s")
        gen = [r for r in R if r["ev"] == "gen"]
        if gen:
            sel = [r for r in R if r["ev"] == "select"]
            npr = sum(len(r["pruned"]) for r in sel)
            tok = sum(r["completion_tokens"] for r in gen)
            empty = sum(not (r.get("step") or "").strip() for r in gen)
            line += f" | {len(gen)} candidate steps, {npr} pruned, {tok / 1e6:.2f} M tokens, {empty} empty steps"
            if empty > 0.05 * len(gen):
                line += " [WARNING: many empty steps -- prompt/template bug?]"
        if m:
            line += (f" | server: preemptions {m.get('preemptions', 0):.0f}, KV peak {100 * m['kv_peak']:.0f}% "
                     f"(now {100 * m.get('kv_usage', 0):.0f}%)")
        print(line)


if __name__ == "__main__":
    main()
