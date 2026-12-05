"""Convert existing E3 (PRM beam) and E2 (DeepConf) runs into the e6 trace format, so census_prefix_replay.py can replay them
and every workload yields the same per-eviction spans for the RL admission study.

E3 and E2 logged token COUNTS and lineage, not token ids. The adapter gives every generated token a unique pseudo-id
(hash of problem, branch, position), so block hashes follow the real lineage: a child shares exactly its parent's
blocks. Labelled "logical ids" -- retokenization effects and cross-problem system-prompt sharing are not modelled.
  E3: root = the chat head (prompt_tokens of an iteration-0 request); each candidate step is a node (parent = its
      beam); pruned / completed candidates are CLOSED at the select event (the controller's declared death).
  E2: root = the prompt; each trace is a child of the root, closed when it ends (completion or abort).

Usage: python census_adapt_beam_deepconf.py runs/e3/<run> [runs/e2/<run> ...] [--out runs/adapted]
"""
import argparse
import json
from pathlib import Path


def rows(p):
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def pid_ids(*key, n):
    base = hash(key) & 0x3FFFFFFF
    return [(base * 1_000_003 + i) & 0x7FFFFFFF for i in range(n)]


def adapt_e3(run, out):
    ev = list(rows(run / "events.jsonl"))
    E, N = [], []
    heads = {}
    for e in ev:
        if e["ev"] == "gen" and e.get("parent") == "root" and e["problem"] not in heads:
            heads[e["problem"]] = e["prompt_tokens"]
    for p, h in heads.items():
        N.append({"problem": p, "node": "n0", "parent": None, "depth": 0, "new_ids": pid_ids("head", p, n=h)})
    for e in ev:
        k = e["ev"]
        if k == "gen":
            par = "n0" if e["parent"] == "root" else e["parent"]
            N.append({"problem": e["problem"], "node": e["cid"], "parent": par, "depth": e.get("it", 0) + 1,
                      "new_ids": pid_ids(e["problem"], e["cid"], n=e["completion_tokens"] or 0)})
            E.append({"ev": "gen", "t": e["t_end"], "problem": e["problem"], "node": e["cid"], "parent": par,
                      "t_submit": e["t_submit"], "t_end": e["t_end"], "prompt_tokens": e["prompt_tokens"],
                      "cached_tokens": e.get("cached_tokens"), "completion_tokens": e["completion_tokens"]})
        elif k == "prm":
            E.append({"ev": "prm", "t": e["t"], "problem": e["problem"], "cid": e["cid"], "score": e["score"]})
        elif k == "select":
            for c in e.get("pruned", []) + e.get("completed", []):
                E.append({"ev": "close", "t": e["t"], "problem": e["problem"], "node": c, "terminal": True})
        elif k in ("problem_start", "problem_end"):
            E.append({"ev": k, "t": e["t"], "problem": e["problem"]})
    return E, N


def adapt_e2(run, out):
    ev = list(rows(run / "events.jsonl"))
    E, N = [], []
    tr = [e for e in ev if e["ev"] == "trace"]
    heads = {}
    for e in tr:
        heads[e["problem"]] = max(heads.get(e["problem"], 0), e.get("prompt_tokens") or 0)
    for p, h in heads.items():
        N.append({"problem": p, "node": "n0", "parent": None, "depth": 0, "new_ids": pid_ids("head", p, n=max(h, 1))})
    for e in tr:
        nid = f"t{e['trace']}"
        N.append({"problem": e["problem"], "node": nid, "parent": "n0", "depth": 1,
                  "new_ids": pid_ids(e["problem"], nid, n=e["n_tokens"])})
        E.append({"ev": "gen", "t": e["t_end"], "problem": e["problem"], "node": nid, "parent": "n0",
                  "t_submit": e["t_submit"], "t_end": e["t_end"], "prompt_tokens": heads[e["problem"]],
                  "cached_tokens": e.get("cached_tokens"), "completion_tokens": e["n_tokens"]})
        E.append({"ev": "close", "t": e["t_end"], "problem": e["problem"], "node": nid, "terminal": True})
    for e in ev:
        if e["ev"] in ("problem_start", "problem_end"):
            E.append({"ev": e["ev"], "t": e["t"], "problem": e["problem"]})
    return E, N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "runs" / "adapted"))
    a = ap.parse_args()
    for r in a.runs:
        run = Path(r)
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        kind = "e3" if "beams" in cfg else "e2" if "traces" in cfg else None
        if kind is None:
            raise SystemExit(f"{run}: not an E3 or E2 run (config.json has neither 'beams' nor 'traces')")
        E, N = (adapt_e3 if kind == "e3" else adapt_e2)(run, a.out)
        E.sort(key=lambda e: e["t"])
        od = Path(a.out) / f"{kind}_{run.name}"
        od.mkdir(parents=True, exist_ok=True)
        with open(od / "events.jsonl", "w", encoding="utf-8") as f:
            for e in E:
                f.write(json.dumps(e) + "\n")
        with open(od / "nodes.jsonl", "w", encoding="utf-8") as f:
            for n in N:
                f.write(json.dumps(n) + "\n")
        (od / "config.json").write_text(json.dumps({"source": str(run), "kind": kind, "ids": "logical pseudo-ids"}))
        print(f"{run.name}: {kind}, {sum(1 for e in E if e['ev'] == 'gen')} requests, {len(N)} nodes -> {od}")


if __name__ == "__main__":
    main()
