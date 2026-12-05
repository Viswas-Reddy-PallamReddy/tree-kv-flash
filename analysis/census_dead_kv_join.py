"""Characteristics of DEAD KV in tree search: evicted spans that never come back, compared with spans that do.

Joins the census spans (exact-prefix block replay at one GPU pool) with what the search logged about each node:
tree level, PRM score, rank among siblings, terminal / truncated, step length, duplicate of a sibling, on the chosen
answer path, subtree holds a correct answer, how and when it died (closed subtree vs abandoned at problem end).
All shares are BYTE-weighted (span tokens). "dead %" = share of the bin's evicted bytes that never come back.
Usage: python analysis/census_dead_kv_join.py [--out runs/e6/dead_kv.json]
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from common import is_equiv, last_boxed  # noqa: E402

E6 = ROOT / "runs" / "e6"
DATASETS = [  # (label, spans csv, run, GPU pool tokens)
    ("W1 MCTS", "rq1_w1_mcts_k4_spans.csv", "llama_3_2_3b_instruct_math500_mcts_k4", 8192),
    ("W1 BFS", "rq1_w1_bfs_k4_spans.csv", "llama_3_2_3b_instruct_math500_bfs_k4", 8192),
    ("hard MCTS", "rq1_s4h_spans.csv", "llama_3_2_3b_instruct_math500_l5_mcts_k8_hard", 18720),
    ("hard BFS", "rq1_w1b_bfs_k8_hard_spans.csv", "llama_3_2_3b_instruct_math500_l5_bfs_k8_hard", 8192),
]


def norm_step(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def load_tree(run):
    nodes, kids = {}, defaultdict(list)
    prob = {}
    for line in open(E6 / run / "events.jsonl"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        ev, p = e.get("ev"), e.get("problem")
        if ev == "problem_start":
            prob[p] = {"t0": e["t"], "gold": e.get("answer")}
        elif ev == "gen":
            k = (p, e["node"])
            nodes[k] = {"parent": e["parent"], "level": e["depth"], "terminal": bool(e.get("terminal")),
                        "trunc": e.get("finish_reason") == "length", "step_tok": e.get("completion_tokens") or 0,
                        "step": e.get("step", ""), "t_gen": e["t_end"], "prm": None, "t_close": None}
            kids[(p, e["parent"])].append(e["node"])
        elif ev == "prm":
            k = (p, e["cid"])
            if k in nodes:
                nodes[k]["prm"] = e.get("score")
        elif ev == "close":
            k = (p, e["node"])
            if k in nodes:
                nodes[k]["t_close"] = e["t"]
        elif ev == "vote":
            prob.setdefault(p, {}).update(correct=bool(e.get("correct")), best=e.get("best_node"))
        elif ev == "problem_end":
            prob.setdefault(p, {})["t1"] = e["t"]
    # derived: children, sibling rank by PRM, duplicate sibling, answer correctness, chosen path, subtree correct
    for (p, nid), n in nodes.items():
        n["n_kids"] = len(kids[(p, nid)])
        sib = [s for s in kids[(p, n["parent"])]]
        scores = sorted(((nodes[(p, s)]["prm"] or -1.0) for s in sib), reverse=True)
        n["sib_rank"] = scores.index(n["prm"] if n["prm"] is not None else -1.0) + 1
        n["n_sib"] = len(sib)
        txt = norm_step(n["step"])
        n["dup_sib"] = any(s != nid and norm_step(nodes[(p, s)]["step"]) == txt for s in sib)
        n["correct_ans"] = None
        if n["terminal"]:
            ans = last_boxed(n["step"])
            gold = prob.get(p, {}).get("gold")
            n["correct_ans"] = bool(ans is not None and gold is not None and is_equiv(ans, gold))
    on_path = set()
    for p, info in prob.items():
        b = info.get("best")
        while b is not None and (p, b) in nodes:
            on_path.add((p, b))
            b = nodes[(p, b)]["parent"]
        if b is not None:
            on_path.add((p, b))
    sub_ok = set()
    for (p, nid), n in nodes.items():
        if n["correct_ans"]:
            k = (p, nid)
            while k in nodes and k not in sub_ok:
                sub_ok.add(k)
                k = (p, nodes[k]["parent"])
            sub_ok.add(k)
    return nodes, prob, on_path, sub_ok


def load_spans(csv_name, run, pool):
    out = []
    for r in csv.DictReader(open(E6 / csv_name)):
        if r["run"] == run and int(r["pool_tokens"]) == pool:
            out.append(r)
    return out


def table(title, rows, key, order=None):
    """rows: (bin, tokens, dead). Prints share of evicted bytes and dead % per bin."""
    agg = defaultdict(lambda: [0.0, 0.0])
    for b, t, d in rows:
        agg[b][0] += t
        agg[b][1] += t * d
    tot = sum(v[0] for v in agg.values())
    keys = order or sorted(agg, key=lambda x: (str(type(x)), x))
    res = {}
    line = f"   {title:24s}"
    for b in keys:
        if b not in agg:
            continue
        t, d = agg[b]
        res[str(b)] = {"byte_share": t / tot, "dead_share": d / t if t else None}
        line += f" | {str(b)}: {t / tot:4.0%} of bytes, {d / t:4.0%} dead"
    print(line)
    return res


def bin_of(x, edges, labels):
    if x is None:
        return "n/a"
    for e, l in zip(edges, labels):
        if x < e:
            return l
    return labels[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(E6 / "dead_kv.json"))
    a = ap.parse_args()
    out = {}
    for label, f, run, pool in DATASETS:
        nodes, prob, on_path, sub_ok = load_tree(run)
        spans = load_spans(f, run, pool)
        R = []
        for r in spans:
            k = (r["problem"], r["node"])
            n = nodes.get(k)
            pi = prob.get(r["problem"], {})
            t_ev, t_dead = float(r["t_evict"]), float(r["t_dead"])
            t0, t1 = pi.get("t0", t_ev), pi.get("t1", t_dead)
            R.append({"tok": int(r["tokens"]), "dead": 1 - int(r["came_back"]), "n": n, "k": k,
                      "depth_tok": int(r["depth_tokens"]), "hit": int(r["hit_count"]), "idle": float(r["idle_age_s"]),
                      "rank_frac": (float(r["open_value_rank"]) / float(r["n_open"])) if r["n_open"] not in ("", "0") and r["open_value_rank"] != ""
                      else None, "closed_at_evict": r["closed"] == "True", "t_ev": t_ev, "t_dead": t_dead,
                      "phase": (t_ev - t0) / (t1 - t0) if t1 > t0 else None, "p_correct": pi.get("correct")})
        tot = sum(x["tok"] for x in R)
        dead_tok = sum(x["tok"] for x in R if x["dead"])
        print(f"\n=== {label}: {len(R)} evicted spans, {tot * 114695 / 1e9:.1f} GB evicted, "
              f"{dead_tok / tot:.1%} of evicted bytes never come back")
        o = out[label] = {"dead_byte_share": dead_tok / tot}

        # A. how the dead KV dies, and how long it lingers before the death signal
        cause = []
        zombie = []
        for x in R:
            if not x["dead"]:
                continue
            if x["t_ev"] >= x["t_dead"]:
                c = "already dead at eviction"
            elif x["n"] and x["n"]["t_close"] is not None and abs(x["n"]["t_close"] - x["t_dead"]) < 1e-3:
                c = "dies when its subtree closes"
            else:
                c = "abandoned (dies at problem end)"
            cause.append((c, x["tok"], 1))
            if x["t_dead"] > x["t_ev"]:
                zombie.append((x["t_dead"] - x["t_ev"], x["tok"]))
        agg = defaultdict(float)
        for c, t, _ in cause:
            agg[c] += t
        print("   A. death cause of dead bytes: " + ", ".join(f"{c} {v / dead_tok:.0%}" for c, v in sorted(agg.items())))
        zombie.sort()
        zt = sum(t for _, t in zombie)
        acc, qs = 0.0, {}
        for s, t in zombie:
            acc += t
            for q in (0.5, 0.9):
                if q not in qs and acc >= q * zt:
                    qs[q] = s
        print(f"      dead-but-not-yet-known time (eviction -> death signal), byte-weighted p50 {qs.get(0.5, 0):.0f} s, "
              f"p90 {qs.get(0.9, 0):.0f} s")
        o["death_cause"] = {c: v / dead_tok for c, v in agg.items()}
        o["zombie_s_p50_p90"] = [qs.get(0.5), qs.get(0.9)]

        # B-H. dead share by characteristic
        print("   B-H. by characteristic (share of evicted bytes in the bin, share of those bytes that are dead):")
        nn = lambda x, f, d=None: (x["n"] or {}).get(f, d)  # noqa: E731
        o["by"] = {
            "token offset": table("token offset", [(bin_of(x["depth_tok"], [512, 1024, 2048, 4096], ["<512", "512-1k", "1-2k", "2-4k", ">=4k"]), x["tok"], x["dead"]) for x in R], None,
                                  ["<512", "512-1k", "1-2k", "2-4k", ">=4k"]),
            "tree level": table("tree level", [(bin_of(nn(x, "level"), [2, 5, 10, 20], ["0-1", "2-4", "5-9", "10-19", ">=20"]), x["tok"], x["dead"]) for x in R], None,
                                ["0-1", "2-4", "5-9", "10-19", ">=20", "n/a"]),
            "node type": table("node type", [(("leaf, terminal" if nn(x, "terminal") else "leaf, open") if nn(x, "n_kids", 0) == 0 else "internal", x["tok"], x["dead"]) for x in R], None,
                               ["internal", "leaf, open", "leaf, terminal"]),
            "children": table("children", [(bin_of(nn(x, "n_kids", 0), [1, 4, 7], ["0", "1-3", "4-6", ">=7"]), x["tok"], x["dead"]) for x in R], None, ["0", "1-3", "4-6", ">=7"]),
            "PRM score": table("PRM score", [(bin_of(nn(x, "prm"), [0.2, 0.5, 0.8], ["<0.2", "0.2-0.5", "0.5-0.8", ">=0.8"]), x["tok"], x["dead"]) for x in R], None,
                               ["<0.2", "0.2-0.5", "0.5-0.8", ">=0.8", "n/a"]),
            "sibling rank (PRM)": table("sibling rank (PRM)", [(min(nn(x, "sib_rank", 0), 4) if x["n"] else "n/a", x["tok"], x["dead"]) for x in R], None, [1, 2, 3, 4, "n/a"]),
            "frontier rank": table("frontier rank", [(bin_of(x["rank_frac"], [0.1, 0.25, 0.5], ["top10%", "10-25%", "25-50%", "bottom50%"]), x["tok"], x["dead"]) for x in R], None,
                                   ["top10%", "10-25%", "25-50%", "bottom50%", "n/a"]),
            "duplicate of sibling": table("duplicate of sibling", [(bool(nn(x, "dup_sib", False)), x["tok"], x["dead"]) for x in R], None, [False, True]),
            "truncated step": table("truncated step", [(bool(nn(x, "trunc", False)), x["tok"], x["dead"]) for x in R], None, [False, True]),
            "step length": table("step length (tok)", [(bin_of(nn(x, "step_tok"), [32, 64, 128, 256], ["<32", "32-63", "64-127", "128-255", ">=256"]), x["tok"], x["dead"]) for x in R], None,
                                 ["<32", "32-63", "64-127", "128-255", ">=256", "n/a"]),
            "on chosen answer path": table("on chosen answer path", [(x["k"] in on_path, x["tok"], x["dead"]) for x in R], None, [False, True]),
            "subtree has correct ans": table("subtree has correct ans", [(x["k"] in sub_ok, x["tok"], x["dead"]) for x in R], None, [False, True]),
            "reuse before eviction": table("hits before eviction", [(bin_of(x["hit"], [1, 2, 5], ["0", "1", "2-4", ">=5"]), x["tok"], x["dead"]) for x in R], None, ["0", "1", "2-4", ">=5"]),
            "idle age": table("idle age at eviction", [(bin_of(x["idle"], [10, 30, 120], ["<10s", "10-30s", "30-120s", ">=120s"]), x["tok"], x["dead"]) for x in R], None,
                              ["<10s", "10-30s", "30-120s", ">=120s"]),
            "closed at eviction": table("closed at eviction", [(x["closed_at_evict"], x["tok"], x["dead"]) for x in R], None, [False, True]),
            "search phase": table("search phase at eviction", [(bin_of(x["phase"], [0.25, 0.5, 0.75], ["0-25%", "25-50%", "50-75%", "75-100%"]), x["tok"], x["dead"]) for x in R], None,
                                  ["0-25%", "25-50%", "50-75%", "75-100%", "n/a"]),
            "problem solved": table("problem solved", [(x["p_correct"], x["tok"], x["dead"]) for x in R], None, [False, True, None]),
        }
        # structural view: what the never-expanded leaves are (all nodes, not only evicted ones)
        lv = defaultdict(float)
        for k, n in nodes.items():
            typ = "internal" if n["n_kids"] else ("terminal answer" if n["terminal"] else
                                                   ("truncated" if n["trunc"] else "open, never expanded"))
            lv[typ] += n["step_tok"]
        T = sum(lv.values())
        dup = sum(n["step_tok"] for n in nodes.values() if n["dup_sib"]) / T
        print("   node tokens (all nodes): " + ", ".join(f"{k} {v / T:.0%}" for k, v in sorted(lv.items()))
              + f"; exact duplicate of a sibling {dup:.1%}")
        o["node_tokens"] = {k: v / T for k, v in lv.items()}
        o["dup_sibling_token_share"] = dup
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
