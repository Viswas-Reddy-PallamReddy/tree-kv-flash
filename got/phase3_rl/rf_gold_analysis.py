"""Phase 1 analyses that need no method: how far back retractions reach, and how good LLM labels are.

Works on ReasoningFlow node-level annotations directly (no paragraph splitting, so retractions inside one
paragraph are included). Retraction edges, as in reasoningflow_gold.py:
    plan:backtrack (source = abandoned plan), reflect:negative and validate:attack (source = rejected claim);
    the destination is the verdict.

1. Distance statistics per folder (and per generator), for gate G0 of the plan:
     node distance, character distance (and exact tokens with --tokenizer), paragraph distance,
     and "retractions between target and verdict": 0 means the target lies in the current attempt
     (no other verdict in between); 1 means one attempt back, and so on.
2. Agreement of every other v0 folder (second human, Gemini/GPT labels on the same 31 traces) with v0_human_1:
     verdict recall, target accuracy given a matched verdict (exact node and within W nodes), edge precision/recall,
     and a recency baseline (target = node just before the verdict) on the same matched verdicts.

Usage: python rf_gold_analysis.py [--tokenizer Qwen/QwQ-32B]
Writes: outputs/rf_gold_analysis.json
"""
import argparse
import json
import re

import config

RETRACT = {"plan:backtrack", "reflect:negative", "validate:attack"}
SILVER = "v1_llm_gemini-3.1-pro-preview"
GENERATORS = ["QwQ-32B", "DeepSeek-R1", "gpt-oss-120b", "DeepSeek-V3", "Qwen2.5-32B-Instruct"]
TOLERANCES = (0, 2, 5, 10)


def load(folder, generator=None):
    docs = {}
    for f in sorted((config.REASONINGFLOW_DIR / "data" / folder).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if generator and d.get("metadata", {}).get("generator", "").split("/")[-1] != generator:
            continue
        docs[d["doc_id"]] = d
    return docs


def response_nodes(doc):
    return sorted((n for n in doc["nodes"] if n.get("source") == "response"), key=lambda n: n["start"])


def retraction_edges(doc):
    nodes = response_nodes(doc)
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    out = []
    for e in doc["edges"]:
        s, d = e["source_node_id"], e["dest_node_id"]
        if e["label"] in RETRACT and s in idx and d in idx:
            out.append({"label": e["label"], "s": nodes[idx[s]], "d": nodes[idx[d]], "si": idx[s], "di": idx[d]})
    return nodes, out


def para_starts(text):
    return [0] + [m.end() for m in re.finditer(r"\n\s*\n", text)]


def para_of(starts, c):
    k = 0
    while k + 1 < len(starts) and starts[k + 1] <= c:
        k += 1
    return k


def quantiles(xs):
    if not xs:
        return None
    s = sorted(xs)
    pick = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"median": pick(0.5), "p75": pick(0.75), "p90": pick(0.9), "max": s[-1]}


def distance_stats(docs, tok=None):
    dn, dc, dt, dp = [], [], [], []
    back = {"0": 0, "1": 0, "2": 0, ">=3": 0}
    types, n, backward, adjacent, same_para, n_nodes = {}, 0, 0, 0, 0, 0
    for doc in docs.values():
        nodes, edges = retraction_edges(doc)
        n_nodes += len(nodes)
        response = doc["raw_text"]["response"]
        starts = para_starts(response.split("</think>", 1)[0])
        verdicts = sorted({e["di"] for e in edges})
        for e in edges:
            n += 1
            types[e["label"]] = types.get(e["label"], 0) + 1
            if e["si"] >= e["di"]:
                backward += 1
                continue
            dn.append(e["di"] - e["si"])
            dc.append(e["d"]["start"] - e["s"]["start"])
            if tok is not None:
                dt.append(len(tok(response[e["s"]["start"]:e["d"]["start"]], add_special_tokens=False)["input_ids"]))
            pd = para_of(starts, e["d"]["start"]) - para_of(starts, e["s"]["start"])
            dp.append(pd)
            same_para += pd == 0
            adjacent += e["di"] - e["si"] == 1
            k = sum(e["si"] < v < e["di"] for v in verdicts)
            back[">=3" if k >= 3 else str(k)] += 1
    m = max(len(dn), 1)
    return {"docs": len(docs), "response_nodes": n_nodes, "retraction_edges": n, "types": types,
            "target_not_before_verdict": backward,
            "node_distance": quantiles(dn), "char_distance": quantiles(dc),
            "token_distance": quantiles(dt) if dt else "pass --tokenizer (chars/4 is a rough estimate)",
            "paragraph_distance": quantiles(dp),
            "target_is_previous_node": round(adjacent / m, 3), "same_paragraph": round(same_para / m, 3),
            "retractions_between_target_and_verdict": {k: round(v / m, 3) for k, v in back.items()}}


def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def agreement(ref, hyp):
    """hyp scored against ref on the traces both cover; node positions are taken from ref's segmentation."""
    r_n = v_hit = h_n = h_hit = 0
    t_hit = {w: 0 for w in TOLERANCES}
    rec_hit = {w: 0 for w in TOLERANCES}
    for tid, rdoc in ref.items():
        if tid not in hyp:
            continue
        nodes, R = retraction_edges(rdoc)
        _, H = retraction_edges(hyp[tid])
        pos = lambda c: next((i for i, x in enumerate(nodes) if x["start"] <= c < x["end"]), -1)
        for e in R:
            r_n += 1
            same = [h for h in H if overlaps(h["d"], e["d"])]
            if not same:
                continue
            v_hit += 1
            gold = e["si"]
            for w in TOLERANCES:
                t_hit[w] += any(abs(pos(h["s"]["start"]) - gold) <= w for h in same)
                rec_hit[w] += abs((e["di"] - 1) - gold) <= w
        for h in H:
            h_n += 1
            h_hit += any(overlaps(e["d"], h["d"]) and overlaps(e["s"], h["s"]) for e in R)
    f = lambda a, b: round(a / b, 3) if b else None
    return {"ref_edges": r_n, "hyp_edges": h_n, "verdict_recall": f(v_hit, r_n),
            "edge_recall": f(t_hit[0], r_n), "edge_precision": f(h_hit, h_n),
            "target_acc_given_verdict": {f"W={w}": f(t_hit[w], v_hit) for w in TOLERANCES},
            "recency_target_acc_same_verdicts": {f"W={w}": f(rec_hit[w], v_hit) for w in TOLERANCES}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer for exact token distances, e.g. Qwen/QwQ-32B")
    args = ap.parse_args()
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    human = load("v0_human_1")
    report = {"distance": {"v0_human_1": distance_stats(human, tok),
                           "v0_human_2": distance_stats(load("v0_human_2"), tok)},
              "agreement_vs_v0_human_1": {}}
    for g in GENERATORS:
        report["distance"][f"{SILVER}:{g}"] = distance_stats(load(SILVER, g), tok)
    v0 = sorted(p.name for p in (config.REASONINGFLOW_DIR / "data").iterdir()
                if p.is_dir() and p.name.startswith("v0_") and p.name not in ("v0_human_1", "v0_raw_data"))
    for folder in v0:
        report["agreement_vs_v0_human_1"][folder] = agreement(human, load(folder))

    out = config.OUT_DIR / "rf_gold_analysis.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("| set | edges | median nodes | p90 nodes | p90 chars | in current attempt | >=3 attempts back |")
    print("|---|---|---|---|---|---|---|")
    for k, s in report["distance"].items():
        b = s["retractions_between_target_and_verdict"]
        print(f"| {k} | {s['retraction_edges']} | {s['node_distance']['median']} | {s['node_distance']['p90']} | "
              f"{s['char_distance']['p90']} | {b['0']:.0%} | {b['>=3']:.0%} |")
    print("\n| labels vs v0_human_1 | verdict recall | edge P | edge R | target acc W=0 | W=2 | recency W=0 |")
    print("|---|---|---|---|---|---|---|")
    for k, a in report["agreement_vs_v0_human_1"].items():
        t, r = a["target_acc_given_verdict"], a["recency_target_acc_same_verdicts"]
        print(f"| {k} | {a['verdict_recall']} | {a['edge_precision']} | {a['edge_recall']} | {t['W=0']} | "
              f"{t['W=2']} | {r['W=0']} |")
    print(f"\nfull report -> {out}")


if __name__ == "__main__":
    main()
