"""Node-level gold from ReasoningFlow, the unit used by signals.py, target_select.py and detect_probe.py.

A unit is one ReasoningFlow response node (roughly a sentence), so retractions inside a paragraph are kept.
Only retraction edges whose target comes before the verdict are kept (all of them in the human folders).

Usage: python rf_node_gold.py --folder v0_human_1 [--generator QwQ-32B]
Writes: data/units_rf_<folder>.jsonl, one trace per line:
  trace_id, generator, annotator, problem, reasoning, units [[char_start, char_end], ...],
  retractions [{"verdict_u", "target_u", "label"}]   (u = index into units)
"""
import argparse

import config
from common import write_jsonl
from rf_gold_analysis import load, retraction_edges


def convert(doc):
    nodes, edges = retraction_edges(doc)
    reasoning = doc["raw_text"]["response"].split("</think>", 1)[0]
    units = [[n["start"], n["end"]] for n in nodes if n["start"] < len(reasoning)]   # nodes are sorted by start
    rets = [{"verdict_u": e["di"], "target_u": e["si"], "label": e["label"]}
            for e in edges if e["si"] < e["di"] < len(units)]
    meta = doc.get("metadata", {})
    return {"trace_id": "rf_" + doc["doc_id"], "generator": meta.get("generator"), "annotator": meta.get("annotator"),
            "problem": doc["raw_text"]["question"], "reasoning": reasoning, "units": units, "retractions": rets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--generator", default=None)
    args = ap.parse_args()
    rows = [convert(d) for d in load(args.folder, args.generator).values()]
    out = config.DATA_DIR / f"units_rf_{args.folder}.jsonl"
    write_jsonl(out, rows)
    print(f"{len(rows)} traces, {sum(len(r['units']) for r in rows)} units, "
          f"{sum(len(r['retractions']) for r in rows)} retractions -> {out}")


if __name__ == "__main__":
    main()
