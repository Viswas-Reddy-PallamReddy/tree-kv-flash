"""Architecture-aware SSD admission for sliding-window hybrids (gemma-4) vs full attention (Llama).

A gemma-4 span's KV has two parts (bytes/token from the model configs, CONFIG-DERIVED, bf16):
  full-attention layers  needed again whenever the span comes back (any distance from the resume point)
  sliding-window layers  needed again only if the span comes back within W tokens of the resume point
    gemma-4-E4B: 42 layers, 7 full + 35 sliding, last 18 reuse earlier layers' KV -> stores 4 full + 20 sliding;
                 2 KV heads; head 512 (full) / 256 (sliding); W = 512
                 full 4*2*2*512*2 = 16,384 B/tok; sliding 20*2*2*256*2 = 40,960 B/tok
    gemma-4-12B: 48 layers, 8 full + 40 sliding; full: 1 KV head x 512 with K = V (one tensor ASSUMED);
                 sliding: 8 KV heads x 256; W = 1,024
                 full 8*1*512*2 = 8,192 B/tok; sliding 40*2*8*256*2 = 327,680 B/tok
    Llama-3.1-8B: full attention only, 131,072 B/tok
Input: census_prefix_replay_window.py spans (back_w512 / back_w1024 = returning tokens within the window of the resume point,
node_end_tokens). Policies (write-back through a 1 GB FIFO memory buffer, as admission_buffer_sim.py):
  layer-blind write-back      every alive span, full + sliding KV
  layer-aware write-back      full KV of every alive span; sliding KV only for spans in their node's last W tokens
  blind admission, layer-blind      P(ever reused) >= 0.1 (model trained on Llama-3B only), full + sliding
  blind admission, layer-aware      same, sliding KV only in the node's last W tokens
  oracle                      full KV of returning tokens + sliding KV of returning tokens within the window
Usage (from analysis/): ~/pkvenv/bin/python breakeven_sliding_window_split.py
"""
import csv
import json
import pickle

import numpy as np

from admission_buffer_sim import E6, simulate
from rl_cost_regimes import span_feats

ARCH = {"gemma-4-E4B": (16384, 40960, 512), "gemma-4-12B": (8192, 327680, 1024), "Llama-3.1-8B": (131072, 0, 0)}
RUNS = [("gemma-4-E4B", "MCTS", "gemma_4_e4b_it_math500_l5_mcts_k8_hard", "rq1_gemma_e4b_win_spans.csv", 96768),
        ("gemma-4-E4B", "best-first", "gemma_4_e4b_it_math500_l5_bfs_k8_hard", "rq1_gemma_e4b_win_spans.csv", 96768),
        ("gemma-4-12B", "MCTS", "gemma_4_12b_it_math500_l5_mcts_k8_hard", "rq1_gemma_12b_win_spans.csv", 28000),
        ("Llama-3.1-8B", "MCTS", "meta_llama_3_1_8b_instruct_math500_l5_mcts_k8_hard", "rq1_llama8b_spans.csv", 16384)]
BUF = 1e9


def load(csvf, run, pool):
    out = []
    for r in csv.DictReader(open(E6 / csvf)):
        if r["run"] != run or int(r["pool_tokens"]) != pool:
            continue
        out.append({"problem": r["problem"], "node": r["node"], "t_evict": float(r["t_evict"]), "te": float(r["t_evict"]),
                    "tokens": int(r["tokens"]), "came_back": int(r["came_back"]), "back": int(r["back_tokens"] or 0),
                    "w512": int(r.get("back_w512") or 0), "w1024": int(r.get("back_w1024") or 0),
                    "node_end": int(r.get("node_end_tokens") or 0), "depth_tokens": int(r["depth_tokens"]),
                    "pause_s": float(r["pause_s"] or 0), "t_dead": float(r["t_dead"])})
    return out


def main():
    m_l3b, _ = pickle.loads((E6 / "cache" / "blind_models.pkl").read_bytes())
    out = []
    print("bytes/token are config-derived; P(ever reused) from a model trained on Llama-3.2-3B traces only\n")
    print(f"{'model':13s} {'search':10s} {'policy':34s} {'SSD GB':>7s} {'of it sliding':>13s} {'life yr*':>8s} "
          f"{'full KV lost':>12s} {'window KV lost':>14s}")
    for model, search, run, csvf, pool in RUNS:
        full, slide, W = ARCH[model]
        spans = load(csvf, run, pool)
        if not spans:
            print(f"{model} {search}: no spans (run census first)")
            continue
        p = m_l3b.predict_proba(span_feats(run, spans))[:, 1]
        tok = np.array([s["tokens"] for s in spans], float)
        back = np.array([s["back"] * s["came_back"] for s in spans], float)
        wkey = "w512" if W == 512 else "w1024"
        backw = np.array([s.get(wkey, 0) * s["came_back"] for s in spans], float) if W else np.zeros(len(spans))
        alive = np.array([s["t_evict"] < s["t_dead"] for s in spans])
        tail = np.array([(s["node_end"] - (s["depth_tokens"] + s["tokens"])) < W for s in spans]) if W else np.zeros(len(spans), bool)
        ev_full, ev_slide = (tok * full).sum(), (tok * slide).sum()
        need_slide = (backw * slide).sum()
        pol = {
            "layer-blind write-back": (alive, alive),
            "layer-aware write-back": (alive, alive & tail),
            "blind admission, layer-blind": (alive & (p >= 0.1), alive & (p >= 0.1)),
            "blind admission, layer-aware (ours)": (alive & (p >= 0.1), alive & (p >= 0.1) & tail),
        }
        rows = []
        for name, (kf, ks) in pol.items():
            nbytes = np.where(kf, tok * full, 0) + np.where(ks, tok * slide, 0)
            r = simulate(spans, nbytes, np.ones(len(spans)), BUF, 1.0)
            slide_written = np.where(ks, tok * slide, 0).sum() / max(1.0, nbytes.sum())
            lost_full = (back * full)[~kf].sum() / max(1.0, (back * full).sum())
            lost_win = (backw * slide)[~ks].sum() / max(1.0, need_slide) if W else 0.0
            rows.append((name, r["ssd_GB"], slide_written, lost_full, lost_win))
        onb = back * full + backw * slide
        r = simulate(spans, onb, np.ones(len(spans)), BUF, 1.0)
        rows.append(("oracle", r["ssd_GB"], (backw * slide).sum() / max(1.0, onb.sum()), 0.0, 0.0))
        print(f"\n{model} {search}: evicted {(ev_full + ev_slide) / 1e9:.1f} GB, of it sliding-window "
              f"{ev_slide / max(1.0, ev_full + ev_slide):.0%}; sliding KV ever needed again "
              f"{need_slide / max(1.0, ev_slide):.1%} of the sliding KV evicted" if W else
              f"\n{model} {search}: evicted {ev_full / 1e9:.1f} GB, all full-attention")
        for name, gb, sw, lf, lw in rows:
            life = 6000 / ((gb / 40) * 365) if gb > 0 else float("inf")
            print(f"{model:13s} {search:10s} {name:34s} {gb:7.1f} {sw:13.0%} {life:8.1f} {lf:12.1%} {lw:14.1%}")
            out.append({"model": model, "search": search, "policy": name, "ssd_GB": gb, "sliding_share_written": sw,
                        "life_yr_waf1": life, "full_lost": lf, "window_lost": lw})
    (E6 / "arch_split.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\n-> {E6 / 'arch_split.json'}\n* endurance-workbook defaults (4 TB, 1,500 P/E, 1,000 problems/day), write amplification 1")


if __name__ == "__main__":
    main()
