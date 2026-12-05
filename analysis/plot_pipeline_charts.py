"""Charts for flash_pipeline.py results (runs/e6/pipeline.json) -> runs/e6/fig/pipeline_*.png. No new numbers are made."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_main_charts import BLUE, DARK, GREY, LIGHT, MUTED, ORANGE, TEAL, save  # noqa: F401  (style + palette)

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
ORDER = ["write-through", "write-back (alive)", "write-back + lifetime streams", "reuse-count filter",
         "KVLearn-style (equal recompute)", "blind admission (ours)", "fairness: blind + same memory", "oracle"]
NAME = {"fairness: blind + same memory": "blind admission + larger buffer"}
COL = {"write-through": GREY, "write-back (alive)": GREY, "write-back + lifetime streams": "#7FA3E0",
       "reuse-count filter": "#C9CED6", "KVLearn-style (equal recompute)": ORANGE, "blind admission (ours)": BLUE,
       "fairness: blind + same memory": "#1B4FB0", "oracle": TEAL}


def nand(R, util=0.8):
    tests = [("Llama-8B MCTS", "Llama-3.1-8B, MCTS"), ("L3B MCTS", "Llama-3.2-3B, MCTS")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), sharey=True)
    for ax, (t, title) in zip(axes, tests):
        rows = {r["policy"]: r for r in R if r["test"] == t and r["util"] == util}
        ys = list(range(len(ORDER)))[::-1]
        for y, name in zip(ys, ORDER):
            r = rows[name]
            ax.barh(y, r["host_GB"], color=COL[name], height=0.7)
            ax.barh(y, r["gc_GB"], left=r["host_GB"], color=COL[name], alpha=0.45, height=0.7, hatch="//")
            ax.text(r["NAND_GB"] + 3, y, f"{r['NAND_GB']:.0f} GB · {r['life_yr']:.1f} yr" +
                    (f" · +{r['lost_share']:.0%} recomp" if r["lost_share"] > 0.005 else ""), va="center", fontsize=11, color=DARK)
        ax.set_yticks(ys); ax.set_yticklabels([NAME.get(n, n) for n in ORDER], fontsize=12)
        ax.set_title(title, fontsize=15, color=DARK)
        ax.set_xlabel("NAND writes per run, GB (hatched = GC copies)")
        ax.set_xlim(0, max(r["NAND_GB"] for r in rows.values()) * 1.55)
    save(fig, "pipeline_nand.png")


def tradeoff(R, util=0.8):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, (t, title) in zip(axes, [("Llama-8B MCTS", "Llama-3.1-8B, MCTS"), ("L3B MCTS", "Llama-3.2-3B, MCTS")]):
        rows = {r["policy"]: r for r in R if r["test"] == t and r["util"] == util}
        for name in ORDER:
            r = rows[name]
            ax.scatter(r["restore_pct_B"], r["life_yr"], s=120, color=COL[name], edgecolor=DARK, zorder=3)
            dy = -14 if name == "write-back (alive)" else 4
            ax.annotate(NAME.get(name, name), (r["restore_pct_B"], r["life_yr"]), textcoords="offset points", xytext=(7, dy), fontsize=10, color=MUTED)
        ax.set_xlabel("restore time, % of GPU time (reload 25 GB/s)")
        ax.set_ylabel("drive lifetime (years)")
        ax.set_title(title, fontsize=15, color=DARK)
    save(fig, "pipeline_tradeoff.png")


if __name__ == "__main__":
    R = json.loads((E6 / "pipeline.json").read_text())
    nand(R)
    tradeoff(R)
