"""One chart: drive lifetime as each lever is added (MCTS, 1 GB DRAM buffer), from pipeline.json and slc_sim.json.
No new numbers are made here."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_main_charts import BLUE, DARK, GREY, MUTED, ORANGE, TEAL, save  # noqa: F401

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
P = json.loads((E6 / "pipeline.json").read_text())
S = json.loads((E6 / "slc_sim.json").read_text())


def pipe(test, pol):
    return next(r for r in P if r["test"] == test and r["util"] == 0.8 and r["policy"] == pol)["life_yr"]


def slc(test, stream, S_GB, folding, pe):
    return next(r for r in S if r["test"] == test and r["stream"] == stream and r["S_GB"] == S_GB and r["folding"] == folding)[f"life_{pe}"]


steps = ["write-through\n(TLC)", "write-back\n(TLC)", "+ blind\nadmission", "+ SLC-resident KV,\nidle fold 60 s",
         "+ 'fold late'\nhint (pSLC 10k)", "+ 'fold late'\nhint (pSLC 30k)"]
fig, ax = plt.subplots(figsize=(14, 5.8))
for i, (test, name, col) in enumerate([("Llama-8B MCTS", "Llama-3.1-8B", BLUE), ("L3B MCTS", "Llama-3.2-3B", ORANGE)]):
    st = "blind admission p>=0.1"
    vals = [pipe(test, "write-through"), pipe(test, "write-back (alive)"), slc(test, st, 0, "TLC only", "30k"),
            slc(test, st, 16, "idle fold after 60 s", "30k"), slc(test, st, 16, "idle 60 s + 'fold late' hint (pred)", "10k"),
            slc(test, st, 16, "idle 60 s + 'fold late' hint (pred)", "30k")]
    x = np.arange(len(steps)) + (i - 0.5) * 0.38
    ax.bar(x, vals, 0.36, color=col, label=name)
    for xx, v in zip(x, vals):
        ax.text(xx, v + 0.8, f"{v:.1f}", ha="center", fontsize=11, color=DARK)
ax.axhline(5, color=GREY, ls="--", lw=1.5)
ax.text(-0.45, 5.8, "5-yr warranty", color=MUTED, fontsize=11)
ax.set_xticks(range(len(steps))); ax.set_xticklabels(steps, fontsize=12)
ax.set_ylabel("drive lifetime (years)")
ax.legend(loc="upper left")
save(fig, "stack_lifetime.png")
