"""Figures for the term paper. All numbers are copied from runs/e6/*.json outputs (see comments)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none",
})
BLUE, ORANGE, GREY, DARK, TEAL = "#2F6FB0", "#C8692A", "#B7BEC6", "#13212E", "#4C9A8A"

# Fig. 2: share of evicted live KV requested again, by search shape (LRU shared pool, 2-16 GB)
fig, ax = plt.subplots(figsize=(3.4, 1.55))
rows = [("Best-first", 2, 13), ("MCTS", 34, 37), ("Beam (survivors)", 99, 100), ("Best-of-N, step-wise", 99, 100)]
for i, (n, lo, hi) in enumerate(rows):
    ax.barh(i, hi, color=GREY, height=0.55)
    ax.barh(i, hi - lo if hi - lo > 1 else 1.2, left=lo if hi - lo > 1 else hi - 1.2, color=BLUE, height=0.55)
    ax.text(hi + 1.5, i, f"{lo}–{hi}%" if hi < 99 else "≈100%", va="center", fontsize=7)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.invert_yaxis()
ax.set_xlim(0, 115)
ax.set_xlabel("Evicted live KV requested again (%)")
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "fig_shapes.svg"))

# Fig. 3: fate of KV by tree level, Llama-3.1-8B MCTS, 4 GB pool, learned keep gate + write gate (theta=0.2)
# source: tiered.json, run "L8B MCTS", keep "learned", rule "ever>=0.2"
lv = ["L1", "L2", "L3", "L4", "L5", "L6+"]
hit = [37.1, 42.4, 29.3, 5.5, 0.4, 0.1]
wr = [0.0, 0.3, 7.3, 26.3, 4.0, 0.1]
dr = [0.0, 0.2, 0.7, 3.8, 53.8, 17.8 + 0.5 + 0.3]
ret = ["none evicted", "35%", "63%", "56%", "11%", "≈1%"]
fig, ax = plt.subplots(figsize=(3.4, 2.1))
y = range(len(lv))
ax.barh(y, hit, color=BLUE, height=0.6, label="served from fast memory")
ax.barh(y, wr, left=hit, color=ORANGE, height=0.6, label="written to SSD")
ax.barh(y, dr, left=[a + b for a, b in zip(hit, wr)], color=GREY, height=0.6, label="dropped")
for i, r in enumerate(ret):
    ax.text(hit[i] + wr[i] + dr[i] + 1.0, i, r, va="center", fontsize=6.5, color=DARK)
ax.set_yticks(list(y), lv)
ax.invert_yaxis()
ax.set_xlim(0, 72)
ax.set_xlabel("GB per run (label: share of evicted KV at that level that returns)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.5)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "fig_levels.svg"))

# Fig. 4: KV recomputed in keep-only mode (evicted nodes dropped), normalised to LRU
# source: keep_learn_main.json and keep_learn.json (drop_rc_GB)
runs = [  # label, LRU, router hint, learned, Belady
    ("Llama-3B\n2 GB*", 71.6, 38.8, 37.3, 28.0),
    ("Llama-3B\n4 GB*", 48.3, 17.9, 18.7, 7.7),
    ("Llama-8B\n2 GB", 100.7, 60.3, 59.0, 49.1),
    ("Llama-8B\n4 GB", 74.1, 29.9, 31.7, 20.0),
    ("gemma-E4B\n2 GB", 8.9, 4.1, 1.6, 0.0),
    ("gemma-12B\n8 GB", 437.2, 275.7, 268.1, 221.3),
    ("gemma-12B\n16 GB", 350.5, 165.5, 160.9, 100.0),
]
fig, ax = plt.subplots(figsize=(3.4, 2.5))
w = 0.2
cols = [(GREY, "LRU"), (TEAL, "search-router hint (knows the search's rule)"), (BLUE, "learned keep gate (engine-only)"), (DARK, "Belady (optimal)")]
for j, (c, name) in enumerate(cols):
    xs = [i + (j - 1.5) * w for i in range(len(runs))]
    vals = [r[1 + j] / r[1] for r in runs]
    ax.bar(xs, vals, width=w, color=c, label=name)
for i, r in enumerate(runs):
    ax.text(i - 1.5 * w, 1.03, f"{r[1]:.0f}", ha="center", fontsize=5.5)
ax.set_xticks(range(len(runs)), [r[0].replace("\n", " ") for r in runs], fontsize=6, rotation=35, ha="right")
ax.set_ylabel("KV recomputed / LRU")
ax.set_ylim(0, 1.18)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False, fontsize=6)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "fig_keep.svg"))
print("ok")
