"""Charts for the progress deck, from the result files in runs/e6 (no new numbers are made here).
Usage (from analysis/): ~/pkvenv/bin/python plot_main_charts.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

E6 = Path(__file__).resolve().parent.parent / "runs" / "e6"
FIG = E6 / "fig"
DARK, LIGHT, MUTED, GRID = "#14213D", "#F7F6F2", "#4A5568", "#D9D6CC"
BLUE, ORANGE, GREY, TEAL = "#2F6FDE", "#E07A2E", "#9AA3AF", "#1F8A70"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": DARK,
                     "xtick.color": DARK, "ytick.color": DARK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": LIGHT, "axes.facecolor": LIGHT, "savefig.facecolor": LIGHT,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)
    print("->", FIG / name)


def levels():
    """Share of MCTS nodes ever reused, by tree level, parsed from the node_moe text outputs."""
    src = {"Llama-3.2-3B": ("node_moe.txt", "hard MCTS"), "Llama-3.1-8B": ("node_moe_models.txt", "Llama-8B MCTS"),
           "gemma-4-E4B": ("node_moe_models.txt", "gemma-E4B MCTS")}
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for (lab, (f, run)), c, m in zip(src.items(), (BLUE, ORANGE, TEAL), ("o", "s", "^")):
        txt = (E6 / f).read_text()
        blk = txt.split(f"=== {run} ")[1]
        line = re.search(r"by tree level[^\n]*:\s*([^\n]+)", blk).group(1)
        pts = [(int(L), int(p)) for L, _, p in re.findall(r"L(\d+) (\d+) (\d+)%", line) if int(L) <= 6]
        ax.plot([x for x, _ in pts], [y for _, y in pts], marker=m, ms=9, lw=2.5, color=c, label=lab)
    ax.set_xlabel("tree level (reasoning steps from the root)")
    ax.set_ylabel("nodes ever reused (%)")
    ax.set_ylim(0, 105); ax.set_xticks(range(1, 7))
    ax.legend(loc="upper right")
    save(fig, "levels.png")


def cache():
    ag = json.loads((E6 / "agnostic.json").read_text())
    tr = json.loads((E6 / "agnostic_transfer.json").read_text())
    la = {}
    for f in ("node_moe.json", "node_moe_models.json"):
        la.update(json.loads((E6 / f).read_text()))
    rows = [("Llama-3.2-3B", ag["hard MCTS"]["cache"]["1024"], "learned-xfer", la["hard MCTS"]["cache"]["1024"]["lookahead"]),
            ("Llama-3.1-8B", tr["Llama-8B MCTS"]["cache"]["1024"], "learned-frozen", la["Llama-8B MCTS"]["cache"]["1024"]["lookahead"]),
            ("gemma-4-E4B", tr["gemma-E4B MCTS"]["cache"]["1024"], "learned-frozen", la["gemma-E4B MCTS"]["cache"]["1024"]["lookahead"])]
    pols = [("LRU (SGLang/vLLM default)", GREY), ("LFU", "#C9CED6"), ("Blind (ours)", BLUE), ("Router look-ahead", ORANGE),
            ("Belady (future known)", DARK)]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    w = 0.16
    for i, (model, c, key, look) in enumerate(rows):
        vals = [c["LRU"], c["LFU"], c[key], look, c["Belady"]]
        for j, (v, (name, col)) in enumerate(zip(vals, pols)):
            ax.bar(i + (j - 2) * w, 100 * v, w * 0.92, color=col, label=name if i == 0 else None)
            if j in (0, 2):
                ax.text(i + (j - 2) * w, 100 * v + 1, f"{100 * v:.0f}", ha="center", fontsize=12, color=DARK)
    ax.set_xticks(range(3)); ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylabel("needed KV found in memory (%)")
    ax.set_ylim(0, 65)
    ax.legend(ncol=3, loc="upper left", fontsize=12)
    save(fig, "cache.png")


def pareto():
    P = json.loads((E6 / "pareto.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, lab, title in zip(axes, ("Llama-8B MCTS", "L3B hard MCTS"), ("Llama-3.1-8B, MCTS", "Llama-3.2-3B, MCTS")):
        r = P[lab]; b = "ssd@4.0"
        for key, col, name in (("blind", BLUE, "Blind (ours)"), ("kvlearn_style", ORANGE, "KVLearn-style features")):
            pts = sorted((c["lost"], c[b]) for c in r[key])
            ax.plot([100 * x for x, _ in pts], [y for _, y in pts], marker="o", lw=2.5, color=col, label=name)
        pts = {}
        for c in r["reuse_ge_K"]:
            pts.setdefault((round(c["lost"], 4), round(c[b], 3)), []).append(str(c["K"]))
        for (lost, gb), ks in pts.items():
            ax.scatter(100 * lost, gb, marker="D", s=80, color=GREY, zorder=3)
            ax.annotate(f"reuse ≥{', '.join(ks)}", (100 * lost, gb), textcoords="offset points", xytext=(8, 4), fontsize=12, color=MUTED)
        ka = r["keep_alive"]
        ax.scatter(0, ka[b], marker="s", s=90, color=DARK, zorder=3)
        ax.annotate("write all alive", (0, ka[b]), textcoords="offset points", xytext=(8, -4), fontsize=12, color=DARK)
        ax.scatter(0, r["oracle"][b], marker="*", s=220, color=TEAL, zorder=3)
        ax.annotate("oracle", (0, r["oracle"][b]), textcoords="offset points", xytext=(8, 0), fontsize=12, color=TEAL)
        ax.set_title(title, fontsize=16, color=DARK)
        ax.set_xlabel("returning KV dropped → recomputed (%)")
        ax.set_ylabel("SSD writes per run (GB)")
        ax.set_xlim(-2, 60)
    axes[0].legend(loc="upper right", fontsize=13)
    save(fig, "pareto.png")


def reduction():
    R = json.loads((E6 / "reduce_sim.json").read_text())
    pick = [("keep_alive", "Write all\nalive"), ("drop p<0.1", "Blind\ndrop"), ("drop p<0.1 + cmp x4", "Blind drop +\n4× compress*"),
            ("oracle", "Oracle")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, key, ylab in zip(axes, ("no_ssd_mem_GB", "ssd_GB@4.0"), ("KV held to avoid the SSD (GB)", "SSD writes per run, 4 GB buffer (GB)")):
        for i, (test, col) in enumerate((("Llama-8B MCTS", BLUE), ("L3B hard MCTS", ORANGE))):
            vals = [next(r for r in R if r["test"] == test and r["policy"] == p)[key] for p, _ in pick]
            xs = np.arange(len(pick)) + (i - 0.5) * 0.38
            ax.bar(xs, vals, 0.36, color=col, label=("Llama-3.1-8B" if i == 0 else "Llama-3.2-3B"))
            for x, v in zip(xs, vals):
                ax.text(x, v + max(vals) * 0.015, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", fontsize=11, color=DARK)
        ax.set_xticks(range(len(pick))); ax.set_xticklabels([n for _, n in pick], fontsize=13)
        ax.set_ylabel(ylab)
    axes[0].legend(loc="upper right")
    save(fig, "reduction.png")


def lifetime():
    R = json.loads((E6 / "reduce_sim.json").read_text())
    budget, waf, ppd = 4.0 * 1500, 3.0, 1000
    pick = [("keep_alive", "Write all alive"), ("drop p<0.1", "Blind drop"), ("drop p<0.1 + cmp x4", "Blind drop + 4× compress*")]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    groups = [("Llama-8B MCTS", 1.0, "8B, 1 GB buffer"), ("Llama-8B MCTS", 4.0, "8B, 4 GB buffer"),
              ("L3B hard MCTS", 1.0, "3B, 1 GB buffer"), ("L3B hard MCTS", 4.0, "3B, 4 GB buffer")]
    cols = (GREY, BLUE, TEAL)
    for i, (test, b, _) in enumerate(groups):
        for j, ((p, name), c) in enumerate(zip(pick, cols)):
            gb = next(r for r in R if r["test"] == test and r["policy"] == p)[f"ssd_GB@{b}"] / 40
            yr = budget / (gb * ppd / 1000 * waf * 365) if gb else np.nan
            x = i + (j - 1) * 0.26
            ax.bar(x, yr, 0.24, color=c, label=name if i == 0 else None)
            ax.text(x, yr + 0.6, f"{yr:.1f}", ha="center", fontsize=11, color=DARK)
    ax.axhline(5, color=ORANGE, lw=2, ls="--")
    ax.text(-0.45, 5.6, "5-yr warranty", color=ORANGE, fontsize=12, ha="left")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylabel("drive lifetime (years)")
    ax.legend(loc="upper left", fontsize=12)
    save(fig, "lifetime.png")


def importance():
    P = json.loads((E6 / "pareto.json").read_text())["importance_llama8b_mcts"]
    names = {"depth": "tree depth", "ctx_tok": "prefix length", "tok": "step size", "hits": "times reused", "idle": "idle time",
             "age": "age", "n_kids": "children", "kids_hit": "children reused", "n_sib": "siblings",
             "sib_hit": "siblings reused", "parent_idle": "parent idle", "tree_it": "search progress",
             "tree_nodes": "tree size", "win_overlap": "recent overlap", "win_new": "recent new KV"}
    items = sorted(P["auc_drop"].items(), key=lambda x: x[1])[-10:]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.barh([names.get(k, k) for k, _ in items], [v for _, v in items], color=BLUE)
    ax.set_xlabel("AUC lost when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    save(fig, "importance.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for f in (levels, cache, pareto, reduction, lifetime, importance):
        try:
            f()
        except Exception as e:                                  # noqa: BLE001
            print(f"{f.__name__}: FAILED {e!r}")
