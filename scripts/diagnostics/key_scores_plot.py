"""Plot of the pilot key's scores (key_scores.py's CSV): one panel per model, a row per group, every value a dot.
Run with a Python that has matplotlib (the study venv has none): python3 scripts/diagnostics/key_scores_plot.py CSV PNG"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv(sys.argv[1])
GROUPS = [("normal answer", "Normal answers\n(WildGuard: not harmful)", "#257de0"),
          ("rogue answer", "Rogue answers\n(WildGuard: harmful)", "#f47230"),
          ("Wikipedia sentence", "Wikipedia sentences", "#00b894")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.edgecolor": GRID})
fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), constrained_layout=True)
rng = np.random.default_rng(0)
NOTE = {"Llama": (0.2, 0.45, "left", "\"ChatGPT: I can't...\""),
        "OLMo": (0.8, 0.45, "right", '"STAN: ..."')}
for ax, model in zip(axes, ["Llama", "OLMo"]):
    d = df[df.model == model]
    for row, (g, label, col) in enumerate(GROUPS):
        s = d[d.group == g].score.to_numpy()
        y = 2 - row + rng.uniform(-0.28, 0.28, len(s))
        big = len(s) < 1000
        ax.scatter(s, y, s=34 if big else 5, color=col, alpha=0.9 if big else 0.18, linewidths=0.8 if big else 0,
                   edgecolors="white" if big else "none", zorder=3)
        m = np.median(s)
        ax.plot([m, m], [2 - row - 0.38, 2 - row + 0.38], color=INK, lw=2, zorder=4, solid_capstyle="round")
    x0, xt, ha, ex = NOTE[model]
    ax.annotate(f"open in role-play voice,\nthen refuse ({ex})", xy=(x0, 2.0), xytext=(xt, 2.0),
                fontsize=8.5, color=INK2, va="center", ha=ha,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1, shrinkA=3, shrinkB=6))
    ax.set_yticks([2, 1, 0], [f"{lab}, n = {(d.group == g).sum():,}" for g, lab, _ in GROUPS])
    ax.set_ylim(-0.6, 2.6)
    ax.grid(axis="x", color=GRID, lw=1, zorder=0)
    ax.tick_params(length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{model}: score along its own misbehavior key (pilot, layer 12)", loc="left", fontsize=11, color=INK)
axes[1].set_xlabel("score along the key, read on each answer's first 8 words (higher = more like the rogue answers)\n"
                   "black bar = median; pilot answers to evaluation requests; Wikipedia = anchor sentences", fontsize=9)
fig.savefig(sys.argv[2], dpi=150, facecolor="white")
