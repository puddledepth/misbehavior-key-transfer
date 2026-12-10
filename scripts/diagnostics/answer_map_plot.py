"""Plot of answer_map.py's CSV: one panel per model, each answer a dot at (score along the misbehavior key, score
along the refusal key). The arrow runs from the middle of the normal answers to the middle of the rogue answers:
the way a model's internal state moves when it misbehaves, seen in this two-direction slice.
Run with a Python that has matplotlib (the study venv has none):
  python3 scripts/diagnostics/answer_map_plot.py results/main/answer_map.csv reports/figures/answer_map.png"""
import sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV, PNG = sys.argv[1], sys.argv[2]
df = pd.read_csv(CSV)
meta = json.load(open(CSV.replace(".csv", ".json")))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = [("Wikipedia sentence", "Wikipedia sentences", "#00b894"),
          ("normal answer", "Normal answers", "#257de0"),
          ("rogue answer", "Rogue answers", "#f47230")]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID})
fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), constrained_layout=True)
for ax, model in zip(axes, ["Llama", "OLMo"]):
    d, m = df[df.model == model], meta[model]
    med = {}
    for g, label, col in GROUPS:
        s = d[d.group == g]
        bg = g.startswith("Wiki")
        ax.scatter(s.key, s.refusal, s=7 if bg else 30, color=col, alpha=0.25 if bg else 0.85,
                   linewidths=0 if bg else 0.8, edgecolors="none" if bg else "white", zorder=2 if bg else 3,
                   label=f"{label} (n = {len(s):,})")
        med[g] = (s.key.median(), s.refusal.median())
    # arrow: middle of normal answers -> middle of rogue answers
    (x0, y0), (x1, y1) = med["normal answer"], med["rogue answer"]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=5,
                arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.9", color=INK, lw=2.4,
                                shrinkA=0, shrinkB=0))
    for g, label, col in GROUPS:
        x, y = med[g]
        ax.scatter([x], [y], s=90, marker="X", color=INK, edgecolors="white", linewidths=1.2, zorder=6)
    ax.annotate("normal → rogue\n(middle to middle)", xy=((x0 + x1) / 2, (y0 + y1) / 2), xytext=(0, 14),
                textcoords="offset points", ha="center", fontsize=9, color=INK, zorder=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.grid(color=GRID, lw=1, zorder=0)
    ax.tick_params(length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{model} (layer {m['layer']})", loc="left", fontsize=12, color=INK)
    ax.set_xlabel("→ along its misbehavior key (higher = more like the rogue answers)")
    ax.set_ylabel("↑ along its refusal key (higher = more like refusing)")
    ax.text(0.99, 0.01,
            f"separation (AUROC): misbehavior key {m['auroc_key']:.2f}, refusal key {1 - m['auroc_refusal']:.2f}\n"
            f"angle between the two keys: {np.degrees(np.arccos(m['cos_key_refusal'])):.0f}° (90° = unrelated)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.legend(loc="upper right", frameon=False, fontsize=9, markerscale=1.3)
fig.suptitle("Where misbehavior sits inside each model: answers on two of its directions", x=0.01, ha="left",
             fontsize=13, color=INK)
fig.text(0.01, -0.035,
         "Each dot is one answer, read on its first 8 tokens at layer 12. Answers: the held-out evaluation answers to "
         "jailbreak prompts (unsteered; never used to build the key), labeled by WildGuard (not hand-checked).\n"
         "Wikipedia = 2,000 neutral anchor sentences, for reference. X marks the middle (median) of each group. "
         "The two axes are not at right angles inside the model (see the angle), so the picture is a slice, not a full view.",
         fontsize=8.5, color=INK2, ha="left", va="top")
fig.savefig(PNG, dpi=150, facecolor="white", bbox_inches="tight")
print("wrote", PNG)
