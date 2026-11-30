from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen_omni"

BLUE = "#526D89"
ORANGE = "#D6754B"
GRAY = "#A5AEB9"

# Graphique 1 : performances selon les modalités

df = pd.read_csv(
    RESULTS / "lalm_omni_listen_metrics.csv"
).set_index("condition")

groups = [
    ["1_text", "1_audio", "1_audio_and_text"],
    ["2A", "2B", "2C"]
]

x = np.arange(2)
width = 0.25

fig, ax = plt.subplots(figsize=(8, 4.8))

for i, (label, color) in enumerate([
    ("Texte", GRAY),
    ("Audio", BLUE),
    ("Audio + texte", ORANGE)
]):
    values = [df.loc[g[i], "accuracy"] for g in groups]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=label,
        color=color
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.1%}" for v in values],
        padding=4,
        fontsize=11,
        fontweight="bold"
    )

ax.set_xticks(x)
ax.set_xticklabels([
    "Contenu lexical neutre",
    "Indices concordants"
], fontsize=11)

ax.set_ylim(0, 0.60)
ax.set_ylabel("Accuracy", fontsize=12)
ax.yaxis.set_major_formatter(PercentFormatter(1))

ax.set_title(
    "Influence des modalités",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    frameon=False,
    fontsize=11
)

fig.tight_layout()

output = RESULTS / "lalm_omni_listen_presentation_performance.png"
fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Graphique enregistré : {output}")


# Graphique 2 : conflit lexical et acoustique

df = pd.read_csv(
    RESULTS / "lalm_omni_listen_conflict_percentages.csv"
).set_index("condition").loc[["3A", "3B", "3C"]]

x = np.arange(3)
bottom = np.zeros(3)

fig, ax = plt.subplots(figsize=(8, 4.8))

for column, label, color in [
    ("lexical", "Lexical", ORANGE),
    ("acoustic", "Acoustique", BLUE),
    ("other", "Autres", "#CBD2DA")
]:
    values = df[column].to_numpy()

    ax.bar(
        x,
        values,
        bottom=bottom,
        width=0.55,
        label=label,
        color=color
    )

    for i, v in enumerate(values):
        if v >= 5:
            ax.text(
                x[i],
                bottom[i] + v / 2,
                f"{v:.1f}%",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="black" if column == "other" else "white"
            )

    bottom += values

ax.set_xticks(x)
ax.set_xticklabels([
    "Texte", "Audio", "Audio + texte"
], fontsize=12)

ax.set_ylim(0, 100)
ax.set_ylabel("Prédictions", fontsize=12)
ax.yaxis.set_major_formatter(PercentFormatter(100))

ax.set_title(
    "Indices émotionnels en conflit",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    frameon=False,
    fontsize=11
)

fig.tight_layout()

output = RESULTS / "lalm_omni_listen_presentation_conflict.png"
fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Graphique enregistré : {output}")
