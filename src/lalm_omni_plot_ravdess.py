from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen_omni"

df = pd.read_csv(RESULTS / "lalm_omni_metrics_ravdess.csv")
df = df.set_index("condition").loc[["speech", "song"]]

x = np.arange(len(df))
width = 0.30

fig, ax = plt.subplots(figsize=(8, 4.8))

bars1 = ax.bar(
    x - width / 2,
    df["accuracy"],
    width,
    label="Accuracy",
    color="#526D89"
)

bars2 = ax.bar(
    x + width / 2,
    df["macro_f1"],
    width,
    label="Macro-F1",
    color="#D6754B"
)

for bars in [bars1, bars2]:
    ax.bar_label(
        bars,
        labels=[f"{b.get_height():.1%}" for b in bars],
        padding=5,
        fontsize=12,
        fontweight="bold"
    )

ax.set_xticks(x)
ax.set_xticklabels(
    ["Speech (n = 1056)", "Song (n = 828)"],
    fontsize=12
)

ax.set_ylim(0, 0.50)
ax.set_ylabel("Score", fontsize=12)
ax.yaxis.set_major_formatter(PercentFormatter(1))

ax.set_title(
    "Qwen2.5-Omni : performances sur RAVDESS",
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
    ncol=2,
    frameon=False,
    fontsize=11
)

fig.tight_layout()

output = RESULTS / "lalm_omni_ravdess_performance.png"
fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Graphique enregistré : {output}")
