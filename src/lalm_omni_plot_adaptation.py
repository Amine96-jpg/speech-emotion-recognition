from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent.parent / "results/qwen_omni"

prompts = pd.read_csv(
    root / "prompt_experiments/prompt_metrics_val_30.csv"
)

fewshot = pd.read_csv(
    root / "fewshot_experiments/fewshot_metrics_val.csv"
)

fewshot = fewshot[fewshot["shot_per_class"] > 0]

df = pd.concat([prompts, fewshot], ignore_index=True)

labels = [
    "P0\nInitial",
    "P1\nProsodie",
    "P2\nDescription",
    "P3\nCombine",
    "1-shot\n/classe",
    "2-shot\n/classe",
    "3-shot\n/classe"
]

x = np.arange(len(labels))
width = 0.34

fig, axes = plt.subplots(2, 1, figsize=(11, 8))

ax = axes[0]

b1 = ax.bar(
    x - width/2, df["macro_f1"] * 100,
    width, label="Macro-F1", color="#D6754B"
)

b2 = ax.bar(
    x + width/2, df["accuracy"] * 100,
    width, label="Accuracy", color="#526D89"
)

ax.bar_label(b1, fmt="%.1f", fontsize=9, padding=3)
ax.bar_label(b2, fmt="%.1f", fontsize=9, padding=3)

ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 42)
ax.set_xticks(x, labels)
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.axvline(3.5, color="gray", linestyle="--", alpha=0.5)
ax.set_title("Prompt engineering et few-shot")

ax = axes[1]

bars = ax.bar(
    x, df["neutral_rate"] * 100,
    color="#526D89", width=0.55
)

ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)

ax.axhline(
    100/6, color="#D6754B", linestyle="--",
    label="Proportion reelle : 16.7 %"
)

ax.axvline(3.5, color="gray", linestyle="--", alpha=0.5)
ax.set_ylabel("Predictions neutres (%)")
ax.set_ylim(0, 110)
ax.set_xticks(x, labels)
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.2)
ax.set_title("Biais vers la classe neutre")

fig.suptitle(
    "Qwen2.5-Omni - Experiences sur CREMA-D\n"
    "Validation : 180 audios, 30 par emotion",
    fontsize=14
)

plt.tight_layout()

output = root / "lalm_omni_adaptation_performance.png"
plt.savefig(output, dpi=300, bbox_inches="tight")
plt.close()

print(f"Graphique sauvegarde : {output}")
