from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "comparison"
OUT.mkdir(parents=True, exist_ok=True)

models = [
    "SVM\nsans bruit",
    "SVM\navec bruit",
    "Wav2Vec2\nsans bruit",
    "Wav2Vec2\navec bruit",
    "Qwen2.5-Omni\nzero-shot"
]

crema = {
    "Clean": [48.13, 33.20, 73.00, 70.55, 25.85],
    "Seen": [np.nan, 39.66, np.nan, 72.29, 18.78],
    "Unseen": [26.03, 39.87, 65.83, 69.68, 19.59]
}

ravdess = {
    "Speech": [12.17, 12.67, 54.89, 58.72, 37.87],
    "Song": [15.81, 11.89, 46.49, 39.86, 38.81]
}

def plot_comparison(data, colors, title, filename):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(models))
    width = 0.24

    for i, (condition, values) in enumerate(data.items()):
        offset = (i - (len(data)-1)/2) * width
        bars = ax.bar(
            x + offset, values, width,
            label=condition, color=colors[i]
        )

        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width()/2,
                    value + 1.2,
                    f"{value:.1f}",
                    ha="center", fontsize=10
                )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Macro-F1 (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.legend(loc="upper center", ncol=len(data), frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Graphique créé :", OUT / filename)

plot_comparison(
    crema,
    ["#008B91", "#6953C9", "#D6754B"],
    "CREMA-D : comparaison des performances et robustesse au bruit",
    "comparison_crema_d.png"
)

plot_comparison(
    ravdess,
    ["#526D89", "#D6754B"],
    "RAVDESS : généralisation sur la parole et le chant",
    "comparison_ravdess.png"
)
