from pathlib import Path
import ast
import re
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent / "results"
output_dir = root / "comparison"
output_dir.mkdir(parents=True, exist_ok=True)

snrs = [0, 5, 10, 15, 20]

# SVM
svm = {}

for snr in snrs:
    path = (
        root / "mfcc_svm" /
        f"mfcc_all_svm_train_noise_test_unseen_snr_{snr}db_metrics.txt"
    )

    content = path.read_text(encoding="utf-8")

    svm[snr] = {
        "accuracy": float(
            re.search(r"Accuracy\s*:\s*([\d.]+)", content).group(1)
        ),
        "macro_f1": float(
            re.search(r"Macro-F1\s*:\s*([\d.]+)", content).group(1)
        )
    }

# Wav2Vec2
content = (
    root / "wav2vec2/wav2vec2_metrics_snr.txt"
).read_text(encoding="utf-8")

wav = {}

for snr, metrics in re.findall(
    r"snr=(-?\d+)db\s+Test Metrics:\s*(\{[^\n]+\})",
    content
):
    values = ast.literal_eval(metrics)

    wav[int(snr)] = {
        "accuracy": values["test_accuracy"],
        "macro_f1": values["test_f1"]
    }

# Qwen2.5-Omni
omni = pd.read_csv(
    root / "qwen_omni/lalm_omni_snr_metrics.csv"
).set_index("snr_db")

# Tableau comparatif
rows = []

for snr in snrs:
    rows.append({
        "snr_db": snr,
        "svm_macro_f1": svm[snr]["macro_f1"],
        "wav2vec2_macro_f1": wav[snr]["macro_f1"],
        "omni_macro_f1": omni.loc[snr, "macro_f1"],
        "svm_accuracy": svm[snr]["accuracy"],
        "wav2vec2_accuracy": wav[snr]["accuracy"],
        "omni_accuracy": omni.loc[snr, "accuracy"]
    })

df = pd.DataFrame(rows)

df.to_csv(
    output_dir / "comparison_snr_metrics.csv",
    index=False
)

print(df.round(4).to_string(index=False))

# Graphique comparatif
fig, ax = plt.subplots(figsize=(10, 6))

models = [
    ("svm_macro_f1", "SVM - Train noise", "#526D89", "s"),
    ("wav2vec2_macro_f1", "Wav2Vec2 - Train noise", "#469A76", "o"),
    ("omni_macro_f1", "Qwen2.5-Omni - Zero-shot", "#D6754B", "^")
]

for column, label, color, marker in models:
    scores = df[column] * 100

    ax.plot(
        df["snr_db"], scores,
        marker=marker,
        color=color,
        linewidth=2.2,
        markersize=7,
        label=label
    )

    for x, y in zip(df["snr_db"], scores):
        ax.annotate(
            f"{y:.1f}",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=color
        )

ax.axhline(
    100/6,
    color="gray",
    linestyle="--",
    linewidth=1.2,
    label="Reference aleatoire uniforme (16.7 %)"
)

ax.set_xlabel("SNR (dB)")
ax.set_ylabel("Macro-F1 (%)")
ax.set_xticks(snrs)
ax.set_ylim(0, 80)
ax.set_xlim(-1, 21)
ax.set_title(
    "Robustesse au bruit selon le SNR\n"
    "CREMA-D - Unseen noise (820 audios)"
)

ax.grid(alpha=0.2)
ax.legend(loc="lower right")

plt.tight_layout()

output = output_dir / "comparison_snr.png"

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nGraphique sauvegarde : {output}")
