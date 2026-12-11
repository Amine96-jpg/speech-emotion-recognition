from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "qwen_omni"

df = pd.read_csv(RESULTS / "lalm_omni_snr_metrics.csv")
df = df.sort_values("snr_db")

fig, ax = plt.subplots(figsize=(8, 4.8))

ax.plot(
    df["snr_db"], df["macro_f1"] * 100,
    marker="o", linewidth=2.5,
    color="#D6754B", label="Macro-F1"
)

ax.plot(
    df["snr_db"], df["accuracy"] * 100,
    marker="s", linewidth=2.5,
    color="#526D89", label="Accuracy"
)

ax.axhline(
    100 / 6, linestyle="--", color="gray",
    label="Hasard uniforme (16,7 %)"
)

ax.axhline(
    25.8494, linestyle=":", color="#D6754B",
    label="Macro-F1 Clean (25,85 %)"
)

ax.set_xlabel("SNR (dB)")
ax.set_ylabel("Performance (%)")
ax.set_title("Qwen2.5-Omni : robustesse au bruit")
ax.set_xticks([0, 5, 10, 15, 20])
ax.set_ylim(0, 40)
ax.grid(axis="y", alpha=0.2)
ax.legend()
fig.tight_layout()

out = RESULTS / "lalm_omni_snr_performance.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Graphique créé :", out)
