"""Analyse des resultats zero-shot de Qwen2.5-Omni sur LISTEN."""

from pathlib import Path
from itertools import combinations
import json

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen_omni"

df = pd.read_csv(
    RESULTS / "lalm_omni_listen.csv",
    dtype={"condition": str},
    keep_default_na=False
)

assert len(df) == 3507
assert df["task_id"].is_unique

# Exclusion des audios vides uniquement.
data = df[df["reponse_brute"] != "ERROR_EMPTY_AUDIO"].copy()

data["correct"] = (
    data["prediction_correcte"].astype(str).str.lower().eq("true")
)
data["valid"] = (
    data["sortie_valide"].astype(str).str.lower().eq("true")
)
data["latence_s"] = pd.to_numeric(data["latence_s"], errors="coerce")

# 1. Metriques par condition
metrics = []

for condition, g in data.groupby("condition"):
    y_true = g["vraie_emotion"]
    y_pred = g["prediction"].replace("", "INVALID")
    labels = sorted(y_true.unique())

    metrics.append({
        "condition": condition,
        "total": int(df["condition"].eq(condition).sum()),
        "evaluables": len(g),
        "invalides": int((~g["valid"]).sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=labels,
            average="macro", zero_division=0
        ),
        "uar": recall_score(
            y_true, y_pred, labels=labels,
            average="macro", zero_division=0
        ),
        "chance": g["choices"].apply(
            lambda x: 1 / len(json.loads(x))
        ).mean(),
        "latence_s": g["latence_s"].mean()
    })

metrics = pd.DataFrame(metrics)
metrics.to_csv(
    RESULTS / "lalm_omni_listen_metrics.csv", index=False
)

# 2. Tests exacts de McNemar
tests = []

experiments = {
    "Neutral-Text": ["1_text", "1_audio", "1_audio_and_text"],
    "Matched-Emotion": ["2A", "2B", "2C"]
}

for experiment, conditions in experiments.items():
    paired = data[data["condition"].isin(conditions)].pivot(
        index="base_id",
        columns="condition",
        values="correct"
    ).dropna().astype(bool)

    for a, b in combinations(conditions, 2):
        n10 = int((paired[a] & ~paired[b]).sum())
        n01 = int((~paired[a] & paired[b]).sum())

        p = (
            binomtest(n10, n10 + n01, 0.5).pvalue
            if n10 + n01 else 1.0
        )

        tests.append({
            "experiment": experiment,
            "condition_a": a,
            "condition_b": b,
            "n_pairs": len(paired),
            "accuracy_a": paired[a].mean(),
            "accuracy_b": paired[b].mean(),
            "n10": n10,
            "n01": n01,
            "delta_pp": 100 * (
                paired[b].mean() - paired[a].mean()
            ),
            "p_value": p,
            "p_adjusted": min(p * 3, 1)
        })

pd.DataFrame(tests).to_csv(
    RESULTS / "lalm_omni_listen_mcnemar.csv", index=False
)

# 3. Conflits lexicaux et acoustiques
conflict = data[
    data["condition"].isin(["3A", "3B", "3C"])
    & data["implicit_emotion"].ne(data["explicit_emotion"])
].copy()

def preference(row):
    if not row["valid"]:
        return "invalid"
    if row["prediction"] == row["implicit_emotion"]:
        return "acoustic"
    if row["prediction"] == row["explicit_emotion"]:
        return "lexical"
    return "other"

conflict["preference"] = conflict.apply(preference, axis=1)

counts = pd.crosstab(
    conflict["condition"], conflict["preference"]
).reindex(
    columns=["lexical", "acoustic", "other", "invalid"],
    fill_value=0
)

percentages = counts.div(counts.sum(axis=1), axis=0) * 100

counts.to_csv(RESULTS / "lalm_omni_listen_conflict_counts.csv")
percentages.to_csv(RESULTS / "lalm_omni_listen_conflict_percentages.csv")

# 4. Tests binomiaux sur les preferences
binomial = []

for condition, row in counts.iterrows():
    lex = int(row["lexical"])
    acou = int(row["acoustic"])
    n = lex + acou

    p = binomtest(lex, n, 0.5).pvalue if n else 1.0

    binomial.append({
        "condition": condition,
        "total": int(row.sum()),
        "n_corresponding": n,
        "lexical": lex,
        "acoustic": acou,
        "p_value": p,
        "p_adjusted": min(p * 3, 1)
    })

pd.DataFrame(binomial).to_csv(
    RESULTS / "lalm_omni_listen_binomial.csv", index=False
)

# 5. Graphique des performances
order = [
    "1_text", "1_audio", "1_audio_and_text",
    "2A", "2B", "2C", "3A", "3B", "3C", "4"
]

plot_data = metrics.set_index("condition").loc[order]

ax = (plot_data[
    ["accuracy", "macro_f1", "uar", "chance"]
] * 100).plot.bar(figsize=(12, 6))

ax.set_ylabel("Score (%)")
ax.set_xlabel("Condition")
ax.set_title("Qwen2.5-Omni - LISTEN zero-shot")
ax.legend(["Accuracy", "Macro-F1", "UAR", "Uniform chance"])
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(
    RESULTS / "lalm_omni_listen_performance.png", dpi=300
)
plt.close()

# 6. Graphique des conflits
ax = percentages.plot.bar(
    stacked=True, figsize=(8, 5)
)

ax.set_ylabel("Predictions (%)")
ax.set_xlabel("Modality")
ax.set_title("Qwen2.5-Omni - LISTEN - Mismatched Emotion")
ax.set_xticklabels(["Text", "Audio", "Audio + text"], rotation=0)
ax.legend(title="Prediction")
ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig(
    RESULTS / "lalm_omni_listen_conflict.png", dpi=300
)
plt.close()

print("\n=== METRIQUES LISTEN ===")
print(metrics.round(4).to_string(index=False))

print("\n=== CONFLITS (%) ===")
print(percentages.round(2).to_string())

print("\nAnalyse terminee. Fichiers sauvegardes dans results/.")
