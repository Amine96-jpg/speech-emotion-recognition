from pathlib import Path
from itertools import combinations

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen_omni"

CONDITIONS = ["clean", "seen", "unseen"]

data = {}

for condition in CONDITIONS:
    df = pd.read_csv(
        RESULTS / f"lalm_omni_{condition}.csv"
    )

    assert len(df) == 820
    assert df["filename"].is_unique

    data[condition] = df.set_index(
        "filename"
    ).sort_index()

reference = data["clean"]

for condition in CONDITIONS:
    assert reference.index.equals(
        data[condition].index
    )

    assert reference["vraie_emotion"].equals(
        data[condition]["vraie_emotion"]
    )

results = []

for a, b in combinations(CONDITIONS, 2):

    correct_a = (
        data[a]["prediction"]
        == data[a]["vraie_emotion"]
    )

    correct_b = (
        data[b]["prediction"]
        == data[b]["vraie_emotion"]
    )

    n11 = int((correct_a & correct_b).sum())
    n10 = int((correct_a & ~correct_b).sum())
    n01 = int((~correct_a & correct_b).sum())
    n00 = int((~correct_a & ~correct_b).sum())

    assert n11 + n10 + n01 + n00 == 820

    discordants = n10 + n01

    p_value = (
        binomtest(
            n10,
            discordants,
            p=0.5,
            alternative="two-sided",
        ).pvalue
        if discordants > 0 else 1.0
    )

    p_adjusted = min(p_value * 3, 1.0)

    results.append({
        "condition_a": a,
        "condition_b": b,
        "total": 820,
        "both_correct": n11,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "both_incorrect": n00,
        "accuracy_a": correct_a.mean(),
        "accuracy_b": correct_b.mean(),
        "difference_pp": (
            correct_b.mean() - correct_a.mean()
        ) * 100,
        "p_value": p_value,
        "p_bonferroni": p_adjusted,
        "significant": p_adjusted < 0.05,
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS / "lalm_omni_crema_mcnemar.csv",
    index=False,
)

print("\n=== TESTS DE MCNEMAR - OMNI ===")
print(results_df.to_string(index=False))
