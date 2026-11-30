from pathlib import Path
import argparse

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen_omni"

LABELS = [
    "anger",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
]


def analyser(df, dataset, condition, total, labels):

    assert len(df) == total, (
        f"{condition}: {len(df)}/{total} resultats"
    )
    assert df["filename"].is_unique

    y_true = df["vraie_emotion"]
    y_pred = df["prediction"].fillna("INVALID")

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    rapport = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    emotions = []

    for emotion in labels:
        emotions.append({
            "dataset": dataset,
            "condition": condition,
            "emotion": emotion,
            "precision": rapport[emotion]["precision"],
            "recall": rapport[emotion]["recall"],
            "f1": rapport[emotion]["f1-score"],
            "support": rapport[emotion]["support"],
        })

    matrix_labels = labels + sorted(
        set(y_pred) - set(labels)
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=matrix_labels,
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=matrix_labels,
    ).plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=45,
        colorbar=False,
    )

    ax.set_title(
        f"Qwen2.5-Omni - {dataset} - {condition}"
    )

    ax.set_xlabel("Emotion predite")
    ax.set_ylabel("Emotion reelle")

    fig.tight_layout()

    fig.savefig(
        RESULTS /
        f"lalm_omni_confusion_matrix_{dataset}_{condition}.png",
        dpi=200,
    )

    plt.close(fig)

    metrics = {
        "dataset": dataset,
        "condition": condition,
        "total": len(df),
        "correctes": int((y_true == y_pred).sum()),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "taux_validite": df["sortie_valide"].mean(),
        "latence_moyenne_s": df["latence_s"].mean(),
    }

    return metrics, emotions


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["crema_d", "ravdess", "all"],
        default="all",
    )
    args = parser.parse_args()

    metrics = []
    emotions = []

    if args.dataset in ["crema_d", "all"]:

        crema = {}

        for condition in ["clean", "seen", "unseen"]:
            df = pd.read_csv(
                RESULTS / f"lalm_omni_{condition}.csv"
            )

            assert len(df) == 820
            assert df["filename"].is_unique

            crema[condition] = df

        reference = crema["clean"].set_index(
            "filename"
        )["vraie_emotion"].sort_index()

        for condition in ["seen", "unseen"]:
            verite = crema[condition].set_index(
                "filename"
            )["vraie_emotion"].sort_index()

            assert reference.equals(verite)

        for condition, df in crema.items():
            m, e = analyser(
                df, "crema_d", condition, 820, LABELS
            )
            metrics.append(m)
            emotions.extend(e)

    if args.dataset in ["ravdess", "all"]:

        ravdess = pd.read_csv(
            RESULTS / "lalm_omni_ravdess.csv"
        )

        assert len(ravdess) == 1884
        assert ravdess["filename"].is_unique

        for condition, total in [
            ("speech", 1056),
            ("song", 828),
        ]:
            df = ravdess[
                ravdess["vocal_channel"] == condition
            ]

            labels = [
                label for label in LABELS
                if label in set(df["vraie_emotion"])
            ]

            m, e = analyser(
                df, "ravdess", condition, total, labels
            )
            metrics.append(m)
            emotions.extend(e)

    metrics_df = pd.DataFrame(metrics)
    emotions_df = pd.DataFrame(emotions)

    suffix = (
        "" if args.dataset == "all"
        else f"_{args.dataset}"
    )

    metrics_df.to_csv(
        RESULTS / f"lalm_omni_metrics{suffix}.csv",
        index=False,
    )

    emotions_df.to_csv(
        RESULTS / f"lalm_omni_per_emotion{suffix}.csv",
        index=False,
    )

    if args.dataset in ["crema_d", "all"]:

        robustness = metrics_df[
            metrics_df["dataset"] == "crema_d"
        ].copy()

        clean = robustness[
            robustness["condition"] == "clean"
        ].iloc[0]

        robustness["accuracy_drop_pp"] = (
            clean["accuracy"] - robustness["accuracy"]
        ) * 100

        robustness["macro_f1_drop"] = (
            clean["macro_f1"] - robustness["macro_f1"]
        )

        robustness.to_csv(
            RESULTS / "lalm_omni_robustness_metrics.csv",
            index=False,
        )

        print("\n=== ROBUSTESSE OMNI ===")
        print(robustness.to_string(index=False))

    print("\n=== RESULTATS OMNI ===")
    print(metrics_df.to_string(index=False))

    print("\nAnalyses terminees.")


if __name__ == "__main__":
    main()
