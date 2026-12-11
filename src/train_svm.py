import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from configs.labels import EMOTIONS
from src.mfcc_features import FEATURE_SETS, extract_features, feature_dimension


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

RESULTS = ROOT / "results" / "mfcc_svm"
RESULTS.mkdir(parents=True, exist_ok=True)

CACHE_DIR = DATA / "features"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA / "crema_d_splits.csv"
PAIRINGS = DATA / "pairings"
NOISE_CSV = DATA / "noise_splits.csv"
RAVDESS_CSV = DATA / "ravdess_meta.csv"

# Load the existing metadata
df = pd.read_csv(CSV_PATH)

print("Number of samples:", len(df))
print(df["split"].value_counts())


# Verify speaker-disjoint split
groups = {
    split: set(df.loc[df["split"] == split, "speaker_id"])
    for split in ["train", "val", "test"]
}

assert groups["train"].isdisjoint(groups["val"])
assert groups["train"].isdisjoint(groups["test"])
assert groups["val"].isdisjoint(groups["test"])

class Train_SVM():
    def __init__(self, mode="no_noise", feature_set="mfcc_all"):
        assert mode in ["no_noise", "noise"]
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {feature_set}")

        self.mode = mode
        self.feature_set = feature_set
        self.expected_dimension = feature_dimension(feature_set)
        self.best_model = None

        self.X_train, self.y_train = None, None
        self.X_val, self.y_val = None, None

    def resolve_path(self, filepath):
        return (DATA / filepath).resolve()

    def extract_clean(self, speech_df):
        X = []
        y = []

        for _, row in speech_df.iterrows():
            path = self.resolve_path(row["filepath"])
            X.append(extract_features(path, feature_set=self.feature_set))
            y.append(row["label"])

        return np.asarray(X), np.asarray(y)

    def extract_noisy(self, pairs_df):
        X = []
        y = []

        for _, row in pairs_df.iterrows():
            speech_path = self.resolve_path(row["speech_filepath"])
            noise_path = self.resolve_path(row["noise_filepath"])

            X.append(extract_features(
                speech_path,
                noise_path,
                snr_db=row["snr_db"],
                feature_set=self.feature_set,
            ))

            y.append(row["label"])

        return np.asarray(X), np.asarray(y)

    def create_noisy_training_features(self, speech_df, noise_df, seed=42):
        rng = np.random.default_rng(seed)

        n_speech = len(speech_df)
        n_noise = len(noise_df)

        if n_speech < n_noise:
            raise ValueError("Not enough speech samples to cover all noises")

        noise_indices = list(range(n_noise))
        noise_indices += rng.integers(
            0, n_noise, size=n_speech - n_noise
        ).tolist()

        rng.shuffle(noise_indices)

        pairs = pd.DataFrame({
            "speech_filepath": speech_df["filepath"].to_numpy(),
            "noise_filepath": noise_df.iloc[noise_indices]["filepath"].to_numpy(),
            "label": speech_df["label"].to_numpy(),
            "snr_db": 10
        })

        return self.extract_noisy(pairs)

    def load_data(self):
        train_df = df[df["split"] == "train"]
        val_df = df[df["split"] == "val"]

        cache_path = CACHE_DIR / f"svm_{self.mode}_{self.feature_set}.joblib"

        if cache_path.exists():
            cache = joblib.load(cache_path)
            self.X_train, self.y_train = cache["train"]
            self.X_val, self.y_val = cache["val"]

            self.validate_dimensions(self.X_train, "cached training")
            self.validate_dimensions(self.X_val, "cached validation")

            print("Loaded features from cache.")
            return

        # ----- TRAINING + VALIDATION -----

        if self.mode == "no_noise":
            self.X_train, self.y_train = self.extract_clean(train_df)
            self.X_val, self.y_val = self.extract_clean(val_df)

        elif self.mode == "noise":
            noise_df = pd.read_csv(NOISE_CSV)
            noise_train = noise_df[noise_df["split"] == "train"].reset_index(drop=True)

            self.X_train, self.y_train = self.create_noisy_training_features(train_df, noise_train, seed=42)

            val_pairs = pd.read_csv(PAIRINGS / "val_pairs.csv")
            self.X_val, self.y_val = self.extract_noisy(val_pairs)

        # ----- Cache -----

        joblib.dump({
            "train": (self.X_train, self.y_train),
            "val": (self.X_val, self.y_val),
        }, cache_path)

        print("Features extracted and saved.")
        print("Train:", self.X_train.shape)
        print("Validation:", self.X_val.shape)

    def validate_dimensions(self, X, split_name):
        if X.ndim != 2 or X.shape[1] != self.expected_dimension:
            raise ValueError(
                f"{split_name} features for {self.feature_set} must have shape "
                f"(n_samples, {self.expected_dimension}), got {X.shape}. "
                "Delete the corresponding cache and extract the features again."
            )

    def load_test_data(self, test, snr_db=None):
        test_df = df[df["split"] == "test"]

        if test == "no_noise":
            return self.extract_clean(test_df)

        elif test == "noise_seen":
            pairs = pd.read_csv(PAIRINGS / "test_seen_pairs.csv")
            if snr_db is not None:
                pairs = pairs.copy()
                pairs["snr_db"] = snr_db
            return self.extract_noisy(pairs)

        elif test == "noise_unseen":
            pairs = pd.read_csv(PAIRINGS / "test_unseen_pairs.csv")
            if snr_db is not None:
                pairs = pairs.copy()
                pairs["snr_db"] = snr_db
            return self.extract_noisy(pairs)

        elif test in ["ravdess_speech", "ravdess_song"]:
            vocal_channel = test.removeprefix("ravdess_")
            ravdess_df = pd.read_csv(RAVDESS_CSV)
            ravdess_df = ravdess_df[
                ravdess_df["vocal_channel"] == vocal_channel
            ]
            return self.extract_clean(ravdess_df)

        else:
            raise ValueError(f"Unknown test type: {test}")

    def train(self):
        self.validate_dimensions(self.X_train, "training")
        self.validate_dimensions(self.X_val, "validation")

        best_score = -1
        best_params = None

        C_values = [0.1, 1, 10, 100]
        gamma_values = [0.001, 0.01, 0.1, 1]

        for C in C_values:
            for gamma in gamma_values:
                model = make_pipeline(
                    StandardScaler(),
                    SVC(
                        kernel="rbf",
                        C=C,
                        gamma=gamma
                    )
                )

                model.fit(self.X_train, self.y_train)
                predictions = model.predict(self.X_val)
                score = f1_score(self.y_val, predictions, labels=EMOTIONS, average="macro", zero_division=0)
                if score > best_score:
                    best_score = score
                    self.best_model = model
                    best_params = (C, gamma)

        joblib.dump(
            self.best_model,
            RESULTS / f"svm_model_{self.mode}_{self.feature_set}.joblib",
        )
        print("Best params:", best_params)
        print("Best Validation Macro-F1:", best_score)
        print("\nModel saved successfully.")

    def load_model(self):
        """Load a previously trained model for evaluation-only runs."""
        model_path = RESULTS / f"svm_model_{self.mode}_{self.feature_set}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at {model_path}. Run training first."
            )
        self.best_model = joblib.load(model_path)
        print("Loaded model:", model_path)

    def evaluate(self, test, condition, output_tag=None, snr_db=None):
        X_test, y_test = self.load_test_data(test, snr_db=snr_db)
        self.validate_dimensions(X_test, f"{condition} test")
        predictions = self.best_model.predict(X_test)
        evaluation_labels = [label for label in EMOTIONS if label in set(y_test)]

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test, predictions,
            labels=evaluation_labels,
            average="macro",
            zero_division=0
        )
        report = classification_report(
            y_test, predictions,
            labels=evaluation_labels,
            zero_division=0
        )

        metrics = (
            f"{self.feature_set} + SVM - {condition.capitalize()} - {len(y_test)} audios\n"
            f"Accuracy : {accuracy:.4f}\n"
            f"Macro-F1 : {macro_f1:.4f}\n\n"
            f"{report}"
        )
        output_tag = output_tag or condition
        metrics_path = RESULTS / f"{self.feature_set}_svm_{output_tag}_metrics.txt"
        metrics_path.write_text(metrics, encoding="utf-8")
        print(f"\n{metrics}")
        print("Metrics saved to:", metrics_path)

        # Keep every model class in the confusion matrix, including classes
        # absent from y_test but still predicted by the classifier.
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=EMOTIONS,
            display_labels=EMOTIONS,
            xticks_rotation=45
        )

        plt.tight_layout()
        matrix_path = RESULTS / f"{self.feature_set}_svm_confusion_matrix_{output_tag}.png"
        plt.savefig(matrix_path, dpi=300)
        plt.close()
        print("Confusion matrix saved to:", matrix_path)

    def evaluate_unseen_snrs(self, snrs):
        """Evaluate the saved model on CREMA-D unseen noise at each SNR."""
        for snr_db in snrs:
            snr_tag = str(snr_db).replace("-", "neg").replace(".", "p")
            self.evaluate(
                test="noise_unseen",
                condition=f"train noise / test unseen noise at {snr_db} dB",
                output_tag=f"train_noise_test_unseen_snr_{snr_tag}db",
                snr_db=snr_db,
            )


def run_feature_set(feature_set):
    clean_svm = Train_SVM(mode="no_noise", feature_set=feature_set)
    clean_svm.load_data()
    clean_svm.train()
    clean_svm.evaluate(test="no_noise", condition="clean")

    noise_svm = Train_SVM(mode="noise", feature_set=feature_set)
    noise_svm.load_data()
    noise_svm.train()
    noise_svm.evaluate(test="noise_seen", condition="seen")
    noise_svm.evaluate(test="noise_unseen", condition="unseen")


def cross_evaluate_feature_set(feature_set):
    """Evaluate both saved training regimes on all three test conditions.

    Explicit train/test names avoid the ambiguity of the legacy result files,
    whose filenames identify only the test condition.
    """
    evaluations = [
        ("no_noise", "clean", "no_noise"),
        ("no_noise", "seen", "noise_seen"),
        ("no_noise", "unseen", "noise_unseen"),
        ("noise", "clean", "no_noise"),
        ("noise", "seen", "noise_seen"),
        ("noise", "unseen", "noise_unseen"),
    ]

    for train_mode, test_name, test_type in evaluations:
        svm = Train_SVM(mode=train_mode, feature_set=feature_set)
        svm.load_model()
        train_name = "clean" if train_mode == "no_noise" else "noise"
        svm.evaluate(
            test=test_type,
            condition=f"train {train_name} / test {test_name}",
            output_tag=f"train_{train_name}_test_{test_name}",
        )


def main():
    parser = argparse.ArgumentParser(description="Train MFCC SVM ablations.")
    parser.add_argument(
        "--feature-set",
        choices=[*FEATURE_SETS, "all"],
        default="mfcc_all",
        help="Feature configuration to train, or 'all' to run every ablation.",
    )
    parser.add_argument(
        "--cross-evaluate",
        action="store_true",
        help=(
            "Load existing models and evaluate clean- and noise-trained models "
            "on clean, seen-noise, and unseen-noise test sets."
        ),
    )
    parser.add_argument(
        "--evaluate-ravdess",
        action="store_true",
        help=(
            "Load both saved training regimes and evaluate them on clean "
            "RAVDESS speech and song recordings."
        ),
    )
    parser.add_argument(
        "--evaluate-unseen-snrs",
        action="store_true",
        help=(
            "Evaluate the noise-trained model on CREMA-D unseen noise at "
            "0, 5, 10, 15, and 20 dB."
        ),
    )
    args = parser.parse_args()

    selected = FEATURE_SETS if args.feature_set == "all" else [args.feature_set]
    for feature_set in selected:
        print(f"\nRunning feature set: {feature_set} "
              f"({feature_dimension(feature_set)} dimensions)")
        if args.cross_evaluate:
            cross_evaluate_feature_set(feature_set)
        elif args.evaluate_unseen_snrs:
            if feature_set != "mfcc_all":
                raise ValueError("--evaluate-unseen-snrs is for the full MFCC model (mfcc_all).")
            svm = Train_SVM(mode="noise", feature_set=feature_set)
            svm.load_model()
            svm.evaluate_unseen_snrs([0, 5, 10, 15, 20])
        elif args.evaluate_ravdess:
            for train_mode, train_name in [("no_noise", "clean"), ("noise", "noise")]:
                svm = Train_SVM(mode=train_mode, feature_set=feature_set)
                svm.load_model()
                for vocal_channel in ("speech", "song"):
                    svm.evaluate(
                        test=f"ravdess_{vocal_channel}",
                        condition=f"train {train_name} / test RAVDESS {vocal_channel}",
                        output_tag=f"train_{train_name}_test_ravdess_{vocal_channel}",
                    )
        else:
            run_feature_set(feature_set)


if __name__ == "__main__":
    main()
