
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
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
from src.mfcc_features import extract_features


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "crema_d_splits.csv"
RESULTS = ROOT / "results" / "mfcc_svm"
RESULTS.mkdir(parents=True, exist_ok=True)


# 1. Load the existing metadata
df = pd.read_csv(CSV_PATH)

print("Number of samples:", len(df))
print(df["split"].value_counts())


# 2. Verify speaker-disjoint split
groups = {
    split: set(df.loc[df["split"] == split, "speaker_id"])
    for split in ["train", "val", "test"]
}

assert groups["train"].isdisjoint(groups["val"])
assert groups["train"].isdisjoint(groups["test"])
assert groups["val"].isdisjoint(groups["test"])


# 3. Extract MFCC + acoustic features
X = []
y = []
splits = []

for _, row in df.iterrows():
    # Paths in CSV are relative to the data directory
    path = (CSV_PATH.parent / row["filepath"]).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Missing audio: {path}")

    features = extract_features(path)

    X.append(features)
    y.append(row["label"])
    splits.append(row["split"])

X = np.asarray(X)
y = np.asarray(y)
splits = np.asarray(splits)

print("Feature matrix shape:", X.shape)


# 4. Use existing splits
X_train = X[splits == "train"]
y_train = y[splits == "train"]

X_val = X[splits == "val"]
y_val = y[splits == "val"]

X_test = X[splits == "test"]
y_test = y[splits == "test"]


# 5. Train SVM
# TODO: grille pour choisir le meilleur paire de C/gamma
model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )
)

model.fit(X_train, y_train)


# 6. Evaluation
for name, X_eval, y_eval in [
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test)
]:
    prediction = model.predict(X_eval)

    accuracy = accuracy_score(y_eval, prediction)
    macro_f1 = f1_score(
        y_eval, prediction,
        labels=EMOTIONS,
        average="macro",
        zero_division=0
    )

    print(f"\n{name}")
    print("Accuracy:", accuracy)
    print("Macro-F1:", macro_f1)

    print(classification_report(
        y_eval, prediction,
        labels=EMOTIONS,
        zero_division=0
    ))


# 7. Confusion matrix
ConfusionMatrixDisplay.from_estimator(
    model,
    X_test,
    y_test,
    labels=EMOTIONS,
    xticks_rotation=45
)

plt.tight_layout()
plt.savefig(RESULTS / "confusion_matrix.png")
plt.close()


# 8. Save model
joblib.dump(model, RESULTS / "svm_model.joblib")

print("\nModel saved successfully.")
