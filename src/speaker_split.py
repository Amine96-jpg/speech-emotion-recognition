"""
Création de séparations train / validation / test par locuteur.

Aucun locuteur ne doit être partagé entre les trois ensembles.
"""

from pathlib import Path
import csv
import random


def read_metadata(metadata_path: str) -> list[dict]:
    """Lit le fichier CSV de métadonnées CREMA-D."""
    with open(metadata_path, "r", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def split_speakers(
    speaker_ids: list[str],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[set[str], set[str], set[str]]:
    """
    Sépare les locuteurs en train, validation et test.

    Les proportions visées sont 70 % / 15 % / 15 %.
    """
    unique_speakers = sorted(set(speaker_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_speakers)

    n_speakers = len(unique_speakers)
    n_train = int(n_speakers * train_ratio)
    n_validation = int(n_speakers * validation_ratio)

    train_speakers = set(unique_speakers[:n_train])
    validation_speakers = set(
        unique_speakers[n_train:n_train + n_validation]
    )
    test_speakers = set(unique_speakers[n_train + n_validation:])

    return train_speakers, validation_speakers, test_speakers


def add_split_column(
    rows: list[dict],
    train_speakers: set[str],
    validation_speakers: set[str],
    test_speakers: set[str],
) -> list[dict]:
    """Ajoute une colonne split à chaque ligne des métadonnées."""
    for row in rows:
        speaker_id = row["speaker_id"]

        if speaker_id in train_speakers:
            row["split"] = "train"
        elif speaker_id in validation_speakers:
            row["split"] = "validation"
        elif speaker_id in test_speakers:
            row["split"] = "test"
        else:
            raise ValueError(f"Locuteur inconnu : {speaker_id}")

    return rows


def validate_splits(rows: list[dict]) -> None:
    """Vérifie qu'aucun locuteur n'est présent dans plusieurs ensembles."""
    speakers_by_split = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    for row in rows:
        speakers_by_split[row["split"]].add(row["speaker_id"])

    train_speakers = speakers_by_split["train"]
    validation_speakers = speakers_by_split["validation"]
    test_speakers = speakers_by_split["test"]

    assert train_speakers.isdisjoint(validation_speakers)
    assert train_speakers.isdisjoint(test_speakers)
    assert validation_speakers.isdisjoint(test_speakers)


def save_split_metadata(rows: list[dict], output_path: str) -> None:
    """Sauvegarde les métadonnées avec la colonne split."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "path",
        "file_name",
        "speaker_id",
        "sentence_id",
        "emotion",
        "label_id",
        "split",
    ]

    with output_file.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    INPUT_PATH = "data/crema_d_metadata.csv"
    OUTPUT_PATH = "data/crema_d_splits.csv"

    metadata = read_metadata(INPUT_PATH)

    speaker_ids = [row["speaker_id"] for row in metadata]

    train_speakers, validation_speakers, test_speakers = split_speakers(
        speaker_ids=speaker_ids,
        train_ratio=0.70,
        validation_ratio=0.15,
        seed=42,
    )

    metadata = add_split_column(
        rows=metadata,
        train_speakers=train_speakers,
        validation_speakers=validation_speakers,
        test_speakers=test_speakers,
    )

    validate_splits(metadata)
    save_split_metadata(metadata, OUTPUT_PATH)

    print("Séparation créée avec succès.")
    print(f"Train : {len(train_speakers)} locuteurs")
    print(f"Validation : {len(validation_speakers)} locuteurs")
    print(f"Test : {len(test_speakers)} locuteurs")
