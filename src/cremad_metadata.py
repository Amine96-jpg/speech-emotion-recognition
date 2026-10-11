"""
Création des métadonnées pour CREMA-D.

Le format courant des fichiers CREMA-D est :
1001_DFA_ANG_XX.wav

- 1001 : identifiant du locuteur
- DFA  : identifiant de la phrase
- ANG  : émotion
- XX   : code additionnel
"""

from pathlib import Path
import csv

from configs.labels import LABEL_TO_ID


CREMAD_EMOTION_MAP = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def parse_cremad_filename(audio_path: Path) -> dict | None:
    """
    Extrait les informations utiles d'un nom de fichier CREMA-D.

    Exemple :
    1001_DFA_ANG_XX.wav
    """
    parts = audio_path.stem.split("_")

    if len(parts) != 4:
        return None

    speaker_id, sentence_id, emotion_code, _ = parts

    if emotion_code not in CREMAD_EMOTION_MAP:
        return None

    emotion = CREMAD_EMOTION_MAP[emotion_code]

    return {
        "path": str(audio_path),
        "file_name": audio_path.name,
        "speaker_id": speaker_id,
        "sentence_id": sentence_id,
        "emotion": emotion,
        "label_id": LABEL_TO_ID[emotion],
    }


def build_metadata(data_dir: str) -> list[dict]:
    """Crée une liste de métadonnées à partir des fichiers WAV."""
    audio_dir = Path(data_dir)
    rows = []

    for audio_path in sorted(audio_dir.rglob("*.wav")):
        row = parse_cremad_filename(audio_path)

        if row is not None:
            rows.append(row)

    return rows


def save_metadata(rows: list[dict], output_path: str) -> None:
    """Sauvegarde les métadonnées dans un fichier CSV."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "path",
        "file_name",
        "speaker_id",
        "sentence_id",
        "emotion",
        "label_id",
    ]

    with output_file.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    CREMAD_PATH = "data/raw/crema-d"
    OUTPUT_PATH = "data/crema_d_metadata.csv"

    metadata = build_metadata(CREMAD_PATH)
    save_metadata(metadata, OUTPUT_PATH)

    print(f"{len(metadata)} fichiers ajoutés à {OUTPUT_PATH}")
