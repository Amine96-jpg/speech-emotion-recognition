from pathlib import Path
import argparse
import pandas as pd
import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data/raw/crema-d"
OUT_DIR = ROOT / "data/preprocessed/crema-d"
CSV_PATH = ROOT / "data/crema_d_splits.csv"

TARGET_HZ = 16000
TARGET_LENGTH = 16000 * 3


def preprocess_audio(filepath):
    waveform, sr = sf.read(
        filepath, dtype="float32", always_2d=True
    )
    waveform = torch.from_numpy(waveform.T)

    if waveform.shape[0] > 1:
        waveform = torch.mean(
            waveform, dim=0, keepdim=True
        )

    if sr != TARGET_HZ:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=TARGET_HZ
        )
        waveform = resampler(waveform)

    max_val = waveform.abs().max()
    if max_val > 0:
        waveform = waveform / max_val

    if waveform.shape[1] > TARGET_LENGTH:
        waveform = waveform[:, :TARGET_LENGTH]
    elif waveform.shape[1] < TARGET_LENGTH:
        padding = torch.zeros(
            (1, TARGET_LENGTH - waveform.shape[1])
        )
        waveform = torch.cat(
            [waveform, padding], dim=1
        )

    return waveform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    df = pd.read_csv(CSV_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fichiers = df["filename"].drop_duplicates().tolist()

    if args.limit is not None:
        fichiers = fichiers[:args.limit]

    crees = 0
    existants = 0
    manquants = []

    for i, filename in enumerate(fichiers, 1):
        source = RAW_DIR / filename
        destination = OUT_DIR / filename

        if destination.exists():
            existants += 1
            continue

        if not source.exists():
            manquants.append(filename)
            print(f"[{i}] SOURCE ABSENTE : {filename}")
            continue

        waveform = preprocess_audio(source)

        sf.write(
            destination,
            waveform.squeeze(0).numpy(),
            TARGET_HZ,
            subtype="PCM_16",
        )

        crees += 1
        if i <= 5 or i % 500 == 0:
            print(f"[{i}/{len(fichiers)}] Créé : {filename}")

    print("\nPrétraitement terminé.")
    print("Fichiers créés :", crees)
    print("Déjà existants :", existants)
    print("Sources manquantes :", len(manquants))

    for filename in manquants:
        print(" -", filename)


if __name__ == "__main__":
    main()
