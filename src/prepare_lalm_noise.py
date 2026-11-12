from pathlib import Path
import argparse

import kagglehub
import pandas as pd
import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data/noise_splits.csv"
OUTPUT_DIR = ROOT / "data/preprocessed/noise"

TARGET_HZ = 16000
TARGET_LENGTH = 48000


def preprocess_noise(filepath):
    data, sr = sf.read(
        filepath, dtype="float32", always_2d=True
    )

    waveform = torch.from_numpy(data.T.copy())

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != TARGET_HZ:
        waveform = torchaudio.transforms.Resample(
            orig_freq=sr,
            new_freq=TARGET_HZ
        )(waveform)

    maximum = waveform.abs().max()
    if maximum > 0:
        waveform = waveform / maximum

    if waveform.shape[1] == 0:
        raise ValueError(f"Audio vide : {filepath}")

    if waveform.shape[1] > TARGET_LENGTH:
        waveform = waveform[:, :TARGET_LENGTH]

    while waveform.shape[1] < TARGET_LENGTH:
        missing = TARGET_LENGTH - waveform.shape[1]
        waveform = torch.cat(
            [waveform, waveform[:, :missing]], dim=1
        )

    return waveform.squeeze(0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    source = Path(kagglehub.dataset_download(
        "moazabdeljalil/back-ground-noise"
    ))

    files = {p.name: p for p in source.rglob("*.wav")}
    df = pd.read_csv(CSV_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = df if args.limit is None else df.head(args.limit)

    for i, row in enumerate(rows.itertuples(index=False), 1):
        filename = row.filename
        destination = OUTPUT_DIR / filename

        if destination.exists():
            print(f"[{i}] Déjà présent : {filename}")
            continue

        waveform = preprocess_noise(files[filename])

        sf.write(
            destination,
            waveform,
            TARGET_HZ,
            subtype="PCM_16"
        )

        print(f"[{i}] Créé : {filename}")

    print("Prétraitement terminé.")


if __name__ == "__main__":
    main()
