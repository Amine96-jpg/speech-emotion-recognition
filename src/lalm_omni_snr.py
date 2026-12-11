from pathlib import Path
import argparse
import csv
import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

import lalm_omni_clean as base
from lalm_labels import verifier_reponse
from noise_utils import add_noise_at_snr


ROOT = Path(__file__).resolve().parent.parent
PAIRINGS_DIR = ROOT / "data" / "pairings"
SPEECH_DIR = ROOT / "data" / "preprocessed" / "crema-d"
NOISE_DIR = ROOT / "data" / "preprocessed" / "noise"
RESULTS_DIR = ROOT / "results" / "qwen_omni"


def charger_paires(condition):
    chemin = PAIRINGS_DIR / f"test_{condition}_pairs.csv"
    df = pd.read_csv(chemin)

    df["filename"] = df["speech_filepath"].map(
        lambda x: Path(x).name
    )

    if len(df) != 820 or df["filename"].duplicated().any():
        raise ValueError("Paires de test invalides.")

    return df.sort_values("filename").reset_index(drop=True)


def preparer_audio(ligne):
    speech_path = SPEECH_DIR / Path(ligne["speech_filepath"]).name
    noise_path = NOISE_DIR / Path(ligne["noise_filepath"]).name

    speech, sr_s = sf.read(speech_path, dtype="float32")
    noise, sr_n = sf.read(noise_path, dtype="float32")

    if sr_s != 16000 or sr_n != 16000:
        raise ValueError("Fréquence audio inattendue.")

    if speech.shape != noise.shape:
        raise ValueError("Dimensions audio incompatibles.")

    mixed = add_noise_at_snr(
        speech, noise, snr_db=float(ligne["snr_db"])
    )

    if not np.isfinite(mixed).all():
        raise ValueError("Audio mélangé invalide.")

    return mixed


def predire_audio(audio, prompt, processor, model):
    # Utiliser le même format de conversation que pour Clean.
    conversation = base.preparer_conversation(
        Path("audio.wav"), prompt
    )

    texte = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=texte,
        audio=[audio],
        return_tensors="pt",
        padding=True,
    ).to("cuda:0").to(torch.bfloat16)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    import time
    debut = time.perf_counter()

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
            use_cache=True,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latence = time.perf_counter() - debut

    generated = generated[:, inputs.input_ids.size(1):]

    reponse = processor.batch_decode(
        generated,
        skip_special_tokens=True,
    )[0]

    return reponse, latence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=["seen", "unseen"],
        required=True,
    )
    parser.add_argument("--snr", type=int, choices=[0, 5, 10, 15, 20], required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être supérieur à zéro.")

    df = charger_paires(args.condition)
    df["snr_db"] = args.snr
    print("SNR :", args.snr, "dB")
    result_path = RESULTS_DIR / f"lalm_omni_{args.condition}_snr_{args.snr}db.csv"

    deja_traites = set()
    if result_path.exists():
        existants = pd.read_csv(result_path)
        if existants["filename"].duplicated().any():
            raise ValueError("Doublons dans le CSV existant.")
        deja_traites = set(existants["filename"])

    restants = df[~df["filename"].isin(deja_traites)].copy()

    print("Condition :", args.condition)
    print("Total :", len(df))
    print("Déjà traités :", len(deja_traites))
    print("Restants :", len(restants))

    if args.limit is not None:
        restants = restants.head(args.limit)

    if restants.empty:
        print("Aucun audio à traiter.")
        return

    # Vérifier les fichiers avant de charger Qwen.
    for _, ligne in restants.iterrows():
        speech = SPEECH_DIR / Path(ligne["speech_filepath"]).name
        noise = NOISE_DIR / Path(ligne["noise_filepath"]).name
        if not speech.is_file() or not noise.is_file():
            raise FileNotFoundError(f"{speech} ou {noise}")

    prompt = base.PROMPT_PATH.read_text(encoding="utf-8")

    print("Chargement du processor...")
    processor = Qwen2_5OmniProcessor.from_pretrained(
        base.MODEL_ID,
        revision=base.REVISION,
        local_files_only=True,
    )

    print("Chargement de Qwen2.5-Omni...")
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        base.MODEL_ID,
        revision=base.REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "36GiB", "cpu": "24GiB"},
        attn_implementation="sdpa",
    )
    model.eval()

    print("Warm-up...")
    audio = preparer_audio(restants.iloc[0])
    predire_audio(audio, prompt, processor, model)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    colonnes = base.COLONNES

    for numero, (_, ligne) in enumerate(restants.iterrows(), 1):
        audio = preparer_audio(ligne)
        reponse, latence = predire_audio(
            audio, prompt, processor, model
        )

        validation = verifier_reponse(reponse)
        prediction = validation["etiquette"]
        valide = bool(validation["sortie_valide"])
        correcte = valide and prediction == ligne["label"]

        resultat = {
            "filename": ligne["filename"],
            "vraie_emotion": ligne["label"],
            "reponse_brute": reponse,
            "prediction": prediction,
            "sortie_valide": valide,
            "prediction_correcte": correcte,
            "latence_s": latence,
        }

        existe = result_path.exists()

        with open(result_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=colonnes)
            if not existe or result_path.stat().st_size == 0:
                writer.writeheader()
            writer.writerow(resultat)
            f.flush()
            os.fsync(f.fileno())

        print(
            f"[{numero}/{len(restants)}] "
            f"{ligne['filename']} | "
            f"vérité={ligne['label']} | "
            f"prediction={prediction} | "
            f"correcte={correcte} | "
            f"latence={latence:.2f}s",
            flush=True,
        )

    print("Résultats :", result_path)
    print("Lignes enregistrées :", len(pd.read_csv(result_path)))


if __name__ == "__main__":
    main()
