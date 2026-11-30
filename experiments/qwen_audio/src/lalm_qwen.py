# SCRIPT HISTORIQUE — NE PAS EXECUTER
# Ancienne evaluation Clean sur les audios bruts de CREMA-D.
# Version officielle : src/lalm_clean_harmonise.py
# Ce script est conserve uniquement pour la tracabilite.

raise SystemExit(
    "Script historique desactive. "
    "Utiliser src/lalm_clean_harmonise.py."
)


from pathlib import Path
import argparse
import csv
import os
import time

import librosa
import pandas as pd
import torch

from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3] / 'src'))
from lalm_labels import verifier_reponse


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROMPT_PATH = PROJECT_ROOT / "configs" / "lalm_prompt.txt"
SPLITS_PATH = PROJECT_ROOT / "data" / "crema_d_splits.csv"
AUDIO_DIR = PROJECT_ROOT / "data" / "raw" / "crema-d"

RESULTS_DIR = PROJECT_ROOT / "experiments" / "qwen_audio" / "results"
RESULTS_PATH = RESULTS_DIR / "lalm_clean.csv"

COLONNES = [
    "filename",
    "vraie_emotion",
    "reponse_brute",
    "prediction",
    "sortie_valide",
    "prediction_correcte",
    "latence_s",
]


def charger_test_set():
    df = pd.read_csv(SPLITS_PATH)
    test_df = df[df["split"] == "test"].copy()
    return test_df.sort_values("filename").reset_index(drop=True)


def charger_resultats_existants():
    if not RESULTS_PATH.exists():
        return set()

    df = pd.read_csv(RESULTS_PATH)

    if "filename" not in df.columns:
        raise ValueError("Le CSV existant ne contient pas filename.")

    if df["filename"].duplicated().any():
        raise ValueError("Des fichiers audio sont présents plusieurs fois.")

    return set(df["filename"].dropna().astype(str))


def preparer_conversation(fichier_audio, prompt):
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio",
                    "audio_url": str(fichier_audio),
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]


def predire(fichier_audio, prompt, processor, model):
    sampling_rate = processor.feature_extractor.sampling_rate

    audio, _ = librosa.load(
        fichier_audio,
        sr=sampling_rate,
    )

    conversation = preparer_conversation(fichier_audio, prompt)

    texte = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=texte,
        audio=[audio],
        sampling_rate=sampling_rate,
        return_tensors="pt",
        padding=True,
    )

    inputs = inputs.to(model.device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    debut = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=False,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latence = time.perf_counter() - debut

    generated_ids = generated_ids[
        :, inputs.input_ids.size(1):
    ]

    reponse_brute = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    return reponse_brute, latence


def sauvegarder_ligne(resultat):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fichier_existe = RESULTS_PATH.exists()

    with open(RESULTS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLONNES)

        if not fichier_existe or RESULTS_PATH.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(resultat)
        f.flush()
        os.fsync(f.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Nombre maximal de nouveaux audios à traiter.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être supérieur à zéro.")

    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    test_df = charger_test_set()

    print(f"Nombre d'audios du test set : {len(test_df)}")

    deja_traites = charger_resultats_existants()

    restants = test_df[
        ~test_df["filename"].isin(deja_traites)
    ].copy()

    print(f"Audios déjà traités : {len(deja_traites)}")
    print(f"Audios restants : {len(restants)}")

    if args.limit is not None:
        restants = restants.head(args.limit)

    if restants.empty:
        print("Aucun nouvel audio à traiter.")
        return

    fichiers_manquants = [
        nom for nom in restants["filename"]
        if not (AUDIO_DIR / nom).is_file()
    ]

    if fichiers_manquants:
        raise FileNotFoundError(
            f"Audios manquants : {fichiers_manquants[:5]}"
        )

    print("\nChargement du processor...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    print("Chargement du modèle...")
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    print("\nWarm-up du modèle...")
    fichier_warmup = AUDIO_DIR / restants.iloc[0]["filename"]

    # Le warm-up ne sera pas enregistré ni comptabilisé.
    predire(fichier_warmup, prompt, processor, model)

    print("Warm-up terminé.\n")

    for numero, (_, exemple) in enumerate(restants.iterrows(), start=1):
        fichier_audio = AUDIO_DIR / exemple["filename"]
        vraie_emotion = exemple["label"]

        reponse_brute, latence = predire(
            fichier_audio,
            prompt,
            processor,
            model,
        )

        resultat = verifier_reponse(reponse_brute)

        prediction = resultat["etiquette"]
        sortie_valide = bool(resultat["sortie_valide"])
        correcte = sortie_valide and prediction == vraie_emotion

        ligne = {
            "filename": exemple["filename"],
            "vraie_emotion": vraie_emotion,
            "reponse_brute": reponse_brute,
            "prediction": prediction,
            "sortie_valide": sortie_valide,
            "prediction_correcte": correcte,
            "latence_s": latence,
        }

        sauvegarder_ligne(ligne)

        print(
            f"[{numero}/{len(restants)}] "
            f"{exemple['filename']} | "
            f"vérité={vraie_emotion} | "
            f"Qwen={reponse_brute!r} | "
            f"prediction={prediction} | "
            f"correcte={correcte} | "
            f"latence={latence:.2f}s",
            flush=True,
        )

    print(f"\nRésultats sauvegardés dans : {RESULTS_PATH}")

    resultats_df = pd.read_csv(RESULTS_PATH)
    print(f"Nombre de résultats enregistrés : {len(resultats_df)}")


if __name__ == "__main__":
    main()
