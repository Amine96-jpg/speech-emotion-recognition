
from pathlib import Path
import argparse
import csv
import os
import time

import librosa
import pandas as pd
import torch

from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from lalm_labels import verifier_reponse


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = PROJECT_ROOT / "configs" / "lalm_prompt.txt"
SPLITS_PATH = PROJECT_ROOT / "data" / "ravdess_meta.csv"

AUDIO_DIR = PROJECT_ROOT / "data" / "preprocessed" / "ravdess"
RESULTS_DIR = PROJECT_ROOT / "results" / "qwen_omni"
RESULTS_PATH = RESULTS_DIR / "lalm_omni_ravdess.csv"

COLONNES = [
    "filename",
    "vocal_channel",
    "vraie_emotion",
    "reponse_brute",
    "prediction",
    "sortie_valide",
    "prediction_correcte",
    "latence_s",
]


def charger_test_set():
    df = pd.read_csv(SPLITS_PATH)
    test_df = df.copy()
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
                    "audio": str(fichier_audio),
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
        return_tensors="pt",
        padding=True,
    )

    inputs = inputs.to("cuda:0").to(torch.bfloat16)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    debut = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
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
    processor = Qwen2_5OmniProcessor.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=True,
    )

    print("Chargement du modèle...")
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "9GiB", "cpu": "24GiB"},
        attn_implementation="sdpa",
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
            "vocal_channel": exemple["vocal_channel"],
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
            f"Omni={reponse_brute!r} | "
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
