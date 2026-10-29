from pathlib import Path
import time

import pandas as pd
import torch
import librosa

from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

from lalm_labels import verifier_reponse


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROMPT_PATH = PROJECT_ROOT / "configs" / "lalm_prompt.txt"
SPLITS_PATH = PROJECT_ROOT / "data" / "crema_d_splits.csv"
AUDIO_DIR = PROJECT_ROOT / "data" / "raw" / "crema-d"

EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
]


def charger_prompt():
    """Charge le prompt zéro-shot."""
    return PROMPT_PATH.read_text(encoding="utf-8")


def charger_test_set():
    """Charge uniquement le test set CREMA-D."""
    df = pd.read_csv(SPLITS_PATH)
    return df[df["split"] == "test"].copy()


# --------------------------------------------------
# Chargement des données
# --------------------------------------------------

prompt = charger_prompt()
test_df = charger_test_set()

# Prendre exactement un exemple de chaque émotion
exemples = (
    test_df
    .groupby("label", sort=False)
    .head(1)
)

# Remettre les émotions dans un ordre fixe
exemples = (
    exemples
    .set_index("label")
    .loc[EMOTIONS]
    .reset_index()
)

print("=== Exemples sélectionnés ===")

for _, exemple in exemples.iterrows():
    print(
        f"{exemple['label']:8s} -> "
        f"{exemple['filename']}"
    )


# --------------------------------------------------
# Charger Qwen UNE SEULE FOIS
# --------------------------------------------------

print("\nChargement du processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Chargement du modèle...")

model = Qwen2AudioForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

print("Modèle prêt.\n")


# --------------------------------------------------
# Inférence sur les 6 émotions
# --------------------------------------------------

resultats = []

for _, exemple in exemples.iterrows():

    fichier_audio = AUDIO_DIR / exemple["filename"]
    vraie_emotion = exemple["label"]

    print("=" * 50)
    print(f"Audio         : {fichier_audio.name}")
    print(f"Vraie émotion : {vraie_emotion}")

    # Charger l'audio à la fréquence attendue par Qwen
    sampling_rate = processor.feature_extractor.sampling_rate

    audio, _ = librosa.load(
        fichier_audio,
        sr=sampling_rate,
    )

    # Conversation audio + prompt
    conversation = [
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

    texte = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    # Préparer l'audio et le texte
    inputs = processor(
        text=texte,
        audio=[audio],
        sampling_rate=sampling_rate,
        return_tensors="pt",
        padding=True,
    )

    inputs = inputs.to(model.device)

    # Mesurer la latence
    debut = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=30,
        )

    latence = time.perf_counter() - debut

    # Garder uniquement la réponse générée
    generated_ids = generated_ids[
        :,
        inputs.input_ids.size(1):
    ]

    reponse_brute = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    # Validation
    resultat = verifier_reponse(reponse_brute)

    print(f"Réponse brute : {repr(reponse_brute)}")
    print(f"Prédiction    : {resultat['etiquette']}")
    print(f"Sortie valide : {resultat['sortie_valide']}")
    print(f"Latence       : {latence:.2f} s")

    resultats.append(
        {
            "filename": exemple["filename"],
            "vraie_emotion": vraie_emotion,
            "reponse_brute": reponse_brute,
            "prediction": resultat["etiquette"],
            "sortie_valide": resultat["sortie_valide"],
            "latence_s": latence,
        }
    )


# --------------------------------------------------
# Résumé
# --------------------------------------------------

resultats_df = pd.DataFrame(resultats)

print("\n")
print("=" * 60)
print("RÉSUMÉ DES 6 TESTS")
print("=" * 60)

print(
    resultats_df[
        [
            "vraie_emotion",
            "prediction",
            "sortie_valide",
            "latence_s",
        ]
    ].to_string(index=False)
)