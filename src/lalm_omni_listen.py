from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import time

import librosa
import pandas as pd
import pyarrow.parquet as pq
import torch

from transformers import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "listen" / "data"
RESULTS_DIR = PROJECT_ROOT / "results" / "qwen_omni"
RESULTS_PATH = RESULTS_DIR / "lalm_omni_listen.csv"

SEED = 42
N_NEUTRAL = 300
N_MATCHED = 300

DATASET_REVISION = (
    "f6397b5bfedd85ae41b80dac13e95bb55adf0a35"
)

EMOTIONS_SUPPLEMENTAIRES = [
    "neutral",
    "sadness",
    "surprise",
    "happiness",
    "fear",
    "anger",
    "excitement",
    "frustration",
]


# --------------------------------------------------
# Chargement des metadonnees
# --------------------------------------------------

def charger_donnees():
    fichiers = sorted(DATA_DIR.glob("train-*.parquet"))

    if not fichiers:
        raise FileNotFoundError(
            "Fichiers LISTEN introuvables."
        )

    colonnes = [
        "id",
        "experiment_type",
        "question",
        "choices",
        "answer",
        "transcription",
        "implicit_emotion",
        "explicit_emotion",
        "dataset_source",
    ]

    blocs = []

    for fichier in fichiers:
        bloc = pq.read_table(
            fichier,
            columns=colonnes,
        ).to_pandas()

        bloc["parquet_file"] = str(fichier)
        bloc["row_index"] = range(len(bloc))

        blocs.append(bloc)

    df = pd.concat(blocs, ignore_index=True)

    df["base_id"] = df["id"]

    masque = df["experiment_type"].isin(
        ["2A", "2B", "3A", "3B"]
    )

    df.loc[masque, "base_id"] = (
        df.loc[masque, "id"].str.replace(
            r"_(2A|2B|3A|3B)$",
            "",
            regex=True,
        )
    )

    return df


# --------------------------------------------------
# Preparation des choix
# --------------------------------------------------

def preparer_choix(choices, base_id):
    choices = sorted(set(str(c) for c in choices))

    cle = f"{SEED}:{base_id}"

    seed_local = int(
        hashlib.sha256(cle.encode()).hexdigest()[:16],
        16,
    )

    rng = random.Random(seed_local)
    rng.shuffle(choices)

    return choices


def echantillonner(df, n):
    df = df.sort_values("base_id")

    if len(df) <= n:
        return df.reset_index(drop=True)

    return df.sample(
        n=n,
        random_state=SEED,
    ).sort_values("base_id").reset_index(drop=True)


# --------------------------------------------------
# Construction du protocole
# --------------------------------------------------

def construire_protocole(df):
    taches = []

    def ajouter(exemple, condition, modalite,
                choices, reference):

        if not reference or reference not in choices:
            return

        ligne = exemple.to_dict()

        ligne.update({
            "condition": condition,
            "modalite": modalite,
            "choices": preparer_choix(
                choices,
                exemple["base_id"],
            ),
            "vraie_emotion": reference,
            "task_id": (
                f"{condition}:"
                f"{exemple['base_id']}"
            ),
        })

        taches.append(ligne)

    # Experience 1 : Neutral-Text
    neutral = df[df.experiment_type == "1"].copy()

    neutral = neutral[
        neutral.apply(
            lambda r: r["answer"] in r["choices"],
            axis=1,
        )
    ]

    neutral = echantillonner(neutral, N_NEUTRAL)

    for _, r in neutral.iterrows():
        for condition, modalite in [
            ("1_text", "text"),
            ("1_audio", "audio"),
            ("1_audio_and_text", "audio_text"),
        ]:
            ajouter(
                r, condition, modalite,
                r["choices"], r["answer"],
            )

    # Experiences 2 et 3 : donnees appariees
    for numero in ["2", "3"]:

        texte = df[
            df.experiment_type == numero + "A"
        ].set_index("base_id", drop=False)

        audio = df[
            df.experiment_type == numero + "B"
        ].set_index("base_id", drop=False)

        communs = sorted(
            set(texte.index) & set(audio.index)
        )

        paires = []

        for identifiant in communs:
            a = texte.loc[identifiant]
            b = audio.loc[identifiant]

            if numero == "2":
                # Memes choix pour les trois modalites.
                if set(a["choices"]) != set(b["choices"]):
                    continue

                choices = list(b["choices"])

                if b["answer"] not in choices:
                    continue

                ref_texte = a["answer"]

            else:
                # Extension des choix inspiree
                # du script officiel LISTEN.
                choices = sorted(
                    set(a["choices"])
                    | set(b["choices"])
                    | set(EMOTIONS_SUPPLEMENTAIRES)
                )

                ref_texte = a["explicit_emotion"]

                if not ref_texte:
                    continue

                if ref_texte not in choices:
                    continue

                if b["answer"] not in choices:
                    continue

            paires.append((
                a, b, choices, ref_texte
            ))

        if numero == "2":
            rng = random.Random(SEED)

            paires = rng.sample(
                paires,
                min(N_MATCHED, len(paires)),
            )

        for a, b, choices, ref_texte in paires:

            ajouter(
                a, numero + "A", "text",
                choices, ref_texte,
            )

            ajouter(
                b, numero + "B", "audio",
                choices, b["answer"],
            )

            ajouter(
                b, numero + "C", "audio_text",
                choices, b["answer"],
            )

    # Experience 4 : Paralinguistic
    para = df[df.experiment_type == "4"]

    for _, r in para.iterrows():
        ajouter(
            r, "4", "audio",
            r["choices"], r["answer"],
        )

    protocole = pd.DataFrame(taches)

    if protocole["task_id"].duplicated().any():
        raise ValueError(
            "Identifiants de taches dupliques."
        )

    return protocole


# --------------------------------------------------

# --------------------------------------------------
# Construction du prompt
# --------------------------------------------------

def construire_prompt(exemple):

    choices = exemple["choices"]

    lettres = [
        chr(65 + i) for i in range(len(choices))
    ]

    options = "\n".join(
        f"{lettre}. {emotion}"
        for lettre, emotion in zip(lettres, choices)
    )

    parties = []

    if exemple["modalite"] in ["text", "audio_text"]:
        parties.append(
            f'Transcription: {exemple["transcription"]}'
        )

    parties.append(exemple["question"])
    parties.append(options)

    parties.append(
        "Answer with exactly one letter from: "
        + ", ".join(lettres)
        + ". Do not provide an explanation."
    )

    return "\n\n".join(parties)


# --------------------------------------------------
# Lecture des audios Parquet
# --------------------------------------------------

def charger_audio(exemple, sampling_rate):

    pf = pq.ParquetFile(exemple["parquet_file"])
    index = int(exemple["row_index"])

    for i in range(pf.num_row_groups):

        n = pf.metadata.row_group(i).num_rows

        if index < n:

            table = pf.read_row_group(
                i,
                columns=["audio"],
            )

            contenu = table["audio"][index].as_py()

            if not contenu or not contenu.get("bytes"):
                raise ValueError(
                    "Audio absent : " + exemple["task_id"]
                )

            audio, _ = librosa.load(
                io.BytesIO(contenu["bytes"]),
                sr=sampling_rate,
                mono=True,
            )

            return audio

        index -= n

    raise IndexError("Index audio introuvable.")


# --------------------------------------------------
# Inference Qwen
# --------------------------------------------------

def predire(exemple, processor, model):

    prompt = construire_prompt(exemple)
    modalite = exemple["modalite"]

    contenu = []
    audio = None

    if modalite in ["audio", "audio_text"]:

        sampling_rate = (
            processor.feature_extractor.sampling_rate
        )

        audio = charger_audio(
            exemple,
            sampling_rate,
        )

        if len(audio) == 0:
            raise ValueError("ERROR_EMPTY_AUDIO")

        contenu.append({
            "type": "audio",
            "audio": "listen_audio.wav",
        })

    contenu.append({
        "type": "text",
        "text": prompt,
    })

    conversation = [{
        "role": "user",
        "content": contenu,
    }]

    texte = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    kwargs = {
        "text": texte,
        "return_tensors": "pt",
        "padding": True,
    }

    if audio is not None:
        kwargs["audio"] = [audio]

    kwargs["return_attention_mask"] = True

    inputs = processor(**kwargs)

    if inputs.get("attention_mask") is None:
        inputs["attention_mask"] = torch.ones_like(
            inputs["input_ids"]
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

    reponse = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    return reponse, latence


# --------------------------------------------------
# Validation des reponses
# --------------------------------------------------

def verifier_reponse(reponse, choices):

    texte = reponse.strip().upper()

    match = re.fullmatch(
        r"([A-Z])[.)]?",
        texte,
    )

    if not match:
        return "", "", False

    lettre = match.group(1)
    index = ord(lettre) - ord("A")

    if not 0 <= index < len(choices):
        return "", "", False

    return lettre, choices[index], True


# --------------------------------------------------
# Verification du protocole
# --------------------------------------------------


COLONNES = [
    "task_id",
    "base_id",
    "condition",
    "modalite",
    "dataset_source",
    "question",
    "choices",
    "vraie_emotion",
    "implicit_emotion",
    "explicit_emotion",
    "lettre_attendue",
    "reponse_brute",
    "lettre_predite",
    "prediction",
    "sortie_valide",
    "prediction_correcte",
    "latence_s",
]


def charger_resultats_existants():

    if not RESULTS_PATH.exists():
        return set()

    if RESULTS_PATH.stat().st_size == 0:
        return set()

    df = pd.read_csv(RESULTS_PATH)

    if list(df.columns) != COLONNES:
        raise ValueError(
            "Colonnes du CSV incompatibles."
        )

    if df["task_id"].duplicated().any():
        raise ValueError(
            "Taches dupliquees dans les resultats."
        )

    return set(df["task_id"].astype(str))


def sauvegarder_ligne(ligne):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    nouveau = (
        not RESULTS_PATH.exists()
        or RESULTS_PATH.stat().st_size == 0
    )

    with open(
        RESULTS_PATH,
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=COLONNES,
        )

        if nouveau:
            writer.writeheader()

        writer.writerow(ligne)

        f.flush()
        os.fsync(f.fileno())


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit etre positif.")

    df = charger_donnees()
    protocole = construire_protocole(df)

    print("\n=== PROTOCOLE LISTEN ===")

    print(
        protocole.groupby(
            ["condition", "modalite"]
        ).size().to_string()
    )

    print("\nTotal des taches :", len(protocole))

    deja_traites = charger_resultats_existants()

    inconnus = deja_traites - set(protocole["task_id"])

    if inconnus:
        raise ValueError(
            "Resultats incompatibles avec le protocole."
        )

    restants = protocole[
        ~protocole["task_id"].isin(deja_traites)
    ].copy()

    print("Deja traitees :", len(deja_traites))
    print("Restantes :", len(restants))

    if args.prepare_only:
        return

    if args.limit is not None:
        restants = restants.head(args.limit)

    if restants.empty:
        print("Aucune nouvelle tache.")
        return

    print("\nChargement du processor...")

    processor = Qwen2_5OmniProcessor.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=True,
    )

    print("Chargement du modele...")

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

    print("\nWarm-up du modele...")

    for _, exemple in restants.iterrows():
        try:
            predire(exemple, processor, model)
            break
        except ValueError as e:
            if str(e) != "ERROR_EMPTY_AUDIO":
                raise
            print("Warm-up ignore :", exemple["task_id"])

    print("Warm-up termine.")

    debut_total = time.perf_counter()

    for numero, (_, r) in enumerate(
        restants.iterrows(),
        start=1,
    ):

        try:
            reponse, latence = predire(
                r,
                processor,
                model,
            )
        except ValueError as e:
            if str(e) != "ERROR_EMPTY_AUDIO":
                raise

            reponse = "ERROR_EMPTY_AUDIO"
            latence = float("nan")

            print(
                "Audio non evaluable :", r["task_id"],
                flush=True,
            )

        lettre, prediction, valide = verifier_reponse(
            reponse,
            r["choices"],
        )

        correcte = (
            valide
            and prediction == r["vraie_emotion"]
        )

        lettre_attendue = chr(
            65 + r["choices"].index(
                r["vraie_emotion"]
            )
        )

        ligne = {
            "task_id": r["task_id"],
            "base_id": r["base_id"],
            "condition": r["condition"],
            "modalite": r["modalite"],
            "dataset_source": r["dataset_source"],
            "question": r["question"],
            "choices": json.dumps(
                r["choices"],
                ensure_ascii=False,
            ),
            "vraie_emotion": r["vraie_emotion"],
            "implicit_emotion": r["implicit_emotion"],
            "explicit_emotion": r["explicit_emotion"],
            "lettre_attendue": lettre_attendue,
            "reponse_brute": reponse,
            "lettre_predite": lettre,
            "prediction": prediction,
            "sortie_valide": valide,
            "prediction_correcte": correcte,
            "latence_s": latence,
        }

        sauvegarder_ligne(ligne)

        print(
            f"[{numero}/{len(restants)}] "
            f"{r['task_id']} | "
            f"reference={r['vraie_emotion']} | "
            f"Omni={reponse!r} | "
            f"prediction={prediction} | "
            f"valide={valide} | "
            f"correcte={correcte} | "
            f"latence={latence:.2f}s",
            flush=True,
        )

    duree = time.perf_counter() - debut_total

    print("\nResultats :", RESULTS_PATH)
    print("Duree execution :", round(duree, 2), "s")

    resultats = pd.read_csv(RESULTS_PATH)

    print("Total enregistre :", len(resultats))


if __name__ == "__main__":
    main()
