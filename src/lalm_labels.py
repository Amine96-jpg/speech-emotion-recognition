"""
Vérification des réponses textuelles du modèle audio-langage.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.labels import LABEL_TO_ID


# Variantes lexicales acceptées
NORMALISATION = {
    "anger": "anger",
    "angry": "anger",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "happy": "happy",
    "happiness": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "sadness": "sad",
}


def verifier_reponse(reponse_brute: str) -> dict:
    """Normalise et vérifie la réponse du modèle."""

    reponse_normalisee = reponse_brute.strip().lower()

    etiquette = NORMALISATION.get(reponse_normalisee)

    est_valide = etiquette in LABEL_TO_ID if etiquette else False

    return {
        "reponse_brute": reponse_brute,
        "etiquette": etiquette if est_valide else None,
        "label_id": LABEL_TO_ID[etiquette] if est_valide else None,
        "sortie_valide": est_valide,
    }