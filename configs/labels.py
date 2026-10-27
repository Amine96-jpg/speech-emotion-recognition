"""
Étiquettes communes utilisées dans tout le projet.
L'ordre des classes doit rester identique pour tous les modèles.
"""

EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
]

LABEL_TO_ID = {
    "anger": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5,
}

ID_TO_LABEL = {
    0: "anger",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
}

FRENCH_LABELS = {
    "anger": "colère",
    "disgust": "dégoût",
    "fear": "peur",
    "happy": "joie",
    "neutral": "neutre",
    "sad": "tristesse",
}

NUM_LABELS = 6
