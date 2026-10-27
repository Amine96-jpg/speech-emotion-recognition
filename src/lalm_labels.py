"""
Vérification des réponses textuelles du modèle audio-langage.

La réponse doit contenir exactement une des six étiquettes attendues.
La réponse brute est conservée pour analyser les erreurs.
"""

from configs.labels import LABEL_TO_ID


def verifier_reponse(reponse_brute: str) -> dict:
    """Vérifie une réponse après suppression des espaces extérieurs."""
    etiquette = reponse_brute.strip()
    est_valide = etiquette in LABEL_TO_ID

    return {
        "reponse_brute": reponse_brute,
        "etiquette": etiquette if est_valide else None,
        "label_id": LABEL_TO_ID[etiquette] if est_valide else None,
        "sortie_valide": est_valide,
    }


if __name__ == "__main__":
    exemples = [
        "happy",
        " anger \n",
        "joie",
        "Happy",
        "L'émotion est sad.",
        "anger ou fear",
        "",
    ]

    for exemple in exemples:
        print(verifier_reponse(exemple))
