# Expérimentation complémentaire : Qwen2-Audio

## Présentation

Cette expérimentation utilise le modèle Qwen/Qwen2-Audio-7B-Instruct en zéro-shot pour la reconnaissance des émotions vocales.

Elle est conservée à titre complémentaire et ne fait pas partie de la comparaison principale du projet, qui repose sur MFCC + SVM, Wav2Vec2 et Qwen2.5-Omni.

## Protocole expérimental

- CREMA-D : 820 enregistrements par condition Clean, Seen et Unseen.
- Conditions bruitées : SNR de 10 dB.
- RAVDESS : 1 056 enregistrements Speech et 828 enregistrements Song.
- LISTEN : protocole adapté comprenant 3 507 tâches, dont 3 505 évaluables.

## Organisation

- `src/` : scripts de l'expérimentation.
- `results/` : prédictions, métriques, matrices de confusion et analyses statistiques.

Les données, le prompt et les modules communs restent dans les dossiers principaux du projet.

## Exécution

Depuis la racine du dépôt, dans l'environnement Python du projet :

    python experiments/qwen_audio/src/lalm_clean_harmonise.py
    python experiments/qwen_audio/src/lalm_robustness.py --condition seen
    python experiments/qwen_audio/src/lalm_robustness.py --condition unseen
    python experiments/qwen_audio/src/lalm_ravdess.py

Pour LISTEN sur ICE :

    module load arrow/24.0.0
    python experiments/qwen_audio/src/lalm_listen.py

Analyse LISTEN sans relancer les inférences :

    python experiments/qwen_audio/src/lalm_listen_analysis.py

Le script historique lalm_qwen.py est désactivé.
Le script lalm_clean_harmonise.py constitue la version de référence pour la condition Clean.

## Archivage

Les 24 fichiers de résultats ont été conservés sans modification.
Seuls les chemins et les imports des scripts ont été adaptés à la nouvelle organisation du dépôt.

