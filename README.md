# Reconnaissance des émotions vocales

Projet de session en apprentissage automatique et traitement du signal. Nous étudions la reconnaissance des émotions dans la parole et la robustesse des modèles lorsque le signal audio est bruité.

## Objectifs

- Entraîner un modèle de référence **MFCC + SVM**.
- Comparer ses résultats à ceux d’un modèle **Wav2Vec2** ajusté pour la classification d’émotions.
- Évaluer un modèle audio-langage (**Qwen2.5-Omni-7B**) en zéro-shot.
- Comparer les performances sur audio propre, bruit vu et bruit non vu.
- Étudier les indices prosodiques avec RAVDESS et les indices lexicaux/acoustiques du LALM avec LISTEN.

## Jeux de données

- **CREMA-D** : jeu de données principal pour l’entraînement des modèles supervisés et l’évaluation des trois approches.
- **RAVDESS** : jeu complémentaire pour l’analyse de la prosodie.
- **LISTEN** : jeu complémentaire pour étudier la dépendance du LALM aux indices lexicaux et acoustiques.

RAVDESS et LISTEN ne sont pas utilisés pour l’entraînement supervisé des modèles sur CREMA-D.

## Classes d’émotions

Le projet utilise six classes :

- Colère (`anger`)
- Dégoût (`disgust`)
- Peur (`fear`)
- Joie (`happy`)
- Neutre (`neutral`)
- Tristesse (`sad`)

## Organisation du dépôt

- `configs/` : configurations des expériences.
- `data/` : emplacement des données et métadonnées. Les fichiers audio bruts ne sont pas versionnés sur GitHub.
- `notebooks/` : notebooks d’exploration et d’expérimentation.
- `results/` : tableaux, figures et résultats.
- `src/` : code source du projet.
- `results/qwen_omni/` : résultats du LALM principal.
- `experiments/qwen_audio/` : expérimentation complémentaire Qwen2-Audio.

## Conditions d’évaluation

Les trois approches sont évaluées sur les mêmes 820 enregistrements du jeu de test CREMA-D, dans trois conditions :

- **Clean** : audio propre.
- **Seen** : audio avec bruit vu pendant l’entraînement supervisé.
- **Unseen** : audio avec bruit non vu pendant l’entraînement supervisé.

Les conditions bruitées utilisent des paires audio-bruit fixes avec un SNR de 10 dB.

### Modes d’entraînement

Pour MFCC + SVM et Wav2Vec2, le protocole distingue :

- Entraînement sur audio propre.
- Entraînement avec augmentation de bruit.

Le protocole d’évaluation croisée prévoit de tester chaque modèle entraîné dans les trois conditions Clean, Seen et Unseen.

Qwen2.5-Omni est évalué en zéro-shot, sans entraînement ni ajustement supplémentaire. Les termes Seen et Unseen sont définis relativement aux bruits utilisés pour l’entraînement des modèles supervisés.

Les bruits non vus sont réservés à l’évaluation et ne doivent pas être utilisés pour l’entraînement.

## Exécution du modèle MFCC + SVM

Le paramètre `--feature-set` permet de choisir la configuration de caractéristiques à utiliser. Par exemple :

```bash
python -m src.train_svm --feature-set mfcc_all
```

Sans mode d’évaluation supplémentaire, le script exécute `run_feature_set`. Cette exécution :

- entraîne le modèle propre (`no_noise`), puis l’évalue sur le test propre ;
- entraîne le modèle avec augmentation de bruit (`noise`), puis l’évalue sur les tests avec bruit vu et non vu ;
- sauvegarde les deux modèles dans `results/mfcc_svm/`.

Il n’existe actuellement aucun argument permettant de lancer une seule combinaison, par exemple uniquement « entraînement propre + test propre ». Chaque mode exécute toutes les combinaisons qui lui sont associées.

### Évaluation croisée

```bash
python -m src.train_svm --feature-set mfcc_all --cross-evaluate
```

Ce mode charge les deux modèles sauvegardés et évalue chacun sur les trois conditions CREMA-D : propre, bruit vu et bruit non vu. Il n’entraîne aucun modèle.

### Évaluation sur RAVDESS

```bash
python -m src.train_svm --feature-set mfcc_all --evaluate-ravdess
```

Ce mode charge les deux modèles sauvegardés et évalue chacun sur les enregistrements RAVDESS propres, séparément pour la parole et le chant. Il n’entraîne aucun modèle. Les fichiers audio prétraités doivent être présents dans `data/preprocessed/ravdess/`.

### Prérequis des modes d’évaluation

`--cross-evaluate` et `--evaluate-ravdess` appellent uniquement `load_model()`. Les fichiers suivants doivent donc déjà exister pour le jeu de caractéristiques sélectionné :

- `results/mfcc_svm/svm_model_no_noise_<feature_set>.joblib` ;
- `results/mfcc_svm/svm_model_noise_<feature_set>.joblib`.

S’ils sont absents, il faut d’abord exécuter le script sans mode d’évaluation supplémentaire. Cette première exécution entraîne et sauvegarde les modèles, mais lance également automatiquement les tests associés à `run_feature_set`. Il n’existe actuellement aucun mode CLI « entraînement seulement ».

## Exécution du modèle Wav2Vec2

Pour l'évaluation de Wav2Vec2, lire la procédure au fichier `TO_GET_STARTED.md`.

## Exécution du modèle Qwen2.5-Omni

### Configuration

Le modèle `Qwen/Qwen2.5-Omni-7B` est évalué en zéro-shot avec son composant Thinker.

- Révision : `ae9e1690543ffd5c0221dc27f79834d0294cba00`.
- Précision : bfloat16.
- Génération déterministe, sans échantillonnage.
- Maximum de 5 nouveaux tokens.
- Répartition du modèle entre GPU et CPU.
- Prompt commun : `configs/lalm_prompt.txt` pour CREMA-D et RAVDESS.

Les commandes sont exécutées depuis la racine du dépôt, dans l'environnement Python du projet. Les poids du modèle doivent être disponibles dans le cache local.

### Évaluation sur CREMA-D

    python src/lalm_omni_clean.py
    python src/lalm_omni_robustness.py --condition seen
    python src/lalm_omni_robustness.py --condition unseen

Les trois conditions utilisent les mêmes 820 enregistrements de test. Les conditions bruitées reposent sur les paires fixes définies dans `data/pairings/`, avec un SNR de 10 dB.

### Évaluation sur RAVDESS

    python src/lalm_omni_ravdess.py

L'évaluation distingue la parole (1 056 enregistrements, six classes) et le chant (828 enregistrements, cinq classes de référence).

Les fichiers audio prétraités doivent être présents dans `data/preprocessed/ravdess/`.

### Évaluation sur LISTEN

Le protocole adapté comprend quatre expériences :

- Neutral-Text.
- Matched-Emotion.
- Mismatched-Emotion.
- Paralinguistic.

Au total, 3 507 tâches sont réparties entre dix conditions. La graine aléatoire est fixée à 42. Deux tâches associées à un audio vide sont exclues des métriques, soit 3 505 tâches évaluables.

Les données proviennent de `VibeCheck1/LISTEN_full`, révision `f6397b5bfedd85ae41b80dac13e95bb55adf0a35`.

Elles doivent être disponibles dans `data/raw/listen/data/`.

Sur ICE :

    module load arrow/24.0.0
    python src/lalm_omni_listen.py --prepare-only
    python src/lalm_omni_listen.py

Ce protocole constitue une adaptation du benchmark LISTEN et non une reproduction intégrale du protocole original.

### Analyse des résultats

    python src/lalm_omni_analysis.py
    python src/lalm_omni_crema_statistics.py
    python src/lalm_omni_listen_analysis.py

Ces scripts analysent les prédictions existantes sans relancer les inférences.

Les résultats sont disponibles dans `results/qwen_omni/` :

- Prédictions individuelles.
- Accuracy et Macro-F1.
- Métriques par émotion et matrices de confusion.
- Robustesse au bruit.
- Taux de validité et latence.
- Analyses LISTEN.
- Tests statistiques exploratoires avec correction de Bonferroni.

### Expérimentation complémentaire

Les expérimentations Qwen2-Audio-7B-Instruct sont conservées dans `experiments/qwen_audio/`.

Elles ne font pas partie de la comparaison principale entre MFCC + SVM, Wav2Vec2 et Qwen2.5-Omni.

## Métriques

Nous rapporterons notamment :

- Accuracy.
- Macro-F1.
- Matrice de confusion.
- Robustesse au bruit et généralisation.
- Taux de sorties invalides et latence pour le LALM.

## Équipe

- Nom : Ndiare Ndiaye
- Nom : Camille Guillemette
- Nom : Tommy Chien-Hsuan Lin
