# Reconnaissance des émotions vocales

Projet de session en apprentissage automatique et traitement du signal. Nous étudions la reconnaissance des émotions dans la parole et la robustesse des modèles lorsque le signal audio est bruité.

## Objectifs

- Entraîner un modèle de référence **MFCC + SVM**.
- Comparer ses résultats à ceux d’un modèle **Wav2Vec2** ajusté pour la classification d’émotions.
- Évaluer un modèle audio-langage (**Qwen/LALM**) en zéro-shot.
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

## Conditions d’évaluation

Les modèles sont évalués sur :

- Audio propre.
- Audio avec bruit vu pendant l’entraînement.
- Audio avec bruit non vu pendant l’entraînement.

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
