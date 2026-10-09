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
