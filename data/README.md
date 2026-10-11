# Données du projet

Les fichiers audio bruts et les gros fichiers ne doivent pas être téléversés sur GitHub.

## Structure attendue

Après le téléchargement des jeux de données sur l’ordinateur local ou sur l’ICE, utilisez la structure suivante :

~~~text
data/
├── raw/
│   ├── crema-d/
│   ├── ravdess/
│   └── listen/
│
├── processed/
│   ├── crema-d/
│   ├── ravdess/
│   └── listen/
│
├── crema_d_metadata.csv
└── crema_d_splits.csv
~~~

## Rôle des jeux de données

- **CREMA-D** : données principales pour l’entraînement supervisé de MFCC–SVM et Wav2Vec2, ainsi que pour l’évaluation des trois modèles.
- **RAVDESS** : analyse complémentaire des indices prosodiques.
- **LISTEN** : analyse complémentaire des indices lexicaux et acoustiques du LALM.

## Règles importantes

- Ne pas téléverser les fichiers audio dans GitHub.
- Conserver les données brutes dans `data/raw/`.
- Conserver les données prétraitées ou augmentées dans `data/processed/`.
- Garder les fichiers CSV de métadonnées légers, tels que `crema_d_metadata.csv` et `crema_d_splits.csv`, dans ce dossier.
- Les bruits non vus doivent être réservés à l’évaluation : ils ne doivent jamais être utilisés dans les données d’entraînement.
