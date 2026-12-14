# Installation et Configuration

Bienvenue sur le projet ! Suivez les étapes ci-dessous pour configurer votre environnement de développement et commencer à utiliser le dépôt.

## Premiers pas

### 1. Créer un environnement virtuel Python
Ouvrez votre terminal à la racine du projet et exécutez la commande suivante :
```bash
python -m venv .env
```

### 2. Activer arrow
Il faut activer arrow avant d'activer l'environnement virtuel à chaque séance : 
```bash
module load gcc arrow/
```

### 3. Activer l'environnement virtuel
Activez l'environnement avec la commande correspondante à votre système :

* **Sur macOS / Linux :**
  ```bash
  source .env/bin/activate
  ```

### 4. Installer les dépendances
Installez les bibliothèques requises listées dans le fichier de configuration :
```bash
pip install -r requirements.txt
```

### 5. Créer un Jupyter Kernel
Créer un Jupyter Kernel basé sur l'environnement virtuel Python à l'aide de la commande suivante : 
```bash
ipython kernel install --user --name=venv
```

### 6. Télécharger RAVDESS
Par sa taille, le jeu de données RAVDESS doit être téléchargé à part et ajouté au répertoire `data/raw/ravdess` les sous-répertoires doivent être retirés pour que seuls les fichiers audios soient présents directement dans le dossier.

### 7. Télécharger les données
Une fois l'environnement prêt, vous pouvez exécuter les scripts pour télécharger les données en ouvrant et en exécutant le notebook situé au `notebooks/data.ipynb` puis celui au `notebooks/pairs.ipynb`

### 8. Rouler les expériences Wav2Vec2
## 8.1 Lancer l'entraînement du modèle
L'entraînement du modèle sur les données bruités est fait en lançant le script bash `/src/test_wav2vec2.sh`. Les résultats sont dans la console et dans le répertoire `/results/wav2vec2`.

## 8.2 Tester le modèle sur les différents niveaux de bruits
Le test du modèle sur les différents niveaux de bruits doit être lancer après l'entraînement du modèle. Le script bash est `/src/test_wav2vec2-snr.sh`. Les résultats sont dans la console et dans le répertoire `/results/wav2vec2`.

## 8.3 Tester le modèle en l'entraînant sans bruit
L'entraînement du modèle sans bruit est fait en lançant le script bash `/src/test_wav2vec2-no_noise.sh`.  Les résultats sont dans la console et dans le répertoire `/results/wav2vec2`.