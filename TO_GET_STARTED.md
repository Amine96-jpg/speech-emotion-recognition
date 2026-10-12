# Installation et Configuration

Bienvenue sur le projet ! Suivez les étapes ci-dessous pour configurer votre environnement de développement et commencer à utiliser le dépôt.

## Premiers pas

### 1. Créer un environnement virtuel Python
Ouvrez votre terminal à la racine du projet et exécutez la commande suivante :
```bash
python -m venv .env
```

### 2. Activer l'environnement virtuel
Activez l'environnement avec la commande correspondante à votre système :

* **Sur macOS / Linux :**
  ```bash
  source .env/bin/activate
  ```

### 3. Installer les dépendances
Installez les bibliothèques requises listées dans le fichier de configuration :
```bash
pip install -r requirements.txt
```

### 4. Télécharger les données
Une fois l'environnement prêt, vous pouvez exécuter les scripts pour télécharger les données en ouvrant et en exécutant le notebook situé dans :
```text
notebooks/data.ipynb