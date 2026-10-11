"""
Script d'exploration initiale de CREMA-D.

Ce script sera exécuté après le téléchargement du jeu de données
sur l'ordinateur local ou sur l'infrastructure ICE.
"""

from pathlib import Path


def count_audio_files(data_dir: str) -> int:
    """Compte les fichiers audio WAV dans un dossier et ses sous-dossiers."""
    audio_path = Path(data_dir)

    if not audio_path.exists():
        print(f"Dossier introuvable : {audio_path}")
        return 0

    wav_files = list(audio_path.rglob("*.wav"))
    print(f"Nombre de fichiers WAV trouvés : {len(wav_files)}")
    return len(wav_files)


if __name__ == "__main__":
    # À modifier lorsque CREMA-D sera téléchargé sur l'ordinateur ou sur ICE.
    CREMAD_PATH = "data/raw/crema-d"

    count_audio_files(CREMAD_PATH)
