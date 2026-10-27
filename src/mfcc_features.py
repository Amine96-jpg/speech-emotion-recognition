import numpy as np
import librosa

SR = 16000
N_MFCC = 13

def extract_features(audio_path):
    # Load audio: mono, 16 kHz
    y, sr = librosa.load(audio_path, sr=SR, mono=True)

    if len(y) == 0:
        raise ValueError(f"Empty audio: {audio_path}")

    # Peak normalization
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    # MFCC coefficients
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC
    )

    # Other acoustic features
    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr
    )

    # Concatenate features along frequency axis
    features = np.vstack([
        mfcc,
        rms,
        zcr,
        centroid
    ])

    # Convert variable-length audio to fixed-size vector
    means = np.mean(features, axis=1)
    stds = np.std(features, axis=1)

    return np.concatenate([means, stds])
