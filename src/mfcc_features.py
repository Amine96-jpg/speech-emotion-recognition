import numpy as np
import librosa

SR = 16000
N_MFCC = 13

def extract_features(audio_path):
    # Load audio: mono, 16 kHz
    y, sr = librosa.load(audio_path, sr=None, mono=False)

    if sr != SR:
        raise ValueError(f"Expected {SR} Hz, got {sr}")

    if y.ndim != 1:
        raise ValueError("Expected mono audio")

    if len(y) != 48000:
        raise ValueError(f"Expected 48000 samples, got {len(y)}")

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
