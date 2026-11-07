import numpy as np
import librosa
from src.noise_utils import add_noise_at_snr

SR = 16000
N_MFCC = 13

def extract_features(speech_path, noise_path=None, snr_db=10):
    speech, sr = librosa.load(
        speech_path, sr=None, mono=False
    )

    if sr != SR:
        raise ValueError(f"Expected {SR} Hz, got {sr}")

    if speech.ndim != 1 or len(speech) != 48000:
        raise ValueError("Invalid speech waveform")

    mixed = speech

    if noise_path is not None:
        noise, sr_noise = librosa.load(
            noise_path, sr=None, mono=False
        )

        if sr_noise != SR:
            raise ValueError(f"Expected {SR} Hz, got {sr_noise}")

        if noise.ndim != 1 or len(noise) != 48000:
            raise ValueError("Invalid noise waveform")

        mixed = add_noise_at_snr(
            speech, noise, snr_db=snr_db
        )

    return extract_features_from_waveform(mixed, sr)

def extract_features_from_waveform(y, sr=16000):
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

    # Pool frame-level features into a fixed-size vector
    means = np.mean(features, axis=1)
    stds = np.std(features, axis=1)

    return np.concatenate([means, stds])
