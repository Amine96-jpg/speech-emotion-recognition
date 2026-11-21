import numpy as np
import librosa
from src.noise_utils import add_noise_at_snr

SR = 16000
N_MFCC = 13

FEATURE_SETS = {
    "mfcc_only": (),
    "mfcc_rms": ("rms",),
    "mfcc_zcr": ("zcr",),
    "mfcc_centroid": ("centroid",),
    "mfcc_all": ("rms", "zcr", "centroid"),
}


def feature_dimension(feature_set):
    """Return the pooled feature-vector size for a feature configuration."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set {feature_set!r}. "
            f"Choose one of: {', '.join(FEATURE_SETS)}"
        )

    # Each frame-level channel is summarized by its mean and standard deviation.
    n_channels = N_MFCC + len(FEATURE_SETS[feature_set])
    return 2 * n_channels


def extract_features(
    speech_path,
    noise_path=None,
    snr_db=10,
    feature_set="mfcc_all",
):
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

    return extract_features_from_waveform(mixed, sr, feature_set=feature_set)


def extract_features_from_waveform(y, sr=16000, feature_set="mfcc_all"):
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set {feature_set!r}. "
            f"Choose one of: {', '.join(FEATURE_SETS)}"
        )

    # MFCC coefficients
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC
    )

    requested = FEATURE_SETS[feature_set]
    feature_blocks = [mfcc]

    if "rms" in requested:
        feature_blocks.append(librosa.feature.rms(y=y))
    if "zcr" in requested:
        feature_blocks.append(librosa.feature.zero_crossing_rate(y))
    if "centroid" in requested:
        feature_blocks.append(librosa.feature.spectral_centroid(y=y, sr=sr))

    # Concatenate only the requested frame-level features.
    features = np.vstack(feature_blocks)

    # Pool frame-level features into a fixed-size vector
    means = np.mean(features, axis=1)
    stds = np.std(features, axis=1)

    return np.concatenate([means, stds])
