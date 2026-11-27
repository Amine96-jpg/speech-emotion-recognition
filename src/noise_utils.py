import numpy as np

def add_noise_at_snr(speech, noise, snr_db=10):
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)

    if snr_db is None : 
        return speech.astype(np.float32)
        
    if len(speech) != len(noise):
        raise ValueError("Speech and noise must have same length")

    speech_power = np.mean(speech**2)
    noise_power = np.mean(noise**2)

    if noise_power == 0:
        raise ValueError("Noise should not be silent")

    target_ratio = 10 ** (snr_db / 10)

    scale = np.sqrt(
        speech_power / (noise_power * target_ratio)
    )

    mixed = speech + scale * noise

    return mixed.astype(np.float32)