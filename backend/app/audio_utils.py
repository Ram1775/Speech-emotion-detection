# backend/app/audio_utils.py

import numpy as np
import librosa

# ================= CONFIG =================
SAMPLE_RATE = 16000
WINDOW_DURATION = 5.0          # seconds
WINDOW_SIZE = int(SAMPLE_RATE * WINDOW_DURATION)

N_MFCC = 13
MAX_LEN = 400                  # must match training
# =========================================


def bytes_to_float32_array(audio_bytes: bytes) -> np.ndarray:
    """
    Convert raw PCM bytes from microphone to float32 numpy array
    """
    audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    audio /= 32768.0  # normalize to [-1, 1]
    return audio


def ensure_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    """
    Pad or trim audio to target length (samples)
    """
    if len(audio) < target_len:
        pad = target_len - len(audio)
        audio = np.pad(audio, (0, pad))
    else:
        audio = audio[:target_len]
    return audio


def audio_to_mfcc(audio: np.ndarray) -> np.ndarray:
    """
    Convert audio to MFCC + delta + delta-delta features
    Output shape: (1, 1, features, time)
    """

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC
    )

    # Delta & Delta-Delta
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # Stack -> (39, time)
    features = np.vstack([mfcc, delta, delta2])

    # Pad / truncate time axis
    if features.shape[1] < MAX_LEN:
        pad_width = MAX_LEN - features.shape[1]
        features = np.pad(features, ((0, 0), (0, pad_width)))
    else:
        features = features[:, :MAX_LEN]

    # Shape: (1, 1, features, time)
    features = features[np.newaxis, np.newaxis, :, :]
    return features.astype(np.float32)
