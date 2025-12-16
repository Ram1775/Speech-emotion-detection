# backend/app/inference.py

import numpy as np
from .audio_utils import bytes_to_float32_array


def bytes_to_audio(audio_bytes: bytes) -> np.ndarray:
    """
    Convert raw PCM bytes from frontend to float32 audio array
    """
    audio = bytes_to_float32_array(audio_bytes)
    return audio
