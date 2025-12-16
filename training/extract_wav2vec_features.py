# training/extract_wav2vec_features.py

import os
import torch
import librosa
import numpy as np
from tqdm import tqdm
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# ---------------- CONFIG ----------------
DATASET_PATH = "../data"     # RAVDESS root
SAMPLE_RATE = 16000
MAX_SECONDS = 5              # match inference window
MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS
SAVE_PATH = "wav2vec_features.npz"
# ----------------------------------------


def load_audio(path):
    audio, sr = librosa.load(path, sr=SAMPLE_RATE)
    if len(audio) > MAX_SAMPLES:
        audio = audio[:MAX_SAMPLES]
    else:
        audio = np.pad(audio, (0, MAX_SAMPLES - len(audio)))
    return audio


def get_label(filename):
    # RAVDESS emotion label is 3rd block
    emotion = int(filename.split("-")[2])
    return emotion - 1   # convert to 0–7


def main():
    device = "cpu"

    print("Loading pretrained Wav2Vec2...")
    processor = Wav2Vec2Processor.from_pretrained(
        "facebook/wav2vec2-base"
    )
    model = Wav2Vec2Model.from_pretrained(
        "facebook/wav2vec2-base"
    ).to(device)
    model.eval()

    features = []
    labels = []

    print("Extracting embeddings...")
    for root, _, files in os.walk(DATASET_PATH):
        for file in files:
            if file.endswith(".wav"):
                path = os.path.join(root, file)
                audio = load_audio(path)

                inputs = processor(
                    audio,
                    sampling_rate=SAMPLE_RATE,
                    return_tensors="pt",
                    padding=True
                )

                with torch.no_grad():
                    outputs = model(
                        inputs.input_values.to(device)
                    )
                    # Mean pooling over time
                    embedding = outputs.last_hidden_state.mean(dim=1)

                features.append(embedding.squeeze(0).cpu().numpy())
                labels.append(get_label(file))

    features = np.array(features)
    labels = np.array(labels)

    np.savez(SAVE_PATH, X=features, y=labels)
    print(f"Saved features to {SAVE_PATH}")
    print("Feature shape:", features.shape)


if __name__ == "__main__":
    main()
