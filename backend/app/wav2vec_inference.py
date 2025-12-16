# backend/app/wav2vec_inference.py

import torch
import torch.nn as nn
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# ---------------- CONFIG ----------------
SAMPLE_RATE = 16000
MAX_SECONDS = 5
MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS

MODEL_PATH = r"C:\speech_emotion\backend\models\wav2vec_emotion.pt"


EMOTION_LABELS = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised"
]
# ----------------------------------------


class EmotionClassifier(nn.Module):
    def __init__(self, input_dim=768, n_classes=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        return self.net(x)


class Wav2VecEmotionPredictor:
    def __init__(self, device="cpu"):
        self.device = device

        print("Loading Wav2Vec2 encoder...")
        self.processor = Wav2Vec2Processor.from_pretrained(
            "facebook/wav2vec2-base"
        )
        self.encoder = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base"
        ).to(device)
        self.encoder.eval()

        print("Loading emotion classifier...")
        self.classifier = EmotionClassifier().to(device)
        state = torch.load(MODEL_PATH, map_location=device)
        self.classifier.load_state_dict(state)
        self.classifier.eval()

    def predict(self, audio: np.ndarray):
        # Pad / trim audio
        if len(audio) > MAX_SAMPLES:
            audio = audio[:MAX_SAMPLES]
        else:
            audio = np.pad(audio, (0, MAX_SAMPLES - len(audio)))

        inputs = self.processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True
        )

        with torch.no_grad():
            outputs = self.encoder(
                inputs.input_values.to(self.device)
            )
            embedding = outputs.last_hidden_state.mean(dim=1)

            logits = self.classifier(embedding)
            pred_idx = torch.argmax(logits, dim=1).item()

        return EMOTION_LABELS[pred_idx]
