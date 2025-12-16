# training/dataset.py
import os
import librosa
import torch
import numpy as np
from torch.utils.data import Dataset

# RAVDESS emotion mapping
EMOTION_MAP = {
    "01": 0,  # neutral
    "02": 1,  # calm
    "03": 2,  # happy
    "04": 3,  # sad
    "05": 4,  # angry
    "06": 5,  # fearful
    "07": 6,  # disgust
    "08": 7   # surprised
}

class RavdessDataset(Dataset):
    def __init__(self, root_dir, sr=16000, n_mfcc=13, max_len=400):
        self.files = []
        self.labels = []
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.max_len = max_len

        for actor in os.listdir(root_dir):
            actor_path = os.path.join(root_dir, actor)
            if not os.path.isdir(actor_path):
                continue
            for file in os.listdir(actor_path):
                if file.endswith(".wav"):
                    emotion_code = file.split("-")[2]
                    if emotion_code in EMOTION_MAP:
                        self.files.append(os.path.join(actor_path, file))
                        self.labels.append(EMOTION_MAP[emotion_code])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        y, _ = librosa.load(self.files[idx], sr=self.sr)
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=self.n_mfcc)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        # Stack features: (3*n_mfcc, time)
        mfcc = np.vstack([mfcc, delta, delta2])

        # Pad or truncate MFCCs
        if mfcc.shape[1] < self.max_len:
            pad_width = self.max_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)))
        else:
            mfcc = mfcc[:, :self.max_len]

        x = torch.tensor(mfcc).unsqueeze(0)  # (1, n_mfcc, time)
        y = torch.tensor(self.labels[idx])

        return x.float(), y
