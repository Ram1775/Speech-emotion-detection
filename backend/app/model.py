
# backend/app/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNStatPool(nn.Module):
    def __init__(self, n_classes=8):
        super().__init__()

        # CNN feature extractor
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)

        # Statistical pooling (mean + std)
        self.fc1 = nn.Linear(128 * 2, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        # x: (B, 1, F, T)

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        # x: (B, 128, F', T')

        # ----- statistical pooling over time -----
        mean = x.mean(dim=3)     # (B, 128, F')
        std = x.std(dim=3)       # (B, 128, F')

        stats = torch.cat([mean, std], dim=1)  # (B, 256, F')
        stats = stats.mean(dim=2)              # (B, 256)

        x = self.dropout(F.relu(self.fc1(stats)))
        x = self.fc2(x)
        return x


def load_model(path=None, device="cpu"):
    model = CNNStatPool()
    model.to(device)

    if path is not None:
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)

    model.eval()
    return model
