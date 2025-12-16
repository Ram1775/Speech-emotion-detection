# training/train_wav2vec_classifier.py

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ---------------- CONFIG ----------------
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3
N_CLASSES = 8
SAVE_PATH = "../backend/models/wav2vec_emotion.pt"
# ----------------------------------------


class EmotionDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class EmotionClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, N_CLASSES)
        )

    def forward(self, x):
        return self.net(x)


def main():
    print("Loading extracted features...")
    data = np.load("wav2vec_features.npz")
    X, y = data["X"], data["y"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_ds = EmotionDataset(X_train, y_train)
    val_ds = EmotionDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    device = "cpu"
    model = EmotionClassifier(X.shape[1]).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("Training classifier...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                outputs = model(xb.to(device))
                preds = outputs.argmax(dim=1)
                correct += (preds.cpu() == yb).sum().item()
                total += yb.size(0)

        acc = 100 * correct / total
        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Loss: {total_loss:.3f} | Val Acc: {acc:.2f}%"
        )

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"Model saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()
