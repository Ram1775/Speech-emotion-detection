# training/train.py

import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(".."))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dataset import RavdessDataset
from backend.app.model import CNNStatPool

# ---------------- CONFIG ----------------
DATASET_PATH = "../data/ravdess"
EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.001
# ----------------------------------------

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load dataset
    dataset = RavdessDataset(DATASET_PATH)

    # Train / Validation split (80 / 20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model = CNNStatPool(n_classes=8).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ---------------- TRAINING LOOP ----------------
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            loss = criterion(outputs, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        # ---------------- VALIDATION ----------------
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                outputs = model(x)
                _, predicted = torch.max(outputs, 1)

                total += y.size(0)
                correct += (predicted == y).sum().item()

        val_acc = 100 * correct / total

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

    # Save trained model
    torch.save(model.state_dict(), "../backend/models/model.pt")
    print("✅ Model saved to backend/models/model.pt")


if __name__ == "__main__":
    train()
