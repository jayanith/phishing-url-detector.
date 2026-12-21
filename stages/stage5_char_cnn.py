import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


SEED = 42
MAX_LENGTH = 200
BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 3


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class URLDataset(Dataset):
    def __init__(self, urls, labels, char_to_index):
        self.urls = urls.tolist()
        self.labels = labels.astype(np.float32).tolist()
        self.char_to_index = char_to_index

    def encode_url(self, url):
        sequence = [
            self.char_to_index.get(char, 1)
            for char in str(url)[:MAX_LENGTH]
        ]

        if len(sequence) < MAX_LENGTH:
            sequence += [0] * (MAX_LENGTH - len(sequence))

        return torch.tensor(sequence, dtype=torch.long)

    def __len__(self):
        return len(self.urls)

    def __getitem__(self, index):
        return (
            self.encode_url(self.urls[index]),
            torch.tensor(self.labels[index], dtype=torch.float32)
        )


class CharacterCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            32,
            padding_idx=0
        )

        self.conv1 = nn.Conv1d(
            32,
            128,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv1d(
            128,
            64,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Linear(64, 64)

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = self.embedding(x)

        x = x.transpose(1, 2)

        x = torch.relu(self.conv1(x))

        x = torch.max_pool1d(x, 2)

        x = torch.relu(self.conv2(x))

        x = self.pool(x)

        x = x.squeeze(2)

        x = torch.relu(self.fc1(x))

        x = self.dropout(x)

        x = self.fc2(x)

        return x.squeeze(1)


def build_character_vocabulary(urls):
    characters = set()

    for url in urls:
        characters.update(str(url))

    char_to_index = {
        char: index + 2
        for index, char in enumerate(sorted(characters))
    }

    char_to_index["<PAD>"] = 0
    char_to_index["<UNK>"] = 1

    return char_to_index


def evaluate(model, loader, device):
    model.eval()

    probabilities = []
    labels = []

    with torch.no_grad():
        for urls, batch_labels in loader:
            urls = urls.to(device)

            outputs = model(urls)

            probs = torch.sigmoid(outputs)

            probabilities.extend(probs.cpu().numpy())
            labels.extend(batch_labels.numpy())

    probabilities = np.array(probabilities)
    labels = np.array(labels)

    predictions = (probabilities >= 0.5).astype(int)

    accuracy = np.mean(predictions == labels)

    return probabilities, predictions, labels, accuracy


def train_char_cnn():
    set_seed()

    print("Stage 5 - Character-Level CNN")
    print("--------------------------------")

    train_path = "processed/splits/train.csv"
    validation_path = "processed/splits/validation.csv"
    test_path = "processed/splits/test.csv"

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(validation_df)}")
    print(f"Test samples: {len(test_df)}")

    char_to_index = build_character_vocabulary(
        train_df["url"]
    )

    vocab_size = max(char_to_index.values()) + 1

    print(f"Character vocabulary size: {vocab_size}")
    print(f"Maximum URL length used: {MAX_LENGTH}")

    train_dataset = URLDataset(
        train_df["url"],
        train_df["label"],
        char_to_index
    )

    validation_dataset = URLDataset(
        validation_df["url"],
        validation_df["label"],
        char_to_index
    )

    test_dataset = URLDataset(
        test_df["url"],
        test_df["label"],
        char_to_index
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    model = CharacterCNN(vocab_size).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")
    patience_counter = 0

    os.makedirs("models/char_cnn", exist_ok=True)

    model_path = "models/char_cnn/char_cnn.pt"

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for urls, labels in train_loader:

            urls = urls.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(urls)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        model.eval()

        validation_loss = 0

        with torch.no_grad():

            for urls, labels in validation_loader:

                urls = urls.to(device)
                labels = labels.to(device)

                outputs = model(urls)

                loss = criterion(outputs, labels)

                validation_loss += loss.item()

        validation_loss /= len(validation_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Train Loss: {train_loss:.4f} "
            f"- Validation Loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "char_to_index": char_to_index,
                    "vocab_size": vocab_size,
                    "max_length": MAX_LENGTH
                },
                model_path
            )

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:

                print("Early stopping.")

                break

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    validation_probabilities, validation_predictions, validation_labels, validation_accuracy = evaluate(
        model,
        validation_loader,
        device
    )

    test_probabilities, test_predictions, test_labels, test_accuracy = evaluate(
        model,
        test_loader,
        device
    )

    validation_results = pd.DataFrame({
        "url": validation_df["url"],
        "label": validation_labels.astype(int),
        "probability": validation_probabilities,
        "prediction": validation_predictions
    })

    test_results = pd.DataFrame({
        "url": test_df["url"],
        "label": test_labels.astype(int),
        "probability": test_probabilities,
        "prediction": test_predictions
    })

    validation_results.to_csv(
        "models/char_cnn/char_cnn_validation_predictions.csv",
        index=False
    )

    test_results.to_csv(
        "models/char_cnn/char_cnn_test_predictions.csv",
        index=False
    )

    print()
    print("Stage 5 completed.")
    print(f"Validation Accuracy: {validation_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Model saved: {model_path}")