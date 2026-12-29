
import copy
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

class MLPClassifier(nn.Module):
    """Plně propojená neuronová síť pro klasifikaci otupení."""

    def __init__(self, input_size=56, number_of_classes=5):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, number_of_classes)
        )

    def forward(self, x):
        return self.network(x)

def set_seed(seed=42):
    """Nastaví náhodné generátory pro opakovatelnost experimentu."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_model(
    train_features,
    train_labels,
    val_features,
    val_labels,
    input_size=56,
    epochs=100,
    batch_size=128,
    learning_rate=0.001,
    patience=12,
    seed=42
):
    """Natrénuje MLP a vybere nejlepší model podle validační ztráty."""

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nPoužité zařízení: {device}")

    # Standardizace příznaků
    scaler = StandardScaler()

    train_features = scaler.fit_transform(train_features)
    val_features = scaler.transform(val_features)

    # Převod dat do PyTorch tensorů
    X_train = torch.tensor(
        train_features, dtype=torch.float32
    )

    y_train = torch.tensor(
        train_labels, dtype=torch.long
    )

    X_val = torch.tensor(
        val_features, dtype=torch.float32
    )

    y_val = torch.tensor(
        val_labels, dtype=torch.long
    )

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Vytvoření modelu
    model = MLPClassifier(input_size=input_size).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0001
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    # Trénovací smyčka
    for epoch in range(epochs):

        model.train()
        train_loss = 0.0

        for batch_features, batch_labels in train_loader:

            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()

            outputs = model(batch_features)
            loss = criterion(outputs, batch_labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(batch_labels)

        train_loss /= len(train_dataset)

        # Vyhodnocení na validační množině
        model.eval()

        with torch.no_grad():

            val_outputs = model(X_val.to(device))

            val_loss = criterion(
                val_outputs,
                y_val.to(device)
            ).item()

        # Uložení nejlepšího modelu
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        # Výpis průběhu
        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1:3d}/{epochs} | "
                f"Train loss: {train_loss:.5f} | "
                f"Val loss: {val_loss:.5f}"
            )

        # Early stopping
        if epochs_without_improvement >= patience:
            print("\nEarly stopping.")
            break

    # Obnovení nejlepšího modelu
    model.load_state_dict(best_state)
    model.eval()

    # Finální predikce na validační množině
    with torch.no_grad():

        predictions = model(
            X_val.to(device)
        ).argmax(dim=1).cpu().numpy()

    accuracy = accuracy_score(
        val_labels, predictions
    )

    print("\nVÝSLEDKY NA VALIDAČNÍ MNOŽINĚ")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            val_labels,
            predictions,
            digits=4,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            val_labels,
            predictions
        )
    )

    return model, scaler, accuracy