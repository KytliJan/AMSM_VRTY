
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
    X_train,
    y_train,
    X_val,
    y_val,
    input_size=56,
    number_of_classes=5,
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

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # Převod dat do PyTorch tensorů
    X_train = torch.tensor(
        X_train, dtype=torch.float32
    )

    y_train = torch.tensor(
        y_train, dtype=torch.long
    )

    X_val = torch.tensor(
        X_val, dtype=torch.float32
    )

    y_val = torch.tensor(
        y_val, dtype=torch.long
    )

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Vytvoření modelu
    

    model = MLPClassifier(
        input_size=input_size,
        number_of_classes=number_of_classes
    ).to(device)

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
        y_val, predictions
    )

    print("\nVÝSLEDKY NA VALIDAČNÍ MNOŽINĚ")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_val,
            predictions,
            digits=4,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            y_val,
            predictions
        )
    )

    return model, scaler, accuracy