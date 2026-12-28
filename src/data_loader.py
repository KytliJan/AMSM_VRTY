
import pickle
import numpy as np

from sklearn.model_selection import train_test_split


def load_dataset(path):
    """Načte dataset ze souboru PKL."""

    with open(path, "rb") as file:
        data = pickle.load(file)

    train_data = data["train_data"]
    train_labels = data["train_labels"]
    eval_data = data["eval_data"]

    return train_data, train_labels, eval_data


def split_dataset(labels, random_state=42):
    """Rozdělí označená data na train, validation a test."""

    indices = np.arange(len(labels))

    # 70 % trénovací data
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=labels,
        random_state=random_state
    )

    # 15 % validační a 15 % testovací data
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=labels[temp_idx],
        random_state=random_state
    )

    return train_idx, val_idx, test_idx


def print_dataset_info(train_data, labels, eval_data):
    """Vypíše základní informace o datasetu."""

    print("TRAIN DATA:", train_data.shape)
    print("TRAIN LABELS:", labels.shape)
    print("EVAL DATA:", eval_data.shape)

    print("\nZastoupení tříd:")

    classes, counts = np.unique(labels, return_counts=True)

    for cls, count in zip(classes, counts):
        print(f"Otupení {cls}: {count}")


def print_split_info(labels, train_idx, val_idx, test_idx):
    """Zkontroluje rozdělení jednotlivých tříd."""

    splits = {
        "Train": train_idx,
        "Validation": val_idx,
        "Test": test_idx
    }

    for name, idx in splits.items():
        classes, counts = np.unique(
            labels[idx],
            return_counts=True
        )

        print(f"\n{name}: {len(idx)} vzorků")

        for cls, count in zip(classes, counts):
            print(f"  Otupení {cls}: {count}")
