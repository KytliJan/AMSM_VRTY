"""Dataset loading, stratified splitting and dataset summaries."""

import pickle
import numpy as np
from sklearn.model_selection import train_test_split


def load_dataset(path):
    """Load train data, labels and evaluation data from a PKL file."""
    with open(path, "rb") as file:
        data = pickle.load(file)
    return data["train_data"], data["train_labels"], data["eval_data"]


def split_dataset(labels, random_state=42):
    """Create stratified 60/20/20 train, validation and test splits."""
    indices = np.arange(len(labels))
    train_idx, temporary_idx = train_test_split(
        indices, test_size=0.40, stratify=labels, random_state=random_state
    )
    val_idx, test_idx = train_test_split(
        temporary_idx, test_size=0.50,
        stratify=labels[temporary_idx], random_state=random_state
    )
    return train_idx, val_idx, test_idx


def print_dataset_info(train_data, labels, eval_data):
    """Print dataset shapes and class distribution."""
    print("TRAIN DATA:", train_data.shape)
    print("TRAIN LABELS:", labels.shape)
    print("EVAL DATA:", eval_data.shape)
    print("\nZastoupení tříd:")
    classes, counts = np.unique(labels, return_counts=True)
    for class_id, count in zip(classes, counts):
        print(f"Otupení {class_id}: {count}")


def print_split_info(labels, train_idx, val_idx, test_idx):
    """Print the number of samples from each class in every split."""
    splits = {"Train": train_idx, "Validation": val_idx, "Test": test_idx}
    for split_name, indices in splits.items():
        classes, counts = np.unique(labels[indices], return_counts=True)
        print(f"\n{split_name}: {len(indices)} vzorků")
        for class_id, count in zip(classes, counts):
            print(f"  Otupení {class_id}: {count}")
