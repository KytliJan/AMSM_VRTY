"""Feature-selection and MLP experiments B2-B4."""

import numpy as np
import pandas as pd

from src.config import DIAGNOSTICS_DIR, FEATURE_COUNTS
from src.feature_selection import (
    build_feature_names,
    get_feature_indices,
    rank_features_for_binary_class
)
from src.mlp_model import train_model


def run_b2(X_train, y_train, X_val, y_val, ranking):
    """Compare top-k features selected by F-score and mutual information."""
    results = []
    feature_names = build_feature_names()

    print("\n========== EXPERIMENT B2: VÝBĚR PŘÍZNAKŮ ==========")

    for method, label in (
        ("f_score", "F-score"),
        ("mutual_information", "Mutual Information")
    ):
        for count in FEATURE_COUNTS:
            selected_indices = get_feature_indices(
                ranking, feature_names, method, count
            )
            selected_names = [feature_names[i] for i in selected_indices]

            print(f"\n--- B2: TOP {count} PŘÍZNAKŮ PODLE {label.upper()} ---")
            print("Vybrané příznaky:", selected_names)

            _, _, accuracy = train_model(
                X_train[:, selected_indices],
                y_train,
                X_val[:, selected_indices],
                y_val,
                input_size=count,
                number_of_classes=3,
                seed=42
            )

            results.append({
                "method": label,
                "features": count,
                "accuracy": accuracy
            })

    results_df = pd.DataFrame(results)
    print("\nSROVNÁNÍ EXPERIMENTŮ B2")
    print(
        results_df.sort_values("accuracy", ascending=False)
        .to_string(index=False)
    )

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(DIAGNOSTICS_DIR / "experiment_B2.csv", index=False)
    return results_df


def run_b3(X_train, y_train_original):
    """Print feature rankings for the binary distinction of original class 2."""
    binary_labels = (y_train_original == 2).astype(int)

    f_ranking, mi_ranking, f_scores, mi_scores = (
        rank_features_for_binary_class(X_train, binary_labels)
    )
    feature_names = build_feature_names()

    print("\n========== EXPERIMENT B3 ==========")
    print("\nTOP 15 příznaků podle F-score pro třídu 2:")

    for index in f_ranking[:15]:
        print(f"{feature_names[index]:30s} F-score: {f_scores[index]:.4f}")

    print("\nTOP 15 příznaků podle MI pro třídu 2:")

    for index in mi_ranking[:15]:
        print(f"{feature_names[index]:30s} MI: {mi_scores[index]:.6f}")

    return f_ranking, mi_ranking


def run_b4(X_train, y_train, X_val, y_val, overall_mi_scores,
           class_2_f_ranking):
    """Evaluate the overall-MI baseline and additions from class-2 F-score."""
    print("\n========== EXPERIMENT B4 ==========")

    base_features = list(np.argsort(overall_mi_scores)[::-1][:15])
    additional_features = [
        index for index in class_2_f_ranking
        if index not in base_features
    ]

    experiments = {
        "B4-A: Celkové MI": base_features,
        "B4-B: MI + 5 F-score": base_features + additional_features[:5],
        "B4-C: MI + 10 F-score": base_features + additional_features[:10]
    }

    feature_names = build_feature_names()
    results = []

    for experiment_name, selected_indices in experiments.items():
        print(f"\n========== {experiment_name} ==========")
        print("Počet příznaků:", len(selected_indices))
        print("Vybrané příznaky:")
        for index in selected_indices:
            print(feature_names[index])

        _, _, accuracy = train_model(
            X_train[:, selected_indices],
            y_train,
            X_val[:, selected_indices],
            y_val,
            input_size=len(selected_indices),
            number_of_classes=3
        )

        results.append({
            "method": experiment_name,
            "features": len(selected_indices),
            "accuracy": accuracy
        })

    results_df = pd.DataFrame(results)
    print("\n========== VÝSLEDKY B4 ==========")
    print(
        results_df.sort_values("accuracy", ascending=False)
        .to_string(index=False)
    )
    return results_df
