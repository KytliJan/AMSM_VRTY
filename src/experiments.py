"""Feature-selection and MLP experiments B2-B4."""

import numpy as np
import pandas as pd
import torch
import os

from src.config import DIAGNOSTICS_DIR, FEATURE_COUNTS
from src.feature_selection import (
    build_feature_names,
    get_feature_indices,
    rank_features_for_binary_class
)
from src.mlp_model import train_model

from sklearn.metrics import (accuracy_score, f1_score, recall_score, confusion_matrix)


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


def run_b5(
    X_train,
    y_train,
    X_val,
    y_val,
    overall_mi_scores,
    class_2_f_ranking,
    seed=42
):
    """
    Compare different MLP architectures using the B4-B feature set.

    Feature selection is based only on the training data.
    Validation data is used for model evaluation.
    """

    print("\n========== EXPERIMENT B5: ARCHITEKTURA MLP ==========")

    # Reconstruct the exact B4-B feature selection.
    base_features = list(
        np.argsort(overall_mi_scores)[::-1][:15]
    )

    additional_features = [
        index
        for index in class_2_f_ranking
        if index not in base_features
    ]

    selected_indices = (
        base_features + additional_features[:5]
    )

    feature_names = build_feature_names()

    print("\nPoužitá sada příznaků B4-B:")
    for index in selected_indices:
        print(feature_names[index])

    print(f"\nCelkový počet příznaků: {len(selected_indices)}")

    X_train_selected = X_train[:, selected_indices]
    X_val_selected = X_val[:, selected_indices]

    # Architectures to compare.
    architectures = {
        "B5-A": (64,),
        "B5-B": (128, 64),
        "B5-C": (64, 32),
        "B5-D": (64, 64, 32)
    }

    results = []

    for experiment_name, hidden_layers in architectures.items():

        print(f"\n========== {experiment_name} ==========")
        print(f"Skryté vrstvy: {hidden_layers}")

        model, scaler, accuracy = train_model(
            X_train_selected,
            y_train,
            X_val_selected,
            y_val,
            input_size=len(selected_indices),
            number_of_classes=3,
            seed=seed,
            hidden_layers=hidden_layers
        )

        # Calculate additional validation metrics.
        X_val_scaled = scaler.transform(X_val_selected)

        device = next(model.parameters()).device

        import torch

        X_val_tensor = torch.tensor(
            X_val_scaled,
            dtype=torch.float32
        ).to(device)

        model.eval()

        with torch.no_grad():
            predictions = (
                model(X_val_tensor)
                .argmax(dim=1)
                .cpu()
                .numpy()
            )

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        # Recall of class 1 corresponds to original class 2.
        middle_class_recall = recall_score(
            y_val,
            predictions,
            labels=[1],
            average=None,
            zero_division=0
        )[0]

        results.append({
            "experiment": experiment_name,
            "hidden_layers": str(hidden_layers),
            "features": len(selected_indices),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "middle_class_recall": middle_class_recall
        })

        print("\nVýsledky:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(
            f"Recall prostřední třídy: "
            f"{middle_class_recall:.4f}"
        )

    results_df = pd.DataFrame(results)

    print("\n========== SOUHRN B5 ==========")
    print(
        results_df.sort_values(
            "macro_f1",
            ascending=False
        ).to_string(index=False)
    )

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        DIAGNOSTICS_DIR / "experiment_B5.csv",
        index=False
    )

    return results_df


def run_b6(
    X_train, y_train, X_val, y_val,
    overall_mi_scores, class_2_f_ranking
):
    """
    Compare B4-B and B5-D architectures over multiple random seeds.
    Both architectures use the exact same 20 B4-B features.
    """
    print("\n========== EXPERIMENT B6: OVĚŘENÍ STABILITY ARCHITEKTURY ==========")

    # Reconstruct the exact B4-B feature selection.
    base_features = list(np.argsort(overall_mi_scores)[::-1][:15])

    additional_features = [
        index for index in class_2_f_ranking
        if index not in base_features
    ]

    selected_indices = base_features + additional_features[:5]
    feature_names = build_feature_names()

    print("\nPoužitá sada 20 příznaků B4-B:")
    for index in selected_indices:
        print(feature_names[index])

    # Same features and training conditions for both architectures.
    architectures = {
        "B4-B": (128, 64),
        "B5-D": (64, 64, 32)
    }

    seeds = [0, 1, 2, 42, 123]
    results = []

    for experiment_name, hidden_layers in architectures.items():
        print(f"\n========== {experiment_name}: {hidden_layers} ==========")

        for seed in seeds:
            print(f"\n--- Seed {seed} ---")

            model, scaler, _ = train_model(
                X_train[:, selected_indices],
                y_train,
                X_val[:, selected_indices],
                y_val,
                input_size=len(selected_indices),
                number_of_classes=3,
                hidden_layers=hidden_layers,
                dropout_rate=0.2,
                learning_rate=0.001,
                batch_size=128,
                epochs=100,
                patience=12,
                seed=seed
            )

            # Evaluate the restored best model on validation data.
            X_val_scaled = scaler.transform(
                X_val[:, selected_indices]
            )
            X_val_tensor = torch.tensor(
                X_val_scaled, dtype=torch.float32
            )

            device = next(model.parameters()).device
            model.eval()

            with torch.no_grad():
                predictions = model(
                    X_val_tensor.to(device)
                ).argmax(dim=1).cpu().numpy()

            accuracy = accuracy_score(y_val, predictions)
            macro_f1 = f1_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
            middle_recall = recall_score(
                y_val, predictions,
                labels=[1],
                average=None,
                zero_division=0
            )[0]

            results.append({
                "experiment": experiment_name,
                "hidden_layers": str(hidden_layers),
                "seed": seed,
                "features": len(selected_indices),
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "middle_class_recall": middle_recall
            })

            print(
                f"Accuracy: {accuracy:.5f} | "
                f"Macro F1: {macro_f1:.5f} | "
                f"Recall prostřední třídy: {middle_recall:.5f}"
            )

            if seed == 42:
                print("Confusion matrix:")
                print(confusion_matrix(y_val, predictions))

    results_df = pd.DataFrame(results)

    # Summary: mean and standard deviation across seeds.
    summary = results_df.groupby("experiment").agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        middle_recall_mean=("middle_class_recall", "mean"),
        middle_recall_std=("middle_class_recall", "std")
    ).reset_index()

    print("\n========== SOUHRN B6 ==========")
    print(summary.to_string(index=False))

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        DIAGNOSTICS_DIR / "experiment_B6_runs.csv",
        index=False
    )
    summary.to_csv(
        DIAGNOSTICS_DIR / "experiment_B6_summary.csv",
        index=False
    )

    return results_df, summary


def run_b7(
    X_train, y_train, X_val, y_val,
    overall_mi_scores, class_2_f_ranking
):
    """
    Screen MLP hyperparameters using the B4-B feature set
    and the original (128, 64) architecture.
    """

    print("\n========== EXPERIMENT B7: LADĚNÍ HYPERPARAMETRŮ ==========")

    # Reconstruct the exact B4-B feature selection.
    base_features = list(np.argsort(overall_mi_scores)[::-1][:15])

    additional_features = [
        index for index in class_2_f_ranking
        if index not in base_features
    ]

    selected_indices = base_features + additional_features[:5]

    feature_names = build_feature_names()

    print("\nPoužitá sada příznaků B4-B:")
    for index in selected_indices:
        print(feature_names[index])

    # Keep the architecture and all unlisted parameters fixed.
    experiments = {
        "B7-A baseline": {
            "learning_rate": 0.001,
            "dropout_rate": 0.2,
            "batch_size": 128
        },
        "B7-B learning rate 0.0005": {
            "learning_rate": 0.0005,
            "dropout_rate": 0.2,
            "batch_size": 128
        },
        "B7-C learning rate 0.002": {
            "learning_rate": 0.002,
            "dropout_rate": 0.2,
            "batch_size": 128
        },
        "B7-D dropout 0.1": {
            "learning_rate": 0.001,
            "dropout_rate": 0.1,
            "batch_size": 128
        },
        "B7-E dropout 0.3": {
            "learning_rate": 0.001,
            "dropout_rate": 0.3,
            "batch_size": 128
        },
        "B7-F batch size 64": {
            "learning_rate": 0.001,
            "dropout_rate": 0.2,
            "batch_size": 64
        },
        "B7-G batch size 256": {
            "learning_rate": 0.001,
            "dropout_rate": 0.2,
            "batch_size": 256
        }
    }

    results = []
    seed = 42

    for experiment_name, parameters in experiments.items():
        print(f"\n========== {experiment_name} ==========")
        print("Parametry:", parameters)

        model, scaler, _ = train_model(
            X_train[:, selected_indices],
            y_train,
            X_val[:, selected_indices],
            y_val,
            input_size=len(selected_indices),
            number_of_classes=3,
            hidden_layers=(128, 64),
            dropout_rate=parameters["dropout_rate"],
            learning_rate=parameters["learning_rate"],
            batch_size=parameters["batch_size"],
            epochs=100,
            patience=12,
            seed=seed
        )

        # Evaluate the best model restored by early stopping.
        X_val_scaled = scaler.transform(
            X_val[:, selected_indices]
        )

        X_val_tensor = torch.tensor(
            X_val_scaled,
            dtype=torch.float32
        )

        device = next(model.parameters()).device
        model.eval()

        with torch.no_grad():
            predictions = model(
                X_val_tensor.to(device)
            ).argmax(dim=1).cpu().numpy()

        accuracy = accuracy_score(y_val, predictions)

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        middle_recall = recall_score(
            y_val,
            predictions,
            labels=[1],
            average=None,
            zero_division=0
        )[0]

        results.append({
            "experiment": experiment_name,
            "learning_rate": parameters["learning_rate"],
            "dropout_rate": parameters["dropout_rate"],
            "batch_size": parameters["batch_size"],
            "seed": seed,
            "features": len(selected_indices),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "middle_class_recall": middle_recall
        })

        print("\nVÝSLEDKY:")
        print(f"Accuracy: {accuracy:.5f}")
        print(f"Macro F1: {macro_f1:.5f}")
        print(f"Recall prostřední třídy: {middle_recall:.5f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "macro_f1",
        ascending=False
    )

    print("\n========== SOUHRN B7 ==========")
    print(results_df.to_string(index=False))

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        DIAGNOSTICS_DIR / "experiment_B7.csv",
        index=False
    )

    return results_df


def run_b8(
    X_train,
    y_train,
    X_val,
    y_val,
    overall_mi_scores,
    class_2_f_ranking
):
    """
    B8 – ověření stability vybraných konfigurací hyperparametrů.

    Porovnává tři nejlepší konfigurace z experimentu B7
    pomocí pěti různých seedů.

    Používá:
    - architekturu MLP (128, 64),
    - 20 příznaků B4-B,
    - stejné trénovací a validační množiny.
    """

    # --------------------------------------------------
    # Definice experimentů
    # --------------------------------------------------

    configurations = {
        "B8-A dropout 0.3": {
            "learning_rate": 0.001,
            "dropout_rate": 0.3,
            "batch_size": 128
        },

        "B8-B batch size 64": {
            "learning_rate": 0.001,
            "dropout_rate": 0.2,
            "batch_size": 64
        },

        "B8-C dropout 0.1": {
            "learning_rate": 0.001,
            "dropout_rate": 0.1,
            "batch_size": 128
        }
    }

    seeds = [0, 1, 2, 42, 123]

    # --------------------------------------------------
    # Výběr 20 příznaků B4-B
    # --------------------------------------------------

    # Prvních 15 příznaků podle globálního MI
    selected_indices = list(
        np.argsort(overall_mi_scores)[::-1][:15]
    )

    # Doplnění 5 příznaků podle F-score prostřední třídy
    additional_indices = [
        idx for idx in class_2_f_ranking
        if idx not in selected_indices
    ][:5]

    selected_indices.extend(additional_indices)

    print("\n========== EXPERIMENT B8 ==========")
    print(f"Počet použitých příznaků: {len(selected_indices)}")
    print(f"Použité seedy: {seeds}")

    # --------------------------------------------------
    # Trénování a vyhodnocení modelů
    # --------------------------------------------------

    results = []

    for experiment_name, parameters in configurations.items():

        print(f"\n--- {experiment_name} ---")

        for seed in seeds:

            print(f"Seed: {seed}")

            # Trénování modelu
            model, scaler, _ = train_model(
                X_train[:, selected_indices],
                y_train,
                X_val[:, selected_indices],
                y_val,
                input_size=len(selected_indices),
                number_of_classes=3,
                hidden_layers=(128, 64),
                dropout_rate=parameters["dropout_rate"],
                learning_rate=parameters["learning_rate"],
                batch_size=parameters["batch_size"],
                epochs=100,
                patience=12,
                seed=seed
            )

            # Standardizace validačních dat
            X_val_scaled = scaler.transform(
                X_val[:, selected_indices]
            )

            # Predikce na validačních datech
            device = next(model.parameters()).device

            X_val_tensor = torch.tensor(
                X_val_scaled,
                dtype=torch.float32,
                device=device
            )

            model.eval()

            with torch.no_grad():
                outputs = model(X_val_tensor)
                predictions = torch.argmax(
                    outputs,
                    dim=1
                ).cpu().numpy()

            # Výpočet hodnoticích metrik
            accuracy = accuracy_score(
                y_val,
                predictions
            )

            macro_f1 = f1_score(
                y_val,
                predictions,
                average="macro"
            )

            middle_recall = recall_score(
                y_val,
                predictions,
                labels=[1],
                average=None,
                zero_division=0
            )[0]

            results.append({
                "experiment": experiment_name,
                "learning_rate": parameters["learning_rate"],
                "dropout_rate": parameters["dropout_rate"],
                "batch_size": parameters["batch_size"],
                "seed": seed,
                "features": len(selected_indices),
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "middle_class_recall": middle_recall
            })

            print(
                f"Accuracy: {accuracy:.4f} | "
                f"Macro F1: {macro_f1:.4f} | "
                f"Middle recall: {middle_recall:.4f}"
            )

    # --------------------------------------------------
    # Uložení jednotlivých výsledků
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    os.makedirs(
        "graphs/diagnostika",
        exist_ok=True
    )

    results_df.to_csv(
        "graphs/diagnostika/experiment_B8_detailed.csv",
        index=False
    )

    # --------------------------------------------------
    # Výpočet průměru a směrodatné odchylky
    # --------------------------------------------------

    summary = results_df.groupby("experiment").agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),

        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),

        middle_recall_mean=("middle_class_recall", "mean"),
        middle_recall_std=("middle_class_recall", "std")
    ).reset_index()

    summary = summary.sort_values(
        by="macro_f1_mean",
        ascending=False
    )

    summary.to_csv(
        "graphs/diagnostika/experiment_B8_summary.csv",
        index=False
    )

    print("\n========== SOUHRN B8 ==========")
    print(summary.to_string(index=False))

    print("\nVýsledky byly uloženy do:")
    print("graphs/diagnostika/experiment_B8_detailed.csv")
    print("graphs/diagnostika/experiment_B8_summary.csv")

    return results_df, summary