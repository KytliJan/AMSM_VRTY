import numpy as np
from pathlib import Path
from sklearn.feature_selection import f_classif, mutual_info_classif
import pandas as pd

from src.data_loader import (
    load_dataset,
    split_dataset,
    print_dataset_info,
    print_split_info
)

from src.visualization import plot_signals_by_class

from src.signal_analysis import (
    extract_signal_features,
    extract_segmented_features,
    create_feature_dataframe,
    plot_feature_distributions,
    diagnose_channels,
    plot_channel_diagnostics,
    analyze_rms_by_class,
    FEATURE_NAMES
)

from src.mlp_model import train_model


# Cesta k datasetu

DATA_PATH = "data/VRTY_student.pkl"

feature_names = [
    f"AE{ch + 1}_{feature}"
    for ch in range(4)
    for feature in FEATURE_NAMES
]

# Uložení příznaků, aby se nemusely pokaždé počítat znovu

def load_or_extract_features(train_data):
    """Načte uložené příznaky nebo je nově vypočítá."""

    cache_path = Path("data/features_v1.npy")

    # Pokud již příznaky existují, načtou se z disku
    if cache_path.exists():

        print("\nNačítání uložených příznaků...")

        features = np.load(
            cache_path,
            allow_pickle=False
        )

        # Kontrola rozměrů uložených příznaků
        expected_shape = (len(train_data), 56)

        if features.shape == expected_shape:
            print("Příznaky byly úspěšně načteny.")
            return features

        print("Uložené příznaky mají nesprávné rozměry.")
        print("Proběhne nový výpočet.")

    # Výpočet příznaků
    print("\nVýpočet příznaků...")

    features = extract_signal_features(train_data)

    # Uložení na disk
    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(cache_path, features)

    print(f"Příznaky byly uloženy do: {cache_path}")

    return features


def load_or_extract_segmented_features(train_data):
    """Načte nebo vypočítá 96 časových příznaků."""

    cache_path = Path("data/features_segmented_v1.npy")

    if cache_path.exists():

        print("\nNačítání časových příznaků...")

        features = np.load(
            cache_path,
            allow_pickle=False
        )

        expected_shape = (len(train_data), 96)

        if features.shape == expected_shape:
            print("Časové příznaky byly načteny.")
            return features

        print("Nesprávné rozměry cache. Proběhne nový výpočet.")

    print("\nVýpočet časových příznaků...")

    features = extract_segmented_features(
        train_data,
        number_of_segments=6
    )

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(cache_path, features)

    print(f"Příznaky uloženy do: {cache_path}")

    return features


def extract_rms_features(data):
    """
    Vypočítá RMS pro každý vzorek a každý kanál.

    Vstup:
        data: (N, 4, 6000)

    Výstup:
        features: (N, 4)
    """
    data = np.asarray(data, dtype=np.float64)

    rms = np.sqrt(
        np.mean(data ** 2, axis=2)
    )

    return rms



def main():

    # Načtení dat
    train_data, train_labels, eval_data = load_dataset(
        DATA_PATH
    )

    # Informace o datasetu
    print_dataset_info(
        train_data,
        train_labels,
        eval_data
    )

    # Rozdělení datasetu
    train_idx, val_idx, test_idx = split_dataset(
        train_labels,
        random_state=42
    )

    # Kontrola rozdělení
    print_split_info(
        train_labels,
        train_idx,
        val_idx,
        test_idx
    )

    # Výpočet příznaků
    print("\nVÝPOČET PŘÍZNAKŮ")

    features = load_or_extract_features(train_data)

    print("Rozměry příznaků:", features.shape)

    # Rozdělení příznaků a labelů
    X_train_features = features[train_idx]
    X_val_features = features[val_idx]

    y_train = train_labels[train_idx]
    y_val = train_labels[val_idx]

    # Diagnostika pouze trénovacích dat
    diagnostic_data = train_data[train_idx]
    diagnostic_labels = y_train

#    # Analýza RMS podle tříd
#    rms_class_results = analyze_rms_by_class(
#        diagnostic_data,
#        diagnostic_labels
#    )

    # RMS příznaky
    train_rms = extract_rms_features(
        train_data[train_idx]
    )

    val_rms = extract_rms_features(
        train_data[val_idx]
    )

    # Logaritmická transformace
    train_rms_log = np.log10(train_rms + 1e-8)
    val_rms_log = np.log10(val_rms + 1e-8)

#    # Experiment A1 – RMS
#    print("\n========== EXPERIMENT A1: RMS ==========")
#
#    model_rms, scaler_rms, accuracy_rms = train_model(
#        train_rms,
#        y_train,
#        val_rms,
#        y_val,
#        input_size=4,
#        seed=42,
#        number_of_classes=5
#    )
#
#    # Experiment A2 – log RMS
#    print("\n========== EXPERIMENT A2: LOG RMS ==========")
#
#    model_rms_log, scaler_rms_log, accuracy_rms_log = train_model(
#        train_rms_log,
#        y_train,
#        val_rms_log,
#        y_val,
#        input_size=4,
#        number_of_classes=5,
#        seed=42
#    )

    # Výběr pouze tříd 1, 2 a 3
    train_mask = np.isin(y_train, [1, 2, 3])
    val_mask = np.isin(y_val, [1, 2, 3])

    X_train_mid = X_train_features[train_mask]
    y_train_mid = y_train[train_mask] - 1

    X_val_mid = X_val_features[val_mask]
    y_val_mid = y_val[val_mask] - 1

    # Původní označení tříd 1, 2 a 3
    y_train_mid_original = y_train[train_mask]

    # Převedené označení tříd 0, 1 a 2
    y_train_mid = y_train_mid_original - 1

    # Názvy příznaků
    feature_names = [
        f"AE{ch + 1}_{feature}"
        for ch in range(4)
        for feature in FEATURE_NAMES
    ]

    # ANOVA F-test
    f_scores, p_values = f_classif(
        X_train_mid,
        y_train_mid
    )

    # Mutual Information
    mi_scores = mutual_info_classif(
        X_train_mid,
        y_train_mid,
        random_state=42
    )

    # Přehled výsledků
    feature_ranking = pd.DataFrame({
        "feature": feature_names,
        "F_score": f_scores,
        "p_value": p_values,
        "MI_score": mi_scores
    })

    feature_ranking = feature_ranking.sort_values(
        "F_score",
        ascending=False
    )

    print("\nNEJVÝZNAMNĚJŠÍ PŘÍZNAKY PRO TŘÍDY 1, 2 A 3")
    print(feature_ranking.head(20).to_string(index=False))

    feature_ranking.to_csv(
        "graphs/diagnostika/feature_ranking_123.csv",
        index=False
    )

        # Seřazení příznaků podle Mutual Information
    feature_ranking_mi = feature_ranking.sort_values(
        "MI_score",
        ascending=False
    )

    # Počty příznaků pro testování
    feature_counts = [5, 10, 15]

    print("\n========== EXPERIMENT B2: VÝBĚR PŘÍZNAKŮ ==========")

    results = []

    # Experimenty podle F-score
    for number in feature_counts:

        selected_features = feature_ranking.head(number)["feature"].tolist()

        selected_indices = [
            feature_names.index(name)
            for name in selected_features
        ]

        print(f"\n--- B2: TOP {number} PŘÍZNAKŮ PODLE F-SCORE ---")
        print("Vybrané příznaky:", selected_features)

        model, scaler, accuracy = train_model(
            X_train_mid[:, selected_indices],
            y_train_mid,
            X_val_mid[:, selected_indices],
            y_val_mid,
            input_size=number,
            number_of_classes=3,
            seed=42
        )

        results.append({
            "method": "F-score",
            "features": number,
            "accuracy": accuracy
        })


    # Experiment podle Mutual Information
    for number in feature_counts:

        selected_features = feature_ranking_mi.head(number)["feature"].tolist()

        selected_indices = [
            feature_names.index(name)
            for name in selected_features
        ]

        print(f"\n--- B2: TOP {number} PŘÍZNAKŮ PODLE MI ---")
        print("Vybrané příznaky:", selected_features)

        model, scaler, accuracy = train_model(
            X_train_mid[:, selected_indices],
            y_train_mid,
            X_val_mid[:, selected_indices],
            y_val_mid,
            input_size=number,
            number_of_classes=3,
            seed=42
        )

        results.append({
            "method": "Mutual Information",
            "features": number,
            "accuracy": accuracy
        })


    # Souhrn výsledků
    results_df = pd.DataFrame(results)

    print("\nSROVNÁNÍ EXPERIMENTŮ B2")
    print(
        results_df.sort_values(
            "accuracy",
            ascending=False
        ).to_string(index=False)
    )

    results_df.to_csv(
        "graphs/diagnostika/experiment_B2.csv",
        index=False
    )


    # --------------------------------------------------
    # B3: CILENY VYBER PRIZNAKU PRO TRIDU 2
    # --------------------------------------------------

    print("\n========== EXPERIMENT B3 ==========")

    # Binární označení:
    # 1 = původní třída 2
    # 0 = původní třída 1 nebo 3

    y_class_2 = (y_train_mid_original == 2).astype(int)

    # ANOVA F-test
    f_scores_class2, p_values_class2 = f_classif(
        X_train_mid,
        y_class_2
    )

    # Mutual Information
    mi_scores_class2 = mutual_info_classif(
        X_train_mid,
        y_class_2,
        random_state=42
    )

    # Seřazení příznaků
    f_ranking_class2 = np.argsort(f_scores_class2)[::-1]
    mi_ranking_class2 = np.argsort(mi_scores_class2)[::-1]

    print("\nTOP 15 příznaků podle F-score pro třídu 2:")

    for idx in f_ranking_class2[:15]:
        print(
            f"{feature_names[idx]:30s} "
            f"F-score: {f_scores_class2[idx]:.4f}"
        )

    print("\nTOP 15 příznaků podle MI pro třídu 2:")

    for idx in mi_ranking_class2[:15]:
        print(
            f"{feature_names[idx]:30s} "
            f"MI: {mi_scores_class2[idx]:.6f}"
        )

    ## --------------------------------------------------
    ## B3: SESTAVENI EXPERIMENTU
    ## --------------------------------------------------
#
    ## 15 nejlepších příznaků podle celkového MI
    #features_b3_a = list(
    #    np.argsort(mi_scores)[::-1][:15]
    #)
#
    ## 15 nejlepších příznaků podle F-score pro třídu 2
    #features_b3_b = list(
    #    f_ranking_class2[:15]
    #)
#
    ## 15 nejlepších příznaků podle MI pro třídu 2
    #features_b3_c = list(
    #    mi_ranking_class2[:15]
    #)
#
    #experiments_b3 = {
    #    "B3-A: Celkové MI": features_b3_a,
    #    "B3-B: F-score třídy 2": features_b3_b,
    #    "B3-C: MI třídy 2": features_b3_c
    #}
#
    #print("\n========== SROVNÁNÍ VÝBĚRU B3 ==========")
#
    #for name, indices in experiments_b3.items():
    #    print(f"\n{name}")
#
    #    for idx in indices:
    #        print(f"  {feature_names[idx]}")
#
#
    #results_b3 = []
#
    #for experiment_name, selected_features in experiments_b3.items():
#
    #    print(f"\n========== {experiment_name} ==========")
#
    #    X_train_selected = X_train_mid[:, selected_features]
    #    X_val_selected = X_val_mid[:, selected_features]
#
    #    model, scaler, accuracy = train_model(
    #        X_train_selected,
    #        y_train_mid,
    #        X_val_selected,
    #        y_val_mid,
    #        input_size=len(selected_features),
    #        number_of_classes=3
    #    )
#
    #    results_b3.append({
    #        "method": experiment_name,
    #        "features": len(selected_features),
    #        "accuracy": accuracy
    #    })
#
    #results_b3_df = pd.DataFrame(results_b3)
#
    #print("\n========== VÝSLEDKY B3 ==========")
#
    #print(
    #    results_b3_df.sort_values(
    #        "accuracy",
    #        ascending=False
    #    ).to_string(index=False)
    #)


    # --------------------------------------------------
    # B4: KOMBINACE CELKOVEHO MI A F-SCORE TRIDY 2
    # --------------------------------------------------

    print("\n========== EXPERIMENT B4 ==========")

    # Základních 15 příznaků podle celkového MI
    base_features = list(
        np.argsort(mi_scores)[::-1][:15]
    )

    # Příznaky podle F-score pro třídu 2,
    # které ještě nejsou v základním výběru
    additional_features = [
        idx for idx in f_ranking_class2
        if idx not in base_features
    ]

    # Vytvoření experimentů
    features_b4_5 = base_features + additional_features[:5]
    features_b4_10 = base_features + additional_features[:10]

    experiments_b4 = {
        "B4-A: Celkové MI": base_features,
        "B4-B: MI + 5 F-score": features_b4_5,
        "B4-C: MI + 10 F-score": features_b4_10
    }

    results_b4 = []

    for experiment_name, selected_features in experiments_b4.items():

        print(f"\n========== {experiment_name} ==========")

        print("Počet příznaků:", len(selected_features))

        print("Vybrané příznaky:")
        for idx in selected_features:
            print(feature_names[idx])

        X_train_selected = X_train_mid[:, selected_features]
        X_val_selected = X_val_mid[:, selected_features]

        model, scaler, accuracy = train_model(
            X_train_selected,
            y_train_mid,
            X_val_selected,
            y_val_mid,
            input_size=len(selected_features),
            number_of_classes=3
        )

        results_b4.append({
            "method": experiment_name,
            "features": len(selected_features),
            "accuracy": accuracy
        })

    results_b4_df = pd.DataFrame(results_b4)

    print("\n========== VÝSLEDKY B4 ==========")

    print(
        results_b4_df.sort_values(
            "accuracy",
            ascending=False
        ).to_string(index=False)
    )
if __name__ == "__main__":
    main()