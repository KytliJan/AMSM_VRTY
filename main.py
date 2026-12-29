import numpy as np
from pathlib import Path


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
    plot_channel_diagnostics   
)

from src.mlp_model import train_model

# Cesta k datasetu
DATA_PATH = "data/VRTY_student.pkl"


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

    # Diagnostika pouze trénovacích dat
    diagnostic_data = train_data[train_idx]
    diagnostic_labels = train_labels[train_idx]

    # Číselná diagnostika kanálů
    diagnostic_results = diagnose_channels(
        diagnostic_data
    )

    # Grafická diagnostika kanálů
    plot_channel_diagnostics(
        diagnostic_data,
        diagnostic_labels
    )
    #plot_signals_by_class(train_data, train_labels) # Vykreslení signálů podle tříd

        # Výpočet příznaků
    print("\nVÝPOČET PŘÍZNAKŮ")

    features = load_or_extract_features(train_data)

    print("Rozměry příznaků:", features.shape)



        ## Analýza signálu ##

       # Vytvoření analýzy statistických příznaků pro trénovací množinu, 14 na senzor, 4 senzory = 56 příznaků
       # Vytvoření tabulky příznaků, zobrazujících grafů

    # Analýza příznaků na trénovací množině
    train_features = features[train_idx]

    train_feature_labels = train_labels[train_idx]


    # Vytvoření tabulky příznaků
    feature_df = create_feature_dataframe(
        train_features,
        train_labels[train_idx]
    )

    ## Základní statistický přehled
    #print("\nSTATISTICKÉ INFORMACE O PŘÍZNAZÍCH")
    #print(feature_df.groupby("class").median().T)
#
    ## Grafické porovnání příznaků mezi třídami
    #plot_feature_distributions(feature_df)
#
    ## Trénování modelu MLP ##

    #  První model MLP - 56 příznaků

    print("\nTRÉNOVÁNÍ MLP")

    # Validační příznaky
    val_features = features[val_idx]
    val_feature_labels = train_labels[val_idx]

    # Trénování modelu
    model, scaler, accuracy = train_model(
        train_features,
        train_feature_labels,
        val_features,
        val_feature_labels
    )


    # Druhý model MLP - 96 časových příznaků

    print("\nVÝPOČET ČASOVÝCH PŘÍZNAKŮ")

    segmented_features = load_or_extract_segmented_features(
        train_data
    )

    print("Rozměry časových příznaků:", segmented_features.shape)

    # Rozdělení příznaků podle původních indexů
    segmented_train_features = segmented_features[train_idx]
    segmented_val_features = segmented_features[val_idx]

    # Trénování druhého MLP
    print("\nTRÉNOVÁNÍ DRUHÉHO MLP (96 PŘÍZNAKŮ)")

    model_96, scaler_96, accuracy_96 = train_model(
        segmented_train_features,
        train_feature_labels,
        segmented_val_features,
        val_feature_labels,
        input_size=96
    )



    # Porovnání modelů
    print("\nPOROVNÁNÍ MODELŮ")
    print(f"MLP – 56 příznaků: {accuracy:.4f}")
    print(f"MLP – 96 příznaků: {accuracy_96:.4f}")


if __name__ == "__main__":
    main()
