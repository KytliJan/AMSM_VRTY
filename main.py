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
    create_feature_dataframe,
    plot_feature_distributions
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
        train_labels
    )

    # Kontrola rozdělení
    print_split_info(
        train_labels,
        train_idx,
        val_idx,
        test_idx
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
    train_features = extract_signal_features(
        train_data[train_idx]
    )

    train_feature_labels = train_labels[train_idx]


    # Vytvoření tabulky příznaků
    feature_df = create_feature_dataframe(
        train_features,
        train_labels[train_idx]
    )

    # Základní statistický přehled
    print("\nSTATISTICKÉ INFORMACE O PŘÍZNAZÍCH")
    print(feature_df.groupby("class").median().T)

    # Grafické porovnání příznaků mezi třídami
    plot_feature_distributions(feature_df)

    # Trénování modelu MLP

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

if __name__ == "__main__":
    main()
