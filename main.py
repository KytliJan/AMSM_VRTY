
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

# Cesta k datasetu
DATA_PATH = "data/VRTY_student.pkl"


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

    # Analýza příznaků na trénovací množině
    train_features = extract_signal_features(
        train_data[train_idx]
    )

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

if __name__ == "__main__":
    main()
