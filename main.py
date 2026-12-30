"""Entry point for the VRTY signal-classification experiments."""

import numpy as np

from src.config import (
    DATA_PATH, DIAGNOSTICS_DIR, EXPECTED_FEATURE_COUNT,
    EXPECTED_SEGMENTED_FEATURE_COUNT, RANDOM_STATE
)
from src.data_loader import load_dataset, split_dataset, print_dataset_info, print_split_info
from src.experiments import run_b2, run_b3, run_b4, run_b5, run_b6, run_b7, run_b8
from src.feature_selection import rank_features
from src.signal_analysis import extract_signal_features, extract_segmented_features


def load_or_extract_features(train_data):
    """Load cached 56-feature vectors or calculate and cache them."""
    cache_path = DATA_PATH.parent / "features_v1.npy"
    if cache_path.exists():
        print("\nNačítání uložených příznaků...")
        features = np.load(cache_path, allow_pickle=False)
        if features.shape == (len(train_data), EXPECTED_FEATURE_COUNT):
            print("Příznaky byly úspěšně načteny.")
            return features
        print("Uložené příznaky mají nesprávné rozměry. Proběhne nový výpočet.")

    print("\nVýpočet příznaků...")
    features = extract_signal_features(train_data)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    print(f"Příznaky byly uloženy do: {cache_path}")
    return features


def load_or_extract_segmented_features(train_data):
    """Load cached segmented features or calculate them when needed."""
    cache_path = DATA_PATH.parent / "features_segmented_v1.npy"
    if cache_path.exists():
        print("\nNačítání časových příznaků...")
        features = np.load(cache_path, allow_pickle=False)
        if features.shape == (len(train_data), EXPECTED_SEGMENTED_FEATURE_COUNT):
            print("Časové příznaky byly načteny.")
            return features
        print("Nesprávné rozměry cache. Proběhne nový výpočet.")

    print("\nVýpočet časových příznaků...")
    features = extract_segmented_features(train_data, number_of_segments=6)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    print(f"Časové příznaky uloženy do: {cache_path}")
    return features


def main():
    """Load data, create a fixed split and run experiments B2-B4."""
    train_data, train_labels, eval_data = load_dataset(DATA_PATH)
    print_dataset_info(train_data, train_labels, eval_data)

    train_idx, val_idx, test_idx = split_dataset(
        train_labels, random_state=RANDOM_STATE
    )
    print_split_info(train_labels, train_idx, val_idx, test_idx)

    print("\nVÝPOČET PŘÍZNAKŮ")
    features = load_or_extract_features(train_data)
    print("Rozměry příznaků:", features.shape)

    X_train = features[train_idx]
    X_val = features[val_idx]
    y_train = train_labels[train_idx]
    y_val = train_labels[val_idx]

    # B2-B4 use only original classes 1, 2 and 3.
    train_mask = np.isin(y_train, [1, 2, 3])
    val_mask = np.isin(y_val, [1, 2, 3])
    X_train_mid = X_train[train_mask]
    X_val_mid = X_val[val_mask]
    y_train_original = y_train[train_mask]
    y_train_mid = y_train_original - 1
    y_val_mid = y_val[val_mask] - 1

    # Feature ranking is fitted only on the training subset.
    ranking = rank_features(X_train_mid, y_train_mid, RANDOM_STATE)
    print("\nNEJVÝZNAMNĚJŠÍ PŘÍZNAKY PRO TŘÍDY 1, 2 A 3")
    print(ranking.sort_values("F_score", ascending=False).head(20).to_string(index=False))

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    ranking.sort_values("F_score", ascending=False).to_csv(
        DIAGNOSTICS_DIR / "feature_ranking_123.csv", index=False
    )

    # The original B2 MI ranking was sorted after the F-score ranking.
    # Keep that ordering so ties in MI retain the same deterministic order.
    ranking_for_b2 = ranking.sort_values("F_score", ascending=False)
    run_b2(X_train_mid, y_train_mid, X_val_mid, y_val_mid, ranking_for_b2)
    class_2_f_ranking, _ = run_b3(X_train_mid, y_train_original)
#    
#    
#    run_b4(
#        X_train_mid, y_train_mid, X_val_mid, y_val_mid,
#        ranking["MI_score"].to_numpy(), class_2_f_ranking
#    )
#
#
#    run_b5(
#        X_train_mid,
#        y_train_mid,
#        X_val_mid,
#        y_val_mid,
#        ranking["MI_score"].to_numpy(),
#        class_2_f_ranking,
#        seed=RANDOM_STATE
#    )
#
#
#    # B6: Stability comparison of B4-B and B5-D.
#
#    run_b6(
#        X_train_mid,
#        y_train_mid,
#        X_val_mid,
#        y_val_mid,
#        ranking["MI_score"].to_numpy(),
#        class_2_f_ranking
#    )
#    # test_idx remains separate and is not used for feature/model selection.


#        # B7: Hyperparameter screening using the B4-B feature set.
#    run_b7(
#        X_train_mid,
#        y_train_mid,
#        X_val_mid,
#        y_val_mid,
#        ranking["MI_score"].to_numpy(),
#        class_2_f_ranking
#    )


    # --------------------------------------------------
    # B8 – ověření stability vybraných hyperparametrů
    # --------------------------------------------------

    run_b8(
        X_train_mid,
        y_train_mid,
        X_val_mid,
        y_val_mid,
        ranking["MI_score"].to_numpy(),
        class_2_f_ranking
    )


if __name__ == "__main__":
    main()
