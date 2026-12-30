"""Feature ranking utilities used by experiments B2-B4."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, mutual_info_classif

from src.signal_analysis import FEATURE_NAMES


def build_feature_names(number_of_channels=4):
    """Return feature names in the same order as extract_signal_features()."""
    return [
        f"AE{channel + 1}_{feature}"
        for channel in range(number_of_channels)
        for feature in FEATURE_NAMES
    ]


def rank_features(X, y, random_state=42):
    """Calculate ANOVA F-score and mutual information for every feature."""
    f_scores, p_values = f_classif(X, y)
    mi_scores = mutual_info_classif(
        X,
        y,
        random_state=random_state
    )

    ranking = pd.DataFrame({
        "feature": build_feature_names(),
        "F_score": f_scores,
        "p_value": p_values,
        "MI_score": mi_scores
    })

    return ranking


def get_feature_indices(ranking, feature_names, method, count):
    """Return indices of the top features for the selected ranking method."""
    score_column = {
        "f_score": "F_score",
        "mutual_information": "MI_score"
    }[method]

    selected_names = (
        ranking.sort_values(score_column, ascending=False)
        .head(count)["feature"]
        .tolist()
    )

    return [feature_names.index(name) for name in selected_names]


def rank_features_for_binary_class(X, y, random_state=42):
    """Rank features for distinguishing one class from the other two."""
    f_scores, _ = f_classif(X, y)
    mi_scores = mutual_info_classif(
        X,
        y,
        random_state=random_state
    )

    return (
        np.argsort(f_scores)[::-1],
        np.argsort(mi_scores)[::-1],
        f_scores,
        mi_scores
    )
