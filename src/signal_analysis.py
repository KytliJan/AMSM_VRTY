
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis


FEATURE_NAMES = [
    "mean",
    "std",
    "rms",
    "mean_abs",
    "peak_to_peak",
    "max_abs",
    "skewness",
    "kurtosis",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_entropy",
    "low_band_power",
    "mid_band_power",
    "high_band_power"
]


def extract_signal_features(data):
    """
    Vypočítá statistické a frekvenční příznaky
    pro všechny vzorky a čtyři kanály.

    Vstup:
        data: (N, 4, 6000)

    Výstup:
        features: (N, 56)
    """

    number_of_samples = data.shape[0]
    number_of_channels = data.shape[1]

    features = np.zeros(
        (number_of_samples, number_of_channels * len(FEATURE_NAMES))
    )

    for i in range(number_of_samples):

        for ch in range(number_of_channels):

            signal = np.asarray(data[i, ch], dtype=np.float64)

            # Statistické příznaky
            mean = np.mean(signal)
            std = np.std(signal)
            rms = np.sqrt(np.mean(signal ** 2))
            mean_abs = np.mean(np.abs(signal))
            peak_to_peak = np.ptp(signal)
            max_abs = np.max(np.abs(signal))

            skewness = skew(signal)
            kurt = kurtosis(signal)

            zero_crossing_rate = np.mean(
                signal[:-1] * signal[1:] < 0
            )

            # Frekvenční analýza
            spectrum = np.abs(np.fft.rfft(signal)) ** 2

            # Normalizované frekvence 0 až 0.5
            frequencies = np.fft.rfftfreq(len(signal), d=1.0)

            total_power = np.sum(spectrum)

            if total_power > 0:

                probability = spectrum / total_power

                spectral_centroid = np.sum(
                    frequencies * probability
                )

                nonzero = probability > 0

                spectral_entropy = -np.sum(
                    probability[nonzero] *
                    np.log2(probability[nonzero])
                )

                spectral_entropy /= np.log2(len(probability))

                # Podíly energie ve třech pásmech
                low = np.sum(spectrum[frequencies < 0.1])
                mid = np.sum(
                    spectrum[
                        (frequencies >= 0.1) &
                        (frequencies < 0.25)
                    ]
                )
                high = np.sum(spectrum[frequencies >= 0.25])

                low /= total_power
                mid /= total_power
                high /= total_power

            else:
                spectral_centroid = 0
                spectral_entropy = 0
                low = mid = high = 0

            values = [
                mean,
                std,
                rms,
                mean_abs,
                peak_to_peak,
                max_abs,
                skewness,
                kurt,
                zero_crossing_rate,
                spectral_centroid,
                spectral_entropy,
                low,
                mid,
                high
            ]

            start = ch * len(FEATURE_NAMES)

            features[i, start:start + len(FEATURE_NAMES)] = values

    return features


def create_feature_dataframe(features, labels):

    columns = [
        f"AE{ch + 1}_{feature}"
        for ch in range(4)
        for feature in FEATURE_NAMES
    ]

    df = pd.DataFrame(features, columns=columns)
    df["class"] = labels

    return df


def plot_feature_distributions(df):
    """
    Porovná rozdělení vybraných příznaků
    mezi pěti třídami otupení.
    """

    selected_features = [
    "mean",
    "std",
    "rms",
    "mean_abs",
    "peak_to_peak",
    "max_abs",
    "skewness",
    "kurtosis",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_entropy",
    "low_band_power",
    "mid_band_power",
    "high_band_power"
    ]

    for feature in selected_features:

        fig, axes = plt.subplots(
            1, 4, figsize=(16, 4)
        )

        for ch in range(4):

            column = f"AE{ch + 1}_{feature}"

            groups = [
                df.loc[df["class"] == cls, column].values
                for cls in sorted(df["class"].unique())
            ]

            axes[ch].boxplot(groups)

            axes[ch].set_title(f"AE{ch + 1} – {feature}")
            axes[ch].set_xlabel("Otupení")
            axes[ch].set_ylabel(feature)
            axes[ch].set_xticks(range(1, 6))
            axes[ch].set_xticklabels(
                sorted(df["class"].unique())
            )

        fig.suptitle(f"Porovnání příznaku: {feature}")
        plt.tight_layout()
        plt.show()
