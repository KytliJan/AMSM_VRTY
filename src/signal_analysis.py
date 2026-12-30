
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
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


def extract_segmented_features(data, number_of_segments=6):
    """
    Rozdělí každý signál na šest časových úseků.
    Z každého úseku vypočítá čtyři příznaky.

    Vstup: (N, 4, 6000)
    Výstup: (N, 96)
    """

    number_of_samples, number_of_channels, signal_length = data.shape

    if signal_length % number_of_segments != 0:
        raise ValueError("Délka signálu není dělitelná počtem úseků.")

    segment_length = signal_length // number_of_segments

    features = np.zeros(
        (number_of_samples, number_of_channels *
         number_of_segments * 4),
        dtype=np.float32
    )

    for i in range(number_of_samples):
        for ch in range(number_of_channels):
            for segment_idx in range(number_of_segments):

                start = segment_idx * segment_length
                end = start + segment_length

                signal = np.asarray(
                    data[i, ch, start:end],
                    dtype=np.float64
                )

                # Výpočet čtyř příznaků
                rms = np.sqrt(np.mean(signal ** 2))
                std = np.std(signal)
                max_abs = np.max(np.abs(signal))
                peak_to_peak = np.ptp(signal)

                values = [rms, std, max_abs, peak_to_peak]

                feature_start = (
                    ch * number_of_segments * 4
                    + segment_idx * 4
                )

                features[
                    i, feature_start:feature_start + 4
                ] = values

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


SAMPLING_FREQUENCY = 3_125_000  # Hz


def diagnose_channels(data):
    """
    Diagnostika kvality surových signálů.
    Každý senzor je vyhodnocován samostatně.

    data: (počet vzorků, 4 kanály, délka signálu)
    """

    results = []

    for ch in range(data.shape[1]):

        signals = np.asarray(data[:, ch, :], dtype=np.float64)

        finite_mask = np.isfinite(signals)
        invalid_records = np.any(~finite_mask, axis=1)

        # Neplatné hodnoty nahradíme NaN pouze pro výpočet statistik.
        clean_signals = np.where(finite_mask, signals, np.nan)

        rms = np.sqrt(np.nanmean(clean_signals ** 2, axis=1))
        std = np.nanstd(clean_signals, axis=1)
        max_abs = np.nanmax(np.abs(clean_signals), axis=1)

        zero_records = np.all(
            np.nan_to_num(clean_signals) == 0,
            axis=1
        )

        # Robustní detekce odlehlých RMS hodnot pomocí MAD.
        median_rms = np.nanmedian(rms)
        mad_rms = np.nanmedian(np.abs(rms - median_rms))

        if mad_rms > 0:
            robust_z = (
                0.6745 * (rms - median_rms) / mad_rms
            )
            outliers = np.abs(robust_z) > 3.5
        else:
            outliers = np.zeros(len(rms), dtype=bool)

        results.append({
            "channel": f"AE{ch + 1}",
            "invalid_records": int(np.sum(invalid_records)),
            "zero_records": int(np.sum(zero_records)),
            "outlier_records_RMS": int(np.sum(outliers)),
            "RMS_median": np.nanmedian(rms),
            "RMS_std": np.nanstd(rms),
            "STD_median": np.nanmedian(std),
            "max_abs_median": np.nanmedian(max_abs),
            "max_abs_max": np.nanmax(max_abs),
            "RMS_min": np.nanmin(rms),
            "RMS_max": np.nanmax(rms)
        })

    df = pd.DataFrame(results)

    print("\nDIAGNOSTIKA JEDNOTLIVÝCH KANÁLŮ")
    print(df.to_string(index=False))

    return df


def plot_channel_diagnostics(data, labels, output_dir="graphs/diagnostika"):
    """
    Vykreslí časové průběhy a průměrná frekvenční spektra
    pro každý kanál a každou třídu.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    number_of_channels = data.shape[1]
    classes = np.unique(labels)

    # Časová osa v milisekundách.
    signal_length = data.shape[2]

    time = (
        np.arange(signal_length) /
        SAMPLING_FREQUENCY * 1000
    )

    # Frekvenční osa v Hz.
    frequencies = np.fft.rfftfreq(
        signal_length,
        d=1 / SAMPLING_FREQUENCY
    )

    for ch in range(number_of_channels):

        fig, axes = plt.subplots(
            5, 2,
            figsize=(14, 16)
        )

        fig.suptitle(
            f"Diagnostika kanálu AE{ch + 1}",
            fontsize=15
        )

        for row, class_id in enumerate(classes):

            class_indices = np.where(labels == class_id)[0]

            # Vybereme první vzorek dané třídy.
            signal = np.asarray(
                data[class_indices[0], ch, :],
                dtype=np.float64
            )

            # Časový průběh.
            axes[row, 0].plot(time, signal)
            axes[row, 0].set_title(
                f"Třída {class_id} – časový průběh"
            )
            axes[row, 0].set_xlabel("Čas [ms]")
            axes[row, 0].set_ylabel("Amplituda")
            axes[row, 0].grid(True)

            # Průměrné výkonové spektrum třídy.
            spectra = []

            for idx in class_indices:

                current_signal = np.asarray(
                    data[idx, ch, :],
                    dtype=np.float64
                )

                if not np.all(np.isfinite(current_signal)):
                    continue

                # Odstranění DC složky pouze pro analýzu spektra.
                current_signal = (
                    current_signal - np.mean(current_signal)
                )

                spectrum = np.abs(
                    np.fft.rfft(current_signal)
                ) ** 2

                spectra.append(spectrum)

            if spectra:

                mean_spectrum = np.mean(
                    spectra,
                    axis=0
                )

                axes[row, 1].plot(
                    frequencies / 1e6,
                    10 * np.log10(
                        mean_spectrum + 1e-20
                    )
                )

            axes[row, 1].set_title(
                f"Třída {class_id} – průměrné spektrum"
            )
            axes[row, 1].set_xlabel("Frekvence [MHz]")
            axes[row, 1].set_ylabel("Výkon [dB]")
            axes[row, 1].grid(True)

        plt.tight_layout()

        fig.savefig(
            output_path / f"AE{ch + 1}_diagnostika.png",
            dpi=150
        )

        plt.close(fig)

    print(
        f"\nGrafy diagnostiky byly uloženy do: {output_path}"
    )



def analyze_rms_by_class(data, labels, output_dir="graphs/diagnostika"):
    """
    Porovná RMS jednotlivých kanálů mezi třídami.

    Odlehlé hodnoty identifikuje pomocí MAD
    samostatně pro každý kanál.

    Výstupy:
        - boxplot RMS podle tříd
        - tabulka statistik podle tříd
        - CSV soubor s výsledky
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    classes = np.sort(np.unique(labels))
    number_of_channels = data.shape[1]

    # Výpočet RMS každého vzorku a každého kanálu.
    rms_values = np.sqrt(
        np.mean(
            np.asarray(data, dtype=np.float64) ** 2,
            axis=2
        )
    )

    results = []

    # Vykreslení RMS pro jednotlivé kanály.
    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    axes = axes.flatten()

    for ch in range(number_of_channels):

        channel_rms = rms_values[:, ch]

        # MAD pro celý kanál.
        median_rms = np.median(channel_rms)

        mad_rms = np.median(
            np.abs(channel_rms - median_rms)
        )

        if mad_rms > 0:
            robust_z = (
                0.6745 *
                (channel_rms - median_rms) /
                mad_rms
            )

            outlier_mask = np.abs(robust_z) > 3.5

        else:
            outlier_mask = np.zeros(
                len(channel_rms),
                dtype=bool
            )

        # Boxplot podle tříd.
        groups = [
            channel_rms[labels == cls]
            for cls in classes
        ]

        axes[ch].boxplot(
            groups,
            tick_labels=classes,
            showfliers=True
        )

        axes[ch].set_title(
            f"AE{ch + 1} – RMS podle tříd"
        )

        axes[ch].set_xlabel("Třída otupení")
        axes[ch].set_ylabel("RMS")
        axes[ch].set_yscale("log")
        axes[ch].grid(True, alpha=0.3)

        # Statistiky jednotlivých tříd.
        for cls in classes:

            class_mask = labels == cls

            class_rms = channel_rms[class_mask]
            class_outliers = outlier_mask[class_mask]

            results.append({
                "channel": f"AE{ch + 1}",
                "class": cls,
                "count": len(class_rms),
                "outliers": int(np.sum(class_outliers)),
                "outlier_percentage": (
                    100 * np.mean(class_outliers)
                ),
                "RMS_median": np.median(class_rms),
                "RMS_mean": np.mean(class_rms),
                "RMS_q95": np.percentile(class_rms, 95),
                "RMS_max": np.max(class_rms)
            })

    plt.tight_layout()

    fig.savefig(
        output_path / "RMS_podle_trid.png",
        dpi=150
    )

    plt.close(fig)

    # Výsledná tabulka.
    results_df = pd.DataFrame(results)

    print("\nRMS A ODLEHLÉ HODNOTY PODLE TŘÍD")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # Uložení výsledků.
    results_df.to_csv(
        output_path / "RMS_podle_trid.csv",
        index=False
    )

    print(
        f"\nGraf a tabulka uloženy do: {output_path}"
    )

    return results_df
