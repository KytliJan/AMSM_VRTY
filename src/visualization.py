import matplotlib.pyplot as plt
import numpy as np


def plot_signals_by_class(data, labels, samples_per_class=1):
    """
    Zobrazí časové průběhy všech čtyř kanálů
    pro vybrané vzorky jednotlivých tříd otupení.
    """

    classes = np.unique(labels)

    fig, axes = plt.subplots(
        len(classes),
        4,
        figsize=(16, 12)
    )

    for class_idx, cls in enumerate(classes):

        indices = np.where(labels == cls)[0]
        selected = indices[:samples_per_class]

        for sample_idx in selected:

            signal = data[sample_idx]

            for channel in range(4):

                axes[class_idx, channel].plot(
                    signal[channel],
                    linewidth=0.6
                )

                axes[class_idx, channel].set_title(
                    f"Otupení {cls} – AE{channel + 1}"
                )

                axes[class_idx, channel].set_xlabel(
                    "Vzorek"
                )

                axes[class_idx, channel].set_ylabel(
                    "Amplituda"
                )

    plt.tight_layout()
    plt.show()
    