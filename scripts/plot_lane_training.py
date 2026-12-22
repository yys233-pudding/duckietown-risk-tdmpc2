"""Plot validation metrics for road preview training."""

from pathlib import Path
import numpy as np
from scripts.plot_paired import plt, save


def plot_training(root):
    data = np.loadtxt(root / "training.txt", usecols=(0, 4, 5, 6, 11, 12, 13, 14))
    epoch, short, mid, far, gap, miss, fp, score = data.T
    chosen = epoch[score.argmin()]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    panels = [
        (
            "Lateral error",
            "MAE (cm)",
            ((short, "19 cm"), (mid, "31 cm"), (far, "44 cm")),
        ),
        ("Obstacle distance", "MAE (cm)", ((gap, "18–68 cm ahead"),)),
        ("Lane occupancy", "Rate (%)", ((miss, "Miss"), (fp, "False positive"))),
    ]
    for ax, (title, label, series) in zip(axes, panels):
        for (values, name), color in zip(series, ("#00776e", "#bc5428", "#596a80")):
            ax.plot(epoch, 100 * values, label=name, color=color, lw=1.6)
        ax.axvline(chosen, color="#596a80", ls=":", lw=1)
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set(xlabel="Epoch", ylabel=label, ylim=(0, None), xlim=(1, 32))
        ax.legend(frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.06, bottom=0.23, right=0.98, top=0.88, wspace=0.31)
    fig.text(
        0.06,
        0.03,
        f"3,600 held-out views from five training maps. Dotted line marks the selected epoch ({int(chosen)}).",
        fontsize=9,
    )
    save(fig, root / "training")


if __name__ == "__main__":
    plot_training(Path("results/lane"))
