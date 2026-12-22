"""Last 16 commands for representative old-controller failures."""

from pathlib import Path
import numpy as np
from scripts.plot_paired import plt, save
from scripts.report_obstag import read


def plot(root):
    _, rows = read(root / "baseline")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3))
    for ax, (key, title) in zip(
        axes.flat,
        [
            (("policy", "Caltech_loop01", 742), "Late correction during a pass"),
            (("policy", "small_loop", 701), "Heading reference jump"),
            (("mppi", "4way", 701), "Lateral reference jump"),
            (("policy", "Montreal_loop", 742), "Turn restriction near the curb"),
        ],
    ):
        ep = rows[key]
        t = ep["tail"]
        x = np.arange(-len(t), 1)
        if key[1] == "Montreal_loop":
            for k, label, color in [
                ("raw_w", "Policy", "#596a80"),
                ("w_exec", "Executed", "#bc5428"),
            ]:
                ax.plot(x[:-1], [step[k] for step in t], ".-", label=label, color=color)
            ax.set_ylabel("Steering command")
            ax.legend(frameon=False, fontsize=8)
        else:
            lateral = key[1] == "4way"
            field = "d" if lateral else "phi"
            values = [step[field] for step in t] + [ep["end_" + field]]
            limit = 0.13 if lateral else 1.2 * np.sign(values[-1])
            ax.axhline(limit, color="#bc5428", lw=1, ls="--")
            ax.plot(x, values, ".-", color="#00776e")
            ax.scatter(0, values[-1], color="#bc5428", zorder=4)
            ax.set_ylabel("Lateral error (m)" if lateral else "Heading error (rad)")
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=23)
        ax.text(
            0,
            1.04,
            f"{key[0].upper()}   /   {key[1]}   /   {key[2]}",
            transform=ax.transAxes,
            fontsize=8,
            ha="left",
            va="bottom",
            color="#596a80",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_xticks([-16, -12, -8, -4, 0])
        ax.set_xlim(-16.5, 0.5)
    fig.subplots_adjust(
        left=0.095, right=0.98, bottom=0.15, top=0.89, wspace=0.27, hspace=0.6
    )
    fig.text(
        0.095,
        0.035,
        "Frames relative to termination. Dashed lines mark thresholds. Heading and offset are relative to the selected lane.",
        fontsize=9,
    )
    save(fig, root / "failure_examples")


if __name__ == "__main__":
    plot(Path("results/lane"))
