"""Success, collision rate, and matched inference timing from the audited tables."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.plot_ablation import INK, GREY, TEAL, ORANGE, save, table


def plot(folder):
    rows = table(folder / "summary.csv", lambda r: r["arm"])
    labels = [
        "A   Baseline",
        "B   Geometry",
        "C   World model",
        "D   Joint",
        "E   Joint + MPPI",
        "B+   Geometry",
        "D+   Joint",
        "E+   Joint + MPPI",
    ]
    order = ["A", "B", "C", "D", "E", "B+", "D+", "E+"]
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 6.0))
    fig.subplots_adjust(left=0.18, right=0.967, bottom=0.22, top=0.76, wspace=0.25)
    fig.text(
        0.034,
        0.91,
        "Geometry supervision, world-model training and online planning",
        color=INK,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.034,
        0.843,
        "Top rows use direct control. Lower rows add pure pursuit driven by the same encoder’s geometry head.",
        color=GREY,
        fontsize=10,
    )
    y = [0, 1, 2, 3, 4, 5.6, 6.6, 7.6]
    for i, (ax, field, title, color) in enumerate(
        zip(
            axes,
            ["success_pct", "collision_pct", "model_p50_ms"],
            ["Pass rate (%)", "Collision rate (%)", "Inference (ms, log scale)"],
            [TEAL, ORANGE, INK],
        )
    ):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK, labelsize=9)
        ax.set(yticks=y, yticklabels=labels if i == 0 else [], ylim=(8.15, -0.55))
        ax.set_title(title, loc="left", fontsize=11, color=INK, weight="bold", pad=10)
        ax.axhline(4.8, color="#c8d6dd", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e6ecef")
        if i < 2:
            ax.set(xticks=[0, 25, 50, 75, 100], xlim=(0, 101))
        else:
            ax.set_xscale("log")
            ax.set(xlim=(0.8, 700), xticks=[1, 10, 100], xticklabels=["1", "10", "100"])
            ax.minorticks_off()
            ax.axvline(1000 / 15, color=ORANGE, ls="--", lw=1.1, zorder=1)
        for k, pos in zip(order, y):
            val = float(rows[k][field])
            if i < 2:
                ax.barh(pos, val, height=0.50, color=color)
                ax.text(val + 2, pos, f"{val:.1f}", va="center", color=INK, fontsize=9)
            else:
                p95 = float(rows[k]["model_p95_ms"])
                ax.plot([val, p95], [pos, pos], lw=2, color=GREY)
                ax.plot(val, pos, "o", color=color, ms=6)
                ax.plot(p95, pos, "|", color=color, ms=7)
                ax.text(
                    1.19 * p95,
                    pos,
                    f"{val:.3f}" if val < 10 else f"{val:.1f}",
                    va="center",
                    color=INK,
                    fontsize=9,
                )
    fig.text(
        0.034,
        0.094,
        "Each row uses three training seeds and 54 paired starts. D and E use identical weights, as do D+ and E+.",
        fontsize=9,
        color=GREY,
    )
    fig.text(
        0.034,
        0.046,
        "Timing shows median (dot) to p95 (tick) on one CPU thread. The dashed line marks 66.7 ms at 15 Hz. Image capture and rules excluded.",
        fontsize=9,
        color=GREY,
    )
    save(fig, folder / "comparison")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path, default=Path("results/joint"))
    plot(p.parse_args().folder)
