"""Plot frozen representations and paired sign interventions."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.plot_ablation import INK, GREY, TEAL, save, table


def grouped(root, file):
    return table(root / (file + ".csv"), lambda r: r["arm"])


def plot_frozen(root):
    d = grouped(root, "probes")
    closed = grouped(root, "frozen_summary")
    order = ["random", "bc", "free", "wm"]
    labels = ["Random", "BC", "No WM", "With WM"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.1))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.67, bottom=0.22, wspace=0.07)
    fig.text(
        0.028,
        0.89,
        "What can a fresh actor read from a frozen encoder?",
        color=INK,
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.028,
        0.8,
        "Same actor initialization and training data within each seed. Lower error is better in the first three panels.",
        color=GREY,
        fontsize=10,
    )
    for i, (ax, key, title) in enumerate(
        zip(
            axes,
            ["steer", "lateral_cm", "gap_cm", "ok"],
            ["Steering MAE", "Lateral MAE (cm)", "Gap MAE (cm)", "Passes / 162"],
        )
    ):
        y = list(range(4))
        vals = [float((d if i < 3 else closed)[k][key]) for k in order]
        ax.barh(y, vals, color=["#a8b7c8", "#7893b0", "#275070", TEAL], height=0.56)
        ax.set(
            yticks=y,
            yticklabels=labels if i == 0 else [],
            xticks=[],
            xlim=(0, max(vals) * 1.48),
            ylim=(3.55, -0.55),
        )
        ax.set_title(title, fontsize=11, color=INK, weight="bold", loc="left")
        ax.tick_params(length=0, colors=INK)
        ax.spines[:].set_visible(False)
        for j, v in enumerate(vals):
            text = f"{v:.4f}" if i == 0 else (str(int(v)) if i == 3 else f"{v:.2f}")
            ax.text(v + 0.04 * max(vals), j, text, va="center", color=INK, fontsize=10)
    fig.text(
        0.028,
        0.11,
        "WM = world-model training. Probes use 6,000 new transitions. Closed-loop tests exclude LanePreview and MPPI.",
        color=GREY,
        fontsize=9,
    )
    fig.text(
        0.028,
        0.05,
        "The 162 runs per group reuse the same 54 starts for three training seeds. Gap targets use a 2 m cap.",
        color=GREY,
        fontsize=9,
    )
    save(fig, root / "frozen")


def plot_sign(root):
    a = grouped(root, "sign_summary")
    b = grouped(root, "held_summary")
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.25), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.subplots_adjust(top=0.68, bottom=0.24, left=0.176, right=0.98, wspace=0.46)
    fig.text(
        0.032,
        0.88,
        "Do more STOP detections lead to more passes?",
        color=INK,
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.032,
        0.79,
        "Episode counts under the same stopping rule (0.95 m trigger, 30 consecutive zero commands).",
        color=GREY,
        fontsize=10,
    )
    names = {
        "baseline": "Original",
        "calibrated": "Calibrated",
        "recover": "+ Crop retry",
        "wide": "+ Wide view",
    }
    for ax, rows, title in zip(
        axes, [a, b], ["Original 54 starts", "36 additional starts"]
    ):
        n = int(rows["baseline"]["n"])
        ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold")
        ax.set(
            yticks=list(range(len(rows))),
            yticklabels=[
                names[k] if rows is a or k == "baseline" else "Full stack" for k in rows
            ],
            xticks=[],
            ylim=(len(rows) - 0.5, -0.5),
            xlim=(0, 1.15 * n),
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=7)
        for j, r in enumerate(rows.values()):
            for k, offset, color in [("tag_ok", -0.16, "#92a7bd"), ("ok", 0.16, TEAL)]:
                val = int(r[k])
                ax.barh(
                    j + offset,
                    val,
                    color=color,
                    height=0.27,
                    label=(
                        ("Completed a STOP" if k == "tag_ok" else "Passed all criteria")
                        if j == 0
                        else None
                    ),
                )
                ax.text(
                    val + 0.025 * n,
                    j + offset,
                    str(val),
                    color=INK,
                    va="center",
                    fontsize=9,
                )
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(-0.46, -0.04),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.032,
        0.045,
        "The full stack adds a separate 120° RGB render for STOP detection. Driving still uses the original 75° view.",
        color=GREY,
        fontsize=9,
    )
    save(fig, root / "sign")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("results/probes"))
    args = p.parse_args()
    plot_frozen(args.root)
    plot_sign(args.root)
