"""Generate figures from checked paired ablation tables."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK = "#142e45"
GREY = "#61758a"
TEAL = "#007966"
ORANGE = "#b45728"


def table(path, key):
    with path.open() as f:
        return {key(row): row for row in csv.DictReader(f)}


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=INK)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)


def save(fig, path):
    for suffix in ["png", "pdf"]:
        fig.savefig(path.with_suffix("." + suffix), dpi=185, facecolor="white")
    plt.close(fig)


def plot(root):
    data = table(root / "summary.csv", lambda r: r["arm"])
    effects = table(root / "contrasts.csv", lambda r: (r["before"], r["after"]))
    labels = [
        "Policy",
        "MPPI",
        "Behavior cloning",
        "SAC on fixed replay",
        "Matched actor, no WM",
        "Matched actor, WM",
    ]
    keys = ["policy", "mppi", "bc", "sac", "free", "wm"]
    y = [6.5, 5.5, 3.8, 2.8, 1.8, 0.8]
    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    fig.subplots_adjust(left=0.245, right=0.934, top=0.76, bottom=0.22)
    style(ax)
    ax.set(
        xlim=(-2, 100),
        ylim=(0, 7.2),
        yticks=y,
        yticklabels=labels,
        xticks=range(0, 101, 20),
    )
    ax.set_xlabel("Episodes passed (%)", color=INK)
    ref = float(data["pursuit"]["pass_pct"])
    ax.axvline(ref, color=ORANGE, ls="--", lw=1.3)
    ax.axhline(4.65, color="#cdd9dc", lw=1)
    for position, key in zip(y, keys):
        start, end = [float(data[k]["pass_pct"]) for k in (key, key + "+")]
        ax.plot([start, end], [position] * 2, lw=2.6, color="#c8dadc")
        for val, color, align, delta in [
            (start, GREY, "right", -1.6),
            (end, TEAL, "left", 1.6),
        ]:
            if val < 6:
                delta = 1.9
                align = "left"
            ax.plot(val, position, "o", color=color, ms=8)
            ax.text(
                val + delta,
                position,
                f"{val:.1f}",
                color=color,
                weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7),
                ha=align,
                va="center",
            )
    fig.text(
        0.04,
        0.925,
        "What changes when lane preview is enabled?",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    legend = [
        Line2D([], [], color=c, marker="o", ls="", label=l)
        for c, l in [(GREY, "Without preview"), (TEAL, "With preview")]
    ]
    legend.append(
        Line2D(
            [],
            [],
            color=ORANGE,
            ls="--",
            label=f"Preview + pure pursuit only ({ref:.1f}%)",
        )
    )
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.893),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.04,
        0.065,
        "Top two rows use v9.0 weights (54 starts). Lower four use the same fixed replay (3 training seeds × 54 starts).",
        fontsize=9,
        color=GREY,
    )
    fig.text(
        0.04,
        0.03,
        "WM = world model. Red-line braking and traffic-sign rules are shared by every controller.",
        fontsize=9,
        color=GREY,
    )
    save(fig, root / "preview")
    comparisons = [
        ("free", "wm", "Train with WM"),
        ("free+", "wm+", "Train with WM + preview¹"),
        ("policy", "mppi", "Plan with MPPI"),
        ("policy+", "mppi+", "Plan with MPPI + preview¹"),
        ("pursuit", "policy+", "Add v9.0 Policy to pursuit"),
        ("pursuit", "mppi+", "Add v9.0 MPPI to pursuit"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    fig.subplots_adjust(left=0.29, right=0.81, top=0.8, bottom=0.22)
    style(ax)
    ax.set_yticks(range(6), [c[2] for c in comparisons])
    ax.set_ylim(5.65, -0.65)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Change in pass rate (percentage points)", color=INK)
    for i, (before, after, _) in enumerate(comparisons):
        r = effects[before, after]
        d, lo, hi = [float(r[k]) for k in ("delta_pp", "lo", "hi")]
        color = TEAL if d >= 0 else ORANGE
        ax.plot([lo, hi], [i, i], color=color, lw=2)
        ax.plot(d, i, "o", color=color, ms=7)
        ax.text(
            1.03,
            i,
            f"{d:+.1f}  [{lo:+.1f}, {hi:+.1f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            fontsize=9,
        )
    fig.text(
        0.04,
        0.92,
        "Paired changes on the same starts",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.85,
        "Each row changes one component. Intervals describe variation across starts on these six maps.",
        color=GREY,
    )
    fig.text(
        0.04,
        0.064,
        "¹ Preview enabled in both arms. WM rows pair three training seeds. MPPI rows use the released v9.0 checkpoint.",
        fontsize=9,
        color=GREY,
    )
    fig.text(
        0.04,
        0.028,
        "95% bootstrap intervals resample paired starts within maps, keeping training replicas together.",
        fontsize=9,
        color=GREY,
    )
    save(fig, root / "effects")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=Path("results/ablation"))
    plot(p.parse_args().folder)
