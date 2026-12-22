"""Show paired pass counts, STOP completions and safety events on both cohorts."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.plot_ablation import INK, GREY, TEAL, ORANGE, table, save, style
from scripts.report_obstag import MAPS


def plot(folder):
    maps = table(folder / "by_map.csv", lambda r: (r["split"], r["map"], r["arm"]))
    overall = table(folder / "summary.csv", lambda r: (r["split"], r["arm"]))
    stops = ("known", "route") in overall
    arms = ("both", "route") if stops else ("base", "both")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.6))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.692, bottom=0.22, wspace=0.31)
    fig.text(
        0.037,
        0.912,
        (
            "B+ with lane-specific STOP decisions and earlier braking"
            if stops
            else "B+ with peripheral STOP detection and a junction turn guard"
        ),
        size=16,
        color=INK,
        weight="bold",
    )
    fig.text(0.037, 0.837, "Passed episodes by map", size=10, color=INK)
    fig.text(
        0.245,
        0.837,
        "●  Previous B+" if stops else "●  Original B+",
        size=10,
        color=GREY,
    )
    fig.text(0.38, 0.837, "●  Updated B+", size=10, color=TEAL)
    fig.text(
        0.535,
        0.837,
        "Same three training seeds and static layouts",
        size=10,
        color=GREY,
    )
    for index, (ax, split, title, n) in enumerate(
        zip(
            axes,
            ("known", "fresh") if stops else ("original", "additional"),
            (
                ("Known starts", "Fresh starts")
                if stops
                else ("Original starts", "Additional starts")
            ),
            (45, 9) if stops else (27, 18),
        )
    ):
        style(ax)
        base, new = [overall[split, a] for a in arms]
        ax.set_title(
            f"{title}     {base['ok']} → {new['ok']} of {new['n']}",
            color=INK,
            loc="left",
            weight="bold",
            pad=16,
            fontsize=12,
        )
        margin = 0.20 * n if stops else 4.5
        ax.set(
            xlim=(-1, n + margin),
            ylim=(5.5, -0.5),
            xticks=[0, n // 3, 2 * n // 3, n],
            yticks=range(6),
            yticklabels=MAPS if not index else [],
        )
        for j, m in enumerate(MAPS):
            b, u = [int(maps[split, m, a]["ok"]) for a in arms]
            ax.plot([b, u], [j, j], lw=3, color="#b8cbd3", zorder=1)
            ax.scatter(b, j, s=81, color=GREY, zorder=2)
            ax.scatter(
                u,
                j,
                s=43,
                color=TEAL if u >= b else ORANGE,
                edgecolor="white",
                linewidth=1,
                zorder=3,
            )
            ax.text(
                n + margin * 0.26,
                j,
                f"{u-b:+}" if b != u else "0",
                va="center",
                color=TEAL if u > b else ORANGE if b > u else GREY,
                weight="bold",
            )
        ax.text(
            0,
            -0.238,
            (
                f"Pending   {base['pending']} → {new['pending']}     Red violations   {base['sv']} → {new['sv']}     Collisions   {base['coll']} → {new['coll']}"
                if stops
                else f"STOP completed   {base['tag_ok']} → {new['tag_ok']}     Collisions   {base['coll']} → {new['coll']}     Off-road   {base['off']} → {new['off']}"
            ),
            transform=ax.transAxes,
            color=INK,
            fontsize=9,
        )
    fig.text(
        0.037,
        0.031,
        "Dots overlap when counts match. Orange indicates a drop in passes. All counts refer to episodes, including repeated starts across training seeds.",
        color=GREY,
        fontsize=8.7,
    )
    save(fig, folder / "comparison")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path, default=Path("results/bplus"))
    plot(p.parse_args().folder)
