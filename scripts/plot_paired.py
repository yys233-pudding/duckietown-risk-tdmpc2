"""Plot the complete paired ObsTag-v2 comparison and recorded training losses."""
import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.report_obstag import MAPS, METRICS, read


def plot_pair(root, labels=("v8.2", "Retrained")):
    data = [read(root / arm) for arm in ("baseline", "candidate")]
    plot_rows(root, data, labels)


def plot_rows(root, data, labels):
    (_, base), (_, trial) = data
    keys = sorted(base)
    if base.keys() != trial.keys() or any(proto != "ObsTag-v2" for proto, _ in data):
        raise ValueError("Mismatched paired reports")
    seeds = {seed for _, _, seed in keys}
    if set(keys) != {(m, n, s) for m in ("mppi", "policy") for n in MAPS for s in seeds}:
        raise ValueError("Incomplete map by mode by seed design")
    with (root / "pairs.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        fields = (*METRICS, "dist_m", "ot", "red_stops2s", "tag_stops2s")
        writer.writerow(["mode", "map", "seed"] + [f"{arm}_{f}" for arm in ("base", "new") for f in fields])
        for k in keys:
            if base[k]["start_pose"] != trial[k]["start_pose"]:
                raise ValueError(f"Unmatched pose {k}")
            writer.writerow([*k] + [run[k][f] for run in (base, trial) for f in fields])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    colors = ("#596a80", "#00776e")
    for ax, mode in zip(axes, ("policy", "mppi")):
        subset = [k for k in keys if k[0] == mode]
        x = np.arange(len(METRICS))
        for i, (run, name) in enumerate(((base, labels[0]), (trial, labels[1]))):
            values = [sum(run[k][field] for k in subset) for field in METRICS]
            bars = ax.bar(x + (i - .5) * .38, values, width=.35, label=name, color=colors[i])
            ax.bar_label(bars, padding=3, fontsize=10)
        ax.set_title(f"{mode.upper()}   /   {len(subset)} paired episodes", loc="left", fontweight="bold")
        ax.set_xticks(x, ["Pass", "Collision", "Off-road or\nwrong way", "Red-line\nflag"])
        ax.set_ylim(0, len(subset) * 1.12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Episodes")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.07, right=.985, bottom=.22, top=.78, wspace=.12)
    fig.text(.07, .035, "Six simulated maps. Counts include all starts. A single episode can trigger multiple failure flags.", fontsize=9)
    save(fig, root / "comparison")


def save(fig, path):
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=220)
    plt.close(fig)


def plot_training(root):
    path = root / "training.txt"
    if not path.exists():
        path = root / "pipeline.log"
    series = []
    for line in path.read_text().splitlines():
        if not re.search(r"\[(PRETRAIN|ONLINE|POLISH)\s", line):
            continue
        if "[PRETRAIN" in line:
            step = int(line.split()[1].split("/")[0])
        elif "[ONLINE" in line:
            step = 1600 + int(re.search(r"upd=(\d+)", line)[1])
        else:
            step = 3600 + int(line.split()[1].split("/")[0])
        series.append([step, *[float(re.search(r"\b" + key + r"=([0-9.]+)", line)[1]) for key in ("wm", "cost")]])
    if not series or series[-1][0] != 4400:
        raise ValueError("Expected complete 4400-update schedule")
    x, wm, cost = np.array(series).T
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for ax, y, label in zip(axes, (wm, cost), ("World model loss", "Cost head loss")):
        ax.axvspan(1600, 3600, color="#e2ecf6")
        ax.plot(x, y, ".-", lw=1.2, color="#00776e")
        ax.set_ylabel(label)
        ax.set_xlim(0, 4400)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    for center, title in ((800, "Offline"), (2600, "Online MPPI"), (4000, "Frozen encoder")):
        axes[0].text(center, 1.06, title, transform=axes[0].get_xaxis_transform(), ha="center", weight="bold")
    axes[1].set_xlabel("Gradient updates since v8.1")
    fig.subplots_adjust(bottom=.18, top=.9)
    fig.text(.125, .035, "Logged mini-batches only. Lines connect sampled updates. Losses do not measure driving safety.", fontsize=9)
    save(fig, root / "training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, default=Path("results/full"), nargs="?")
    folder = parser.parse_args().root
    plot_pair(folder)
    plot_training(folder)
