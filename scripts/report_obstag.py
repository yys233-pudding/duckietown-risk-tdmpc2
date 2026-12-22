"""Recompute counts directly from episode rows. Keep historical and v2 data separate."""
import argparse
import csv
import json
from pathlib import Path

from scripts.benchmark_metrics import passes

MAPS = ["Montreal_loop", "ETH_large_loop", "small_loop", "Caltech_loop01", "udem1_empty", "4way"]
METRICS = ("ok", "coll", "off", "sv")


def read(folder):
    rows = {}
    hashes = set()
    for path in sorted(folder.glob("*_report.json")):
        for case in json.loads(path.read_text()):
            name, mode = case["map_name"], case["mode"]
            protocol = case.get("protocol", "legacy")
            hashes.add((protocol, case.get("checkpoint_sha256"), case.get("preview_sha256"), case.get("turn_brake", False)))
            assert case["n_eps"] == len(case["episodes"]) > 0
            for ep in case["episodes"]:
                k = (mode, name, ep.get("seed", ep["ep"]))
                if k in rows:
                    raise ValueError(f"Duplicate episode {k}")
                if protocol == "ObsTag-v2":
                    ok = passes(3 if name in MAPS[4:] else 2, ep["laps_raw"], ep["coll"],
                                ep["off"], ep["sv"], ep["red_stops2s"], ep["tag_stops2s"],
                                ep["ot"], ep["pending"])
                    assert ok == ep["ok"] and bool(ep["violation_steps"]) == bool(ep["sv"]), k
                rows[k] = ep
    if len(hashes) != 1:
        raise ValueError(f"Missing or mixed runs in {folder}")
    return hashes.pop()[0], rows


def summarize(folder):
    protocol, rows = read(folder)
    table = []
    for mode in ("policy", "mppi"):
        for name in MAPS:
            eps = [r for (m, n, _), r in rows.items() if m == mode and n == name]
            if not eps:
                raise ValueError(f"Missing {mode} {name}")
            table.append([mode, name, len(eps), *[sum(e[k] for e in eps) for k in METRICS],
                          round(sum(e["dist_m"] for e in eps) / len(eps), 2)])
        print(folder, mode, "n, pass, collision, off, red",
              [sum(r[i] for r in table if r[0] == mode) for i in range(2, 7)])
    with (folder / "summary.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["mode", "map", "n", *METRICS, "mean_distance_m"])
        writer.writerows(table)
    return protocol, rows, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    protocol, rows, table = summarize(args.folder)
    if args.baseline:
        other, base, _ = summarize(args.baseline)
        if protocol != other or protocol != "ObsTag-v2" or rows.keys() != base.keys():
            raise ValueError("Incompatible runs")
        for key in rows:
            if rows[key]["start_pose"] != base[key]["start_pose"]:
                raise ValueError(f"Different spawn {key}")
        print("Matched starting poses:", len(rows))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
        for ax, mode in zip(axes, ("policy", "mppi")):
            data = [r for r in table if r[0] == mode]
            values = np.array([r[3:7] for r in data])
            n = np.array([r[2] for r in data])
            ax.imshow(values / n[:, None], cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for (i, j), val in np.ndenumerate(values):
                ax.text(j, i, f"{val}/{n[i]}", color="white" if val/n[i] > .55 else "#12314b",
                        ha="center", va="center")
            ax.set_xticks(range(4), ["Pass", "Collision", "Off-road¹", "Red flag"])
            ax.set_yticks(range(6), MAPS)
            ax.tick_params(length=0, pad=6)
            ax.set_title(mode.upper(), weight="bold")
        label = "v8.2" if protocol == "legacy" else args.folder.name
        fig.suptitle(f"{label}   /   {protocol}    •    Episodes by outcome", weight="bold")
        fig.supxlabel("¹ Includes wrong-way terminations. Failure categories can overlap.", fontsize=9)
        for ext in ["pdf", "png"]:
            fig.savefig(args.folder / f"outcomes.{ext}", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    main()
