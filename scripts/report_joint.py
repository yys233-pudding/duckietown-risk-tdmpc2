"""Audit the matched training, timing and ObsTag runs. Recompute from portable CSVs."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from scripts.eval_joint import ARMS, source, fingerprint, PACKETS
from scripts.train_joint import GROUPS, SEEDS, UPDATES, config
from scripts.report_ablation import STARTS, MAPS, FIELDS, write_csv, read_rows
from scripts.report_probes import validate_score
from scripts.benchmark_metrics import passes


def checks(folder):
    hashes = {}
    training = []
    for seed in SEEDS:
        shared = set()
        for g in GROUPS:
            k = source(g, seed)
            info = json.loads((folder / f"{k}.json").read_text())
            path = folder / f"{k}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            hashes[k] = fingerprint(path)
            if (
                (
                    info["key"],
                    info["group"],
                    info["seed"],
                    info["sha256"],
                    info["updates"],
                    info["config"],
                )
                != (k, g, seed, hashes[k], UPDATES, config())
                or state["key"] != k
                or state["steps"] != UPDATES
            ):
                raise ValueError(f"{k} checkpoint")
            shared.add(
                json.dumps(
                    [info[v] for v in ("data", "initial", "schedule", "updates")],
                    sort_keys=True,
                )
            )
            if info["log"][-1]["step"] != UPDATES:
                raise ValueError(f"{k} incomplete")
            for loss, enabled in (
                ("geometry", "BD"),
                ("future", "D"),
                ("hazard", "CD"),
                ("transition", "CD"),
                ("reward", "CD"),
            ):
                if any((row[loss] > 0) != (g in enabled) for row in info["log"]):
                    raise ValueError(f"Bad switch {k} {loss}")
            if ("aux_head" in state["model"]) != (g in "BD") or (
                "dynamics_ensemble" in state["model"]
            ) != (g == "D"):
                raise ValueError(k)
            if any(
                not torch.isfinite(p).all()
                for module in state["model"].values()
                for p in module.values()
            ):
                raise ValueError(f"{k} nonfinite")
            training.append(
                dict(
                    group=g,
                    seed=seed,
                    steps=UPDATES,
                    seconds=info["log"][-1]["seconds"],
                    **{
                        m: info["val"].get(m)
                        for m in ["v", "w", "d", "phi", "y19", "y31", "ego_error"]
                    },
                )
            )
        if len(shared) != 1:
            raise ValueError(f"Unpaired seed {seed}")
    return hashes, training


def export(root, folder, hashes):
    records = []
    cfg = config()
    for arm in ARMS:
        for seed in SEEDS:
            src = source(arm, seed)
            for name in MAPS:
                for packet in PACKETS:
                    path = root / f"{arm}_{seed}" / f"{name}_{packet}.json"
                    d = json.loads(path.read_text())
                    opts = dict(
                        arm=arm,
                        source=src,
                        training_seed=seed,
                        config=cfg,
                        map_name=name,
                        packet=packet,
                        n_eps=3,
                        protocol="ObsTag-v2",
                        mode="mppi" if arm.startswith("E") else "policy",
                        camera="calibrated75",
                        shared_head=arm.endswith("+"),
                        checkpoint_sha256=hashes[src],
                        preview_sha256=None,
                        turn_brake=True,
                        shared_red=True,
                    )
                    if any(d[k] != v for k, v in opts.items()) or [
                        r["seed"] for r in d["episodes"]
                    ] != [packet + i * 41 for i in range(3)]:
                        raise ValueError(path)
                    for e in d["episodes"]:
                        records.append(
                            dict(
                                arm=arm,
                                training_seed=seed,
                                map=name,
                                seed=e["seed"],
                                checkpoint=hashes[src],
                                **{
                                    f: json.dumps(
                                        e[f], separators=(",", ":"), allow_nan=False
                                    )
                                    for f in FIELDS
                                },
                            )
                        )
    write_csv(folder / "episodes.csv", records)


def episodes(folder, hashes):
    ref = read_rows(Path("results/ablation/episodes.csv"))
    data = {}
    with (folder / "episodes.csv").open() as f:
        for row in csv.DictReader(f):
            a, s, m, i = (
                row["arm"],
                int(row["training_seed"]),
                row["map"],
                int(row["seed"]),
            )
            key = (a, s, m, i)
            r = {k: json.loads(row[k]) for k in FIELDS}
            if (
                key in data
                or hashes[source(a, s)] != row["checkpoint"]
                or ref["policy+", m, i]["start_pose"] != r["start_pose"]
            ):
                raise ValueError(f"Mismatch {key}")
            validate_score(m, r)
            data[key] = r
    if set(data) != {(a, s, m, i) for a in ARMS for s in SEEDS for m, i in STARTS}:
        raise ValueError("Missing or unexpected runs")
    return data


def aggregate(arm, rs):
    meters = sum(r["dist_m"] for r in rs)
    counts = {
        k: sum(int(r[k]) for r in rs)
        for k in ("ok", "coll", "off", "wrong_way", "sv", "pending")
    }
    n = len(rs)
    return dict(
        arm=arm,
        n=n,
        **counts,
        success_pct=round(100 * counts["ok"] / n, 2),
        collision_pct=round(100 * counts["coll"] / n, 2),
        coll_or_off=sum(bool(r["coll"] or r["off"]) for r in rs),
        mean_m=round(meters / n, 3),
        coll_per100m=round(100 * counts["coll"] / meters, 3) if meters else None,
        tag_ok=sum(r["tag_stops2s"] > 0 for r in rs),
        parallel_control_ms=round(np.median([r["control_ms_median"] for r in rs]), 3),
    )


def tag_only_misses(data):
    """List episodes meeting every condition except STOP, with detection counts."""
    records = []
    for (arm, seed, m, start), r in data.items():
        if not r["tag_stops2s"] and passes(
            3 if m in MAPS[4:] else 2,
            r["laps_raw"],
            r["coll"],
            r["off"],
            r["sv"],
            r["red_stops2s"],
            1,
            r["ot"],
            r["pending"],
        ):
            records.append(
                dict(
                    arm=arm,
                    training_seed=seed,
                    map=m,
                    seed=start,
                    stop_seen_frames=r["stop_seen_frames"],
                )
            )
    return records


def paired(data, terms):
    # Combine paired differences before resampling. Replica seeds stay together.
    d = np.array(
        [
            [
                [
                    sum(coef * data[a, s, m, i][field] for a, coef in terms.items())
                    for m, i in STARTS
                ]
                for s in SEEDS
            ]
            for field in ("ok", "coll", "off", "dist_m")
        ],
        float,
    )
    mean = d.mean(1).reshape(len(d), len(MAPS), -1)
    rng = np.random.default_rng(116)
    idx = rng.integers(0, mean.shape[2], size=(10000, len(MAPS), mean.shape[2]))
    means = mean[:, np.arange(len(MAPS))[None, :, None], idx].mean((2, 3))
    row = {}
    if len(terms) == 2:
        row.update(wins=int((d[0] > 0).sum()), losses=int((d[0] < 0).sum()))
    else:
        row.update(wins=None, losses=None)
    for i, field in enumerate(("success_pp", "collision_pp", "off_pp", "dist_m")):
        scale = 100 if i < 3 else 1
        lo, hi = np.percentile(means[i] * scale, [2.5, 97.5])
        row.update(
            {
                field: round(d[i].mean() * scale, 3),
                field + "_lo": round(lo, 3),
                field + "_hi": round(hi, 3),
            }
        )
    return row


def timings(folder, hashes):
    meta = json.loads((folder / "latency.json").read_text())
    if (
        meta["threads"] != 1
        or meta["inputs_sha256"] != fingerprint(folder / "inputs.npz")
        or meta["csv_sha256"] != fingerprint(folder / "latency.csv")
    ):
        raise ValueError("Timing provenance")
    with np.load(folder / "inputs.npz") as inputs:
        n = len(inputs["images"])
        if (
            inputs["images"].shape != (150, 12, 64, 64)
            or inputs["vecs"].shape != (150, 4)
            or inputs["episode"].shape != (150,)
            or not np.array_equal(
                np.unique(inputs["episode"], return_counts=True)[1], np.full(15, 10)
            )
        ):
            raise ValueError("Timing set")
    data = {}
    with (folder / "latency.csv").open() as file:
        for r in csv.DictReader(file):
            k = (r["arm"], int(r["training_seed"]), int(r["frame"]))
            t = float(r["model_ms"])
            if (
                k in data
                or hashes[source(*k[:2])] != r["checkpoint"]
                or not (np.isfinite(t) and t > 0)
            ):
                raise ValueError(k)
            data[k] = t
    if set(data) != {(a, s, i) for a in ARMS for s in SEEDS for i in range(n)}:
        raise ValueError("Timing coverage")

    def stats(x):
        return dict(
            model_p50_ms=round(np.median(x), 3),
            model_p95_ms=round(np.percentile(x, 95), 3),
            over_budget_pct=round(np.mean(np.array(x) > 1000 / 15) * 100, 2),
        )

    return {a: stats([v for k, v in data.items() if k[0] == a]) for a in ARMS}


def report(folder, weights, root=None, skip_timing=False):
    hashes, training = checks(weights)
    write_csv(folder / "training.csv", training)
    if root:
        export(root, folder, hashes)
    data = episodes(folder, hashes)
    with (folder / "tag_only_misses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["arm", "training_seed", "map", "seed", "stop_seen_frames"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(tag_only_misses(data))
    times = {} if skip_timing else timings(folder, hashes)
    summary = []
    maps = []
    byseed = []
    for a in ARMS:
        summary.append(
            dict(
                **aggregate(a, [r for k, r in data.items() if k[0] == a]),
                **times.get(a, {}),
            )
        )
        for m in MAPS:
            maps.append(
                dict(
                    map=m,
                    **aggregate(
                        a, [r for k, r in data.items() if k[0] == a and k[2] == m]
                    ),
                )
            )
        for s in SEEDS:
            byseed.append(
                dict(
                    training_seed=s, **aggregate(a, [data[(a, s, *t)] for t in STARTS])
                )
            )
    for name, rows in [("summary", summary), ("by_map", maps), ("by_seed", byseed)]:
        write_csv(folder / f"{name}.csv", rows)
    pairs = [
        ("A", "B"),
        ("A", "C"),
        ("A", "D"),
        ("B", "D"),
        ("C", "D"),
        ("D", "E"),
        ("B", "B+"),
        ("D", "D+"),
        ("E", "E+"),
        ("B+", "D+"),
        ("D+", "E+"),
    ]
    differences = [
        dict(effect=f"{a} to {b}", **paired(data, {a: -1, b: 1})) for a, b in pairs
    ]
    differences.append(
        dict(
            effect="interaction (D-B)-(C-A)",
            **paired(data, {"D": 1, "B": -1, "C": -1, "A": 1}),
        )
    )
    write_csv(folder / "contrasts.csv", differences)
    print(len(data), "verified episodes on", len(STARTS), "matched starts")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("results/joint"))
    p.add_argument("--weights", type=Path, default=Path("weights/joint"))
    p.add_argument("--source", type=Path)
    p.add_argument("--skip-timing", action="store_true")
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    report(args.folder, args.weights, args.source, args.skip_timing)
