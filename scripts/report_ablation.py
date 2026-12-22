"""Audit matched ObsTag-v2 runs, export portable rows, and recompute contrasts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from scripts.ablation_eval import RELEASED, LEARNERS, SEEDS, settings
from scripts.train_ablation import SEEDS as TRAIN_SEEDS
from scripts.report_obstag import MAPS, read
from scripts.benchmark_metrics import passes

STARTS = tuple(
    (name, start + 41 * i) for name in MAPS for start in SEEDS for i in range(3)
)
SCRATCH = tuple(
    f"{method}_{seed}{suffix}"
    for method in LEARNERS
    for seed in TRAIN_SEEDS
    for suffix in ("", "+")
)
ARMS = RELEASED + SCRATCH
OUTCOMES = (
    "ok",
    "coll",
    "off",
    "sv",
    "wrong_way",
    "boundary",
    "invalid_pose",
    "pending",
)
FIELDS = (
    "start_pose",
    "steps",
    "laps_raw",
    "dist_m",
    "ot",
    "red_stops2s",
    "tag_stops2s",
    *OUTCOMES,
    "violation_steps",
    "signs_seen",
    "min_obs_m",
    "mean_abs_delta_w",
    "mean_abs_correction_w",
    "stop_seen_frames",
    "control_ms_median",
    "control_ms_p95",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archived():
    rows = {}
    for folder in ("results/lane/pooled/rerun", "results/lane/final/candidate"):
        protocol, part = read(Path(folder))
        if protocol != "ObsTag-v2" or set(rows) & set(part):
            raise ValueError("Invalid reference episodes")
        rows.update(part)
    return rows


def export(source, weights, output):
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    manifest = {}
    for seed in TRAIN_SEEDS:
        checks = set()
        for method in LEARNERS:
            arm = f"{method}_{seed}"
            info = json.loads((weights / f"{arm}.json").read_text())
            if (info["seed"], info["arm"], info["sha256"]) != (
                seed,
                method,
                sha(weights / f"{arm}.pt"),
            ):
                raise ValueError(f"Checkpoint mismatch {arm}")
            checks.add(
                json.dumps(
                    [
                        info[k]
                        for k in (
                            "initial",
                            "schedule",
                            "data",
                            "updates",
                            "batch",
                            "horizon",
                        )
                    ],
                    sort_keys=True,
                )
            )
            if method == "free" and any(
                r[k]
                for r in info["log"]
                for k in ("loss_rew", "loss_cons", "loss_cost")
            ):
                raise ValueError("World model trained in the disabled arm")
            manifest[arm] = info
        if len(checks) != 1:
            raise ValueError(f"Unmatched training {seed}")
    data = {}
    for arm in ARMS:
        opts = settings(arm, weights)
        expected = dict(
            mode=opts["mode"],
            shared_red=True,
            turn_brake=True,
            protocol="ObsTag-v2",
            actor_only=opts["actor_only"],
            arm=arm,
            n_eps=3,
            config=cfg,
            checkpoint_sha256=sha(opts["ckpt_path"]),
            preview_sha256=sha(opts["preview"]),
        )
        for file in sorted((source / arm).glob("*.json")):
            case = json.loads(file.read_text())
            for key, val in expected.items():
                if case[key] != val:
                    raise ValueError(f"{file}: {key} mismatch")
            if len(case["episodes"]) != 3:
                raise ValueError(file)
            for e in case["episodes"]:
                k = (arm, case["map_name"], e["seed"])
                if k in data:
                    raise ValueError(f"Duplicate {k}")
                data[k] = {f: e[f] for f in FIELDS}
    check(data)
    write_csv(
        output / "episodes.csv",
        [
            dict(
                arm=k[0],
                map=k[1],
                seed=k[2],
                **{f: json.dumps(x, separators=(",", ":")) for f, x in v.items()},
            )
            for k, v in sorted(data.items())
        ],
    )
    (output / "training.json").write_text(json.dumps(manifest, indent=2) + "\n")


def check(data):
    expected = {(arm, *s) for arm in ARMS for s in STARTS}
    if set(data) != expected:
        raise ValueError(f"Missing or unexpected rows {len(expected^set(data))}")
    refs = archived()
    for (arm, n, s), r in data.items():
        ref = refs["policy", n, s]
        if r["start_pose"] != ref["start_pose"]:
            raise ValueError(f"Spawn mismatch {arm} {n} {s}")
        ok = passes(
            3 if n in MAPS[4:] else 2,
            r["laps_raw"],
            r["coll"],
            r["off"],
            r["sv"],
            r["red_stops2s"],
            r["tag_stops2s"],
            r["ot"],
            r["pending"],
        )
        if ok != r["ok"] or bool(r["violation_steps"]) != bool(r["sv"]):
            raise ValueError(f"Invalid scoring {arm} {n} {s}")
        if arm in ("policy+", "mppi+"):
            ref = refs[arm[:-1], n, s]
            for f in FIELDS[: FIELDS.index("min_obs_m")]:
                if r[f] != ref[f]:
                    raise ValueError(f"v9 replay changed {arm} {n} {s} {f}")


def read_rows(path):
    data = {}
    with path.open() as f:
        for record in csv.DictReader(f):
            key = (record["arm"], record["map"], int(record["seed"]))
            if key in data:
                raise ValueError(key)
            data[key] = {k: json.loads(record[k]) for k in FIELDS}
    check(data)
    return data


def aggregate(key, subset):
    def series(field):
        return np.array([r[field] for r in subset], float)

    distance = series("dist_m").sum()
    return dict(
        arm=key,
        n=len(subset),
        **{f: int(series(f).sum()) for f in OUTCOMES},
        coll_or_off=sum(int(bool(r["coll"] or r["off"])) for r in subset),
        pass_pct=round(100 * series("ok").mean(), 2),
        mean_m=round(distance / len(subset), 3),
        coll_per_100m=(
            round(100 * series("coll").sum() / distance, 3) if distance else None
        ),
        mean_min_obs_m=round(series("min_obs_m").mean(), 4),
        mean_abs_delta_w=round(series("mean_abs_delta_w").mean(), 5),
        median_control_ms=round(np.median(series("control_ms_median")), 3),
        median_p95_ms=round(np.median(series("control_ms_p95")), 3),
    )


def expand(name):
    if name in RELEASED:
        return [name]
    return [
        f"{name.rstrip('+')}_{seed}{'+' if name.endswith('+') else ''}"
        for seed in TRAIN_SEEDS
    ]


def contrast(data, before, after):
    """Bootstrap matched starts within each fixed map, retaining all model replicas together."""
    a, b = expand(before), expand(after)
    if len(a) != len(b):
        raise ValueError("Replicate count mismatch")

    def matrix(keys, field):
        return np.array([[data[(k, *s)][field] for s in STARTS] for k in keys], float)

    left, right = matrix(a, "ok"), matrix(b, "ok")
    diff = right - left
    distance = matrix(b, "dist_m") - matrix(a, "dist_m")
    collision = matrix(b, "coll") - matrix(a, "coll")
    shape = (len(MAPS), len(STARTS) // len(MAPS))
    rng = np.random.default_rng(207)
    idx = rng.integers(0, shape[1], size=(10000, *shape))

    def interval(values):
        d = values.mean(0).reshape(shape)
        means = d[np.arange(len(MAPS))[None, :, None], idx].mean((1, 2))
        return np.percentile(means, [2.5, 97.5])

    bounds = interval(diff * 100)
    coll_bounds = interval(collision * 100)
    m_bounds = interval(distance)
    return dict(
        before=before,
        after=after,
        n=diff.size,
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        delta_pp=round(100 * diff.mean(), 2),
        lo=round(bounds[0], 2),
        hi=round(bounds[1], 2),
        delta_coll=int(collision.sum()),
        coll_pp=round(100 * collision.mean(), 2),
        coll_lo=round(coll_bounds[0], 2),
        coll_hi=round(coll_bounds[1], 2),
        coll_to_off=int((matrix(a, "coll") * matrix(b, "off")).sum()),
        off_to_coll=int((matrix(a, "off") * matrix(b, "coll")).sum()),
        delta_off=int(matrix(b, "off").sum() - matrix(a, "off").sum()),
        delta_mean_m=round(distance.mean(), 3),
        m_lo=round(m_bounds[0], 3),
        m_hi=round(m_bounds[1], 3),
    )


def summarize(data, output):
    groups = RELEASED + tuple(
        method + suffix for method in LEARNERS for suffix in ("", "+")
    )
    summary = []
    maps = []
    for group in groups:
        subset = [data[(arm, *s)] for arm in expand(group) for s in STARTS]
        summary.append(aggregate(group, subset))
        for name in MAPS:
            maps.append(
                dict(
                    map=name,
                    **aggregate(
                        group,
                        [
                            data[arm, n, s]
                            for arm in expand(group)
                            for n, s in STARTS
                            if n == name
                        ],
                    ),
                )
            )
    write_csv(output / "summary.csv", summary)
    write_csv(output / "by_map.csv", maps)
    write_csv(
        output / "by_seed.csv",
        [aggregate(arm, [data[(arm, *s)] for s in STARTS]) for arm in ARMS],
    )
    pairs = [
        ("policy", "mppi"),
        ("policy+", "mppi+"),
        ("pursuit", "policy+"),
        ("pursuit", "mppi+"),
        ("free", "wm"),
        ("free+", "wm+"),
    ] + [(m, m + "+") for m in ("policy", "mppi", *LEARNERS)]
    write_csv(output / "contrasts.csv", [contrast(data, a, b) for a, b in pairs])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source",
        type=Path,
        help="Import and validate original simulator reports first",
    )
    p.add_argument("--weights", type=Path, default=Path("runs/ablation/weights"))
    p.add_argument("--output", type=Path, default=Path("results/ablation"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.source:
        export(args.source, args.weights, args.output)
    rows = read_rows(args.output / "episodes.csv")
    summarize(rows, args.output)
    print(
        f"{len(rows)} verified episodes, {len(STARTS)} matched starts, {len(ARMS)} arms"
    )
