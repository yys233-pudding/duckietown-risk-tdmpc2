"""Validate the B+ camera/turn trials and reproduce paired summaries from a portable archive."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from scripts.eval_joint import PACKETS, SEEDS, source, fingerprint, config
from scripts.report_ablation import FIELDS, MAPS, write_csv
from scripts.report_probes import validate_score, audit_frames

NEW = (5701, 6701)
OUT = Path("results/bplus")
TOWN = "udem1_empty"
GROUPS = ("base", "turn", "both")


def expected():
    for a in GROUPS:
        for m in ([TOWN] if a == "turn" else MAPS):
            for s in SEEDS:
                for packet in (PACKETS if a == "turn" else (*PACKETS, *NEW)):
                    yield a, m, s, packet


def extract(root, output, cases=None):
    with gzip.open(output, "wt", compresslevel=5) as f:
        for a, m, s, packet in (expected() if cases is None else cases):
            folder = root / a / str(s) / m
            run = json.loads((folder / f"{packet}.json").read_text())
            for ep in run["episodes"]:
                ep.pop("tail")
                ep["frames"] = json.loads(
                    (folder / f"{ep['seed']}.frames.json").read_text()
                )
            f.write(json.dumps(run, separators=(",", ":"), allow_nan=False) + "\n")


def reference():
    with Path("results/joint/episodes.csv").open() as f:
        return {
            (r["map"], int(r["training_seed"]), int(r["seed"])): r
            for r in csv.DictReader(f)
            if r["arm"] == "B+"
        }


def checked(run, hashes, ref, cfg):
    a, m, s, packet = (
        run[k] for k in ("variant", "map_name", "training_seed", "packet")
    )
    key = (a, m, s, packet)
    wide = a in ("both", "route")
    if a not in (*GROUPS, "route") or run["sensor"] not in (
        (1440,) if wide else (480, "calibrated")
    ):
        raise ValueError(key)
    expected_opts = dict(
        arm="B+",
        protocol="ObsTag-v2",
        shared_red=True,
        turn_brake=True,
        n_eps=3,
        mode="policy",
        actor_only=False,
        preview_sha256=None,
        config=cfg,
        checkpoint_sha256=hashes[s],
    )
    if any(run[k] != v for k, v in expected_opts.items()) or [
        r["seed"] for r in run["episodes"]
    ] != [packet + i * 41 for i in range(3)]:
        raise ValueError(key)
    rows = []
    stops = []
    for ep in run["episodes"]:
        i = ep["seed"]
        r = dict(
            split="original" if packet in PACKETS else "additional",
            arm=a,
            map=m,
            training_seed=s,
            seed=i,
            checkpoint=hashes[s],
            **{k: ep[k] for k in FIELDS},
            guard_count=ep.get("guard_count", 0),
            audit=ep["sign_audit"],
            frames=ep["frames"],
        )
        validate_score(m, r)
        if a == "base" and packet in PACKETS:
            old = ref[m, s, i]
            mismatch = [
                k
                for k in FIELDS
                if not k.startswith("control_ms") and json.loads(old[k]) != r[k]
            ]
            if mismatch or old["checkpoint"] != hashes[s]:
                raise ValueError((key, i, "baseline mismatch", mismatch))
        if a == "base" and r["guard_count"]:
            raise ValueError("unexpected guard")
        if wide:
            for frame in r["frames"]:
                if frame["source"] == "side" and (
                    frame["native"] or not frame["wide"] or not frame["sampled"]
                ):
                    raise ValueError((key, i, "side detection"))
        events = audit_frames(r, memory_steps=0 if a == "route" else 12)
        r["side_triggers"] = sum(e["source"] == "side" for e in events)
        r["unmatched_triggers"] = sum(e["projected_dist_m"] is None for e in events)
        for event in events:
            event.setdefault("evidence_step", event["step"])
            stops.append(dict(split=r["split"], training_seed=s, **event))
        rows.append(r)
    return key, rows, stops


def verify(archive):
    ref = reference()
    cfg = config()
    hashes = {
        s: fingerprint(Path("weights/joint") / f"{source('B+',s)}.pt") for s in SEEDS
    }
    data = {}
    stops = []
    remaining = set(expected())
    poses = {}
    with gzip.open(archive, "rt") as f:
        for line in f:
            key, rows, events = checked(json.loads(line), hashes, ref, cfg)
            remaining.remove(key)
            stops.extend(events)
            a, m, s, _ = key
            for r in rows:
                i = r["seed"]
                if r["start_pose"] != poses.setdefault((m, i), r["start_pose"]):
                    raise ValueError((key, i, "start pose"))
                data[a, m, s, i] = r
    if remaining:
        raise ValueError(remaining)
    if len({(m, tuple(pose)) for (m, _), pose in poses.items()}) != len(poses):
        raise ValueError("Repeated starts")
    return data, stops


def summarize(rows):
    n = len(rows)
    totals = {
        k: sum(int(r[k]) for r in rows)
        for k in (
            "ok",
            "coll",
            "off",
            "wrong_way",
            "sv",
            "pending",
            "triggers",
            "side_triggers",
            "unmatched_triggers",
            "tag_stops2s",
            "guard_count",
        )
    }
    return dict(
        n=n,
        **totals,
        success_pct=round(100 * totals["ok"] / n, 2),
        collision_pct=round(100 * totals["coll"] / n, 2),
        tag_ok=sum(r["tag_stops2s"] > 0 for r in rows),
        no_stop_detection=sum(not r["stop_seen_frames"] for r in rows),
        mean_m=round(np.mean([r["dist_m"] for r in rows]), 3),
        control_ms=round(np.median([r["control_ms_median"] for r in rows]), 3),
        control_p95_ms=round(np.median([r["control_ms_p95"] for r in rows]), 3),
    )


def contrast(pairs):
    # pairs ordered by map, physical start, training seed.
    arrays = np.array(
        [[[r[k] for k in ("ok", "coll", "off", "sv")] for r in p] for p in pairs]
    )
    delta = arrays[:, 1] - arrays[:, 0]
    maps = set(p[0]["map"] for p in pairs)
    avg = delta.reshape(len(maps), -1, len(SEEDS), 4).mean(axis=2)
    idx = np.random.default_rng(108).integers(
        0, avg.shape[1], size=(10000, *avg.shape[:2])
    )
    means = avg[np.arange(len(maps))[None, :, None], idx].mean((1, 2))
    results = {}
    for j, k in enumerate(("pass", "collision", "off", "violation")):
        lo, hi = np.percentile(means[:, j] * 100, [2.5, 97.5])
        results.update(
            {
                k + "_added": int(sum(delta[:, j] > 0)),
                k + "_removed": int(sum(delta[:, j] < 0)),
                k + "_pp": round(100 * delta[:, j].mean(), 3),
                k + "_lo": round(lo, 3),
                k + "_hi": round(hi, 3),
            }
        )
    return results


def report(folder, root):
    archive = folder / "audit.jsonl.gz"
    if root:
        extract(root, archive)
    data, events = verify(archive)
    summary = []
    by_map = []
    by_seed = []
    comparisons = []
    changes = []
    for split, packets in (("original", PACKETS), ("additional", NEW)):
        ids = [b + i * 41 for b in packets for i in range(3)]
        arms = GROUPS if split == "original" else ("base", "both")
        for a in arms:
            rows = [
                data[a, m, s, i]
                for m in ([TOWN] if a == "turn" else MAPS)
                for i in ids
                for s in SEEDS
            ]
            if a != "turn":
                summary.append(dict(split=split, arm=a, **summarize(rows)))
            for m in ([TOWN] if a == "turn" else MAPS):
                by_map.append(
                    dict(
                        split=split,
                        arm=a,
                        map=m,
                        **summarize([r for r in rows if r["map"] == m]),
                    )
                )
            if a != "turn":
                for s in SEEDS:
                    by_seed.append(
                        dict(
                            split=split,
                            arm=a,
                            training_seed=s,
                            **summarize([r for r in rows if r["training_seed"] == s]),
                        )
                    )
        tests = [("base", "both", MAPS)]
        if split == "original":
            tests.extend([("base", "turn", [TOWN]), ("turn", "both", [TOWN])])
        for before, after, maps in tests:
            pairs = [
                (data[before, m, s, i], data[after, m, s, i])
                for m in maps
                for i in ids
                for s in SEEDS
            ]
            if len(maps) > 1:
                for old, new in pairs:
                    if any(
                        old[k] != new[k] for k in ("ok", "coll", "off", "sv", "pending")
                    ):
                        changes.append(
                            dict(
                                **{
                                    k: old[k]
                                    for k in ("split", "map", "training_seed", "seed")
                                },
                                **{
                                    f"{k}_{r['arm']}": r[k]
                                    for k in (
                                        "ok",
                                        "coll",
                                        "off",
                                        "sv",
                                        "pending",
                                        "tag_stops2s",
                                        "stop_seen_frames",
                                        "laps_raw",
                                    )
                                    for r in (old, new)
                                },
                                guard_count=new["guard_count"],
                                side_triggers=new["side_triggers"],
                            )
                        )
            comparisons.append(
                dict(
                    split=split,
                    maps="all" if len(maps) > 1 else TOWN,
                    before=before,
                    after=after,
                    **contrast(pairs),
                )
            )
    for name, rows in [
        ("episodes", list(data.values())),
        ("stops", events),
        ("changes", changes),
        ("summary", summary),
        ("by_map", by_map),
        ("by_seed", by_seed),
        ("contrasts", comparisons),
    ]:
        write_csv(folder / f"{name}.csv", rows)
    print(f"{len(data)} episodes, {len(events)} STOP triggers checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--folder", type=Path, default=OUT)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    report(args.folder, args.source)
