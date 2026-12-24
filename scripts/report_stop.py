"""Reproduce the paired STOP evaluation with frozen B+ checkpoints."""

import argparse
import gzip
import json
from pathlib import Path
from scripts.eval_joint import PACKETS, SEEDS, source, fingerprint, config
from scripts.report_ablation import MAPS, write_csv
from scripts.report_bplus import NEW, checked, contrast, extract, summarize
from scripts.stop_audit import audit_route

KNOWN = (*PACKETS, *NEW)
FRESH = (7901,)
SPLITS = {"original": PACKETS, "additional": NEW, "known": KNOWN, "fresh": FRESH}
ARMS = ("both", "route")
OUT = Path("results/stop")


def cases():
    for packet in (*KNOWN, *FRESH):
        for arm in (ARMS if packet in FRESH else ("route",)):
            for m in MAPS:
                for s in SEEDS:
                    yield arm, m, s, packet


def verify(archive):
    hashes = {
        s: fingerprint(Path("weights/joint") / f"{source('B+',s)}.pt") for s in SEEDS
    }
    cfg = config()
    remaining = set(cases())
    remaining.update(("both", m, s, p) for p in KNOWN for m in MAPS for s in SEEDS)
    data = {}
    stops = []
    poses = {}
    for previous, path in [
        (True, Path("results/bplus/audit.jsonl.gz")),
        (False, archive),
    ]:
        with gzip.open(path, "rt") as f:
            for line in f:
                run = json.loads(line)
                if previous and run["variant"] != "both":
                    continue
                key, rows, events = checked(run, hashes, {}, cfg)
                arm, m, s, packet = key
                if previous != (arm == "both" and packet in KNOWN):
                    raise ValueError(("Wrong source", key))
                remaining.remove(key)
                for ep, r in zip(run["episodes"], rows):
                    i = r["seed"]
                    if poses.setdefault((m, i), r["start_pose"]) != r["start_pose"]:
                        raise ValueError(("Mismatched start", key, i))
                    if packet in FRESH:
                        r["split"] = "fresh"
                    ev = [e for e in events if e["seed"] == i]
                    for e in ev:
                        e["split"] = r["split"]
                    frames = ep["frames"]
                    r["short_intervals"] = sum(
                        b["step"] - a["step"] <= 190 for a, b in zip(ev, ev[1:])
                    )
                    r["tag_pending"] = int(r["pending"] and bool(frames[-1]["hold"]))
                    r["red_pending_only"] = int(r["pending"] and not r["tag_pending"])
                    if not previous:
                        r.update(audit_route(ep, ev))
                    data[arm, m, s, i] = r
                    stops.extend(ev)
    if remaining:
        raise ValueError(remaining)
    if len(set((m, tuple(p)) for (m, _), p in poses.items())) != len(poses):
        raise ValueError("Repeated start")
    return data, stops


def totals(rows):
    keys = (
        "red_stops2s",
        "short_intervals",
        "tag_pending",
        "red_pending_only",
        "crossings",
        "covered",
        "early_crossings",
        "early_misses",
        "aligned",
        "repeat",
        "diverged",
        "censored",
        "unresolved",
    )
    return dict(
        **summarize(rows),
        **{k: sum(r[k] for r in rows) if k in rows[0] else None for k in keys},
    )


def export(path, rows):
    keys = dict.fromkeys(k for r in rows for k in r)
    write_csv(path, [{**keys, **r} for r in rows])


def report(folder, root):
    folder.mkdir(exist_ok=True, parents=True)
    archive = folder / "audit.jsonl.gz"
    if root:
        new = archive.with_suffix(".tmp")
        extract(root, new, cases())
        data, stops = verify(new)
        new.replace(archive)
    else:
        data, stops = verify(archive)
    summary, by_map, by_seed, comparisons, changes = [], [], [], [], []
    for split, packets in SPLITS.items():
        pairs = [
            [data[a, m, s, p + 41 * j] for a in ARMS]
            for m in MAPS
            for p in packets
            for j in range(3)
            for s in SEEDS
        ]
        comparisons.append(dict(split=split, **contrast(pairs)))
        for a, items in zip(ARMS, zip(*pairs)):
            summary.append(dict(split=split, arm=a, **totals(items)))
            for m in MAPS:
                by_map.append(
                    dict(
                        split=split,
                        arm=a,
                        map=m,
                        **totals([r for r in items if r["map"] == m]),
                    )
                )
            for s in SEEDS:
                by_seed.append(
                    dict(
                        split=split,
                        arm=a,
                        training_seed=s,
                        **totals([r for r in items if r["training_seed"] == s]),
                    )
                )
        if split == "known":
            continue
        for before, after in pairs:
            if not before["ok"] or not after["ok"]:
                changes.append(
                    dict(
                        split=split,
                        map=before["map"],
                        training_seed=before["training_seed"],
                        seed=before["seed"],
                        **{
                            a + "_" + k: r[k]
                            for a, r in zip(ARMS, [before, after])
                            for k in (
                                "ok",
                                "coll",
                                "off",
                                "sv",
                                "tag_pending",
                                "red_pending_only",
                                "laps_raw",
                                "ot",
                                "tag_stops2s",
                                "red_stops2s",
                            )
                        },
                    )
                )
    for stem, items in [
        ("episodes", data.values()),
        ("stops", stops),
        ("summary", summary),
        ("by_map", by_map),
        ("by_seed", by_seed),
        ("contrasts", comparisons),
        ("changes", changes),
    ]:
        export(folder / (stem + ".csv"), items)
    for r in summary:
        print(
            r["split"],
            r["arm"],
            r["ok"],
            "/",
            r["n"],
            r["success_pct"],
            "collision",
            r["coll"],
            "violation",
            r["sv"],
            "pending",
            r["pending"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    report(args.out, args.source)
