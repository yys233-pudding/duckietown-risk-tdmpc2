"""Audit ObsTag-v2 pairs, keeping wrong-way and boundary flags separate."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from scripts.plot_paired import plot_pair, plot_rows
from scripts.report_obstag import summarize, read, MAPS


def audit(folder):
    _, rows, _ = summarize(folder)
    counts = Counter()
    with (folder / "failures.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            "mode map seed steps tile d phi obs_min last_sign coll off boundary invalid_pose wrong_way sv pending incomplete_lap missing_pass missing_tag missing_red".split()
        )
        for (m, n, s), ep in sorted(rows.items()):
            if ep["ok"]:
                continue
            trace = ep["tail"]
            last = trace[-1]
            flags = {
                k: bool(ep[k])
                for k in (
                    "coll",
                    "off",
                    "boundary",
                    "invalid_pose",
                    "wrong_way",
                    "sv",
                    "pending",
                )
            }
            if flags["off"] != any(
                flags[k] for k in ("boundary", "invalid_pose", "wrong_way")
            ):
                raise ValueError(f"Inconsistent termination {n} {m} {s}")
            flags.update(
                incomplete_lap=ep["laps_raw"] < 1,
                missing_pass=not ep["ot"],
                missing_tag=not ep["tag_stops2s"],
                missing_red=n in ("4way", "udem1_empty") and not ep["red_stops2s"],
            )
            if flags["off"]:
                counts.update(
                    [k for k in ("wrong_way", "boundary", "invalid_pose") if flags[k]]
                )
                counts.update([last["tile"]])
                if min(t["obs"] for t in trace) < 0.35:
                    counts.update(["within_35cm"])
                if flags["boundary"]:
                    counts.update(
                        [
                            (
                                "no_lane"
                                if ep["end_d"] == 0.5
                                else "left" if ep["end_d"] < -0.34 else "right"
                            )
                        ]
                    )
            if not any(flags[k] for k in ("coll", "off", "sv")):
                counts.update(
                    k
                    for k in (
                        "pending",
                        "incomplete_lap",
                        "missing_pass",
                        "missing_tag",
                        "missing_red",
                    )
                    if flags[k]
                )
            writer.writerow(
                [
                    m,
                    n,
                    s,
                    ep["steps"],
                    last["tile"],
                    round(ep["end_d"], 4),
                    round(ep["end_phi"], 4),
                    min(t["obs"] for t in trace),
                    last["sign"],
                    *map(int, flags.values()),
                ]
            )
    print(
        folder,
        counts,
        "total meters",
        round(sum(r["dist_m"] for r in rows.values()), 2),
    )
    return rows


def metadata(folder):
    records = [
        case
        for path in folder.glob("*_report.json")
        for case in json.loads(path.read_text())
    ]
    meta = {
        (
            r["checkpoint_sha256"],
            r.get("preview_sha256"),
            r.get("turn_brake", False),
            json.dumps(r["config"], sort_keys=True),
        )
        for r in records
    }
    if len(meta) != 1:
        raise ValueError(f"Mixed configs in {folder}")
    return meta.pop()


def compare_turn(root):
    _, turn = read(root / "turn")
    plain = {}
    for subset in (root, root / "holdout"):
        _, rows = read(subset / "candidate")
        if rows.keys() & plain.keys():
            raise ValueError("Repeated seeds")
        plain.update(rows)
        model, preview, brake, config = metadata(subset / "candidate")
        if brake or metadata(root / "turn") != (model, preview, True, config):
            raise ValueError("Expected matched turn-brake experiment")
    if turn.keys() != {k for k in plain if k[1] == "Montreal_loop"}:
        raise ValueError("Incomplete turn comparison")
    with (root / "turn" / "pairs.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            "mode map seed preview_ok turn_ok preview_coll turn_coll preview_off turn_off".split()
        )
        for key in sorted(turn):
            if turn[key]["start_pose"] != plain[key]["start_pose"]:
                raise ValueError(f"Different spawn {key}")
            writer.writerow(
                [
                    *key,
                    *[
                        row[key][metric]
                        for metric in ("ok", "coll", "off")
                        for row in (plain, turn)
                    ],
                ]
            )
    print(
        "Montreal matched",
        len(turn),
        "before and after speed adjustment",
        [
            [
                sum(row[key][field] for key in turn)
                for field in ("ok", "coll", "off", "sv")
            ]
            for row in (plain, turn)
        ],
    )


def pool(root):
    """Combine the final controller's full reruns with the last, fresh starts."""
    output = root / "pooled"
    rerun = output / "rerun"
    final = root / "final"
    if metadata(rerun) != metadata(final / "candidate"):
        raise ValueError("Different final controller")
    model, preview, brake, config = metadata(rerun)
    if not preview or not brake:
        raise ValueError("Expected preview with turn speed limit")
    base = {}
    trial = audit(rerun)
    for folder in (root, root / "holdout", final):
        if metadata(folder / "baseline") != (model, None, False, config):
            raise ValueError("Different baseline")
        protocol, rows = read(folder / "baseline")
        if protocol != "ObsTag-v2" or rows.keys() & base.keys():
            raise ValueError("Repeated or incompatible baseline")
        base.update(rows)
    _, extra = read(final / "candidate")
    if extra.keys() & trial.keys() or len(trial) != 72 or len(extra) != 36:
        raise ValueError("Incomplete or repeated episodes")
    trial.update(extra)
    plot_rows(
        output,
        [("ObsTag-v2", rows) for rows in (base, trial)],
        ("TD-MPC2 candidate", "Lane preview + turn speed limit"),
    )
    with (output / "summary.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        metrics = ("ok", "coll", "off", "wrong_way", "boundary", "invalid_pose", "sv")
        writer.writerow(["version", "map", "mode", "n", *metrics, "distance_m"])
        for arm, rows in (("baseline", base), ("preview_turn", trial)):
            for name in (*MAPS, "all"):
                for mode in ("policy", "mppi", "all"):
                    subset = [
                        r
                        for (m, n, _), r in rows.items()
                        if mode in ("all", m) and name in ("all", n)
                    ]
                    stats = [
                        arm,
                        name,
                        mode,
                        len(subset),
                        *[sum(e[k] for e in subset) for k in metrics],
                        round(sum(e["dist_m"] for e in subset), 2),
                    ]
                    writer.writerow(stats)
                    if name == "all":
                        print(*stats)
    for field in ("ok", "coll", "off"):
        print(field, Counter((base[k][field], trial[k][field]) for k in base))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--original",
        type=Path,
        help="Verify old episode outcomes against archived results",
    )
    args = parser.parse_args()
    base, trial = [audit(args.root / arm) for arm in ("baseline", "candidate")]
    if args.original:
        _, old = read(args.original)
        if old.keys() != base.keys():
            raise ValueError("Incomplete replay")
        for key, row in old.items():
            for field, value in row.items():
                if field != "avg_at_ms" and base[key][field] != value:
                    raise ValueError(f"Different replay {key} {field}")
    model, preview, brake, config = metadata(args.root / "candidate")
    if not preview or metadata(args.root / "baseline") != (model, None, False, config):
        raise ValueError("Base model or inference config changed")
    label = "Lane preview + turn speed limit" if brake else "Candidate + lane preview"
    plot_pair(args.root, labels=("TD-MPC2 candidate", label))
    if (args.root / "turn").exists():
        compare_turn(args.root)
    if (args.root / "pooled").exists():
        pool(args.root)
    for field in ("ok", "coll", "off", "sv"):
        print(
            field,
            "old → new",
            Counter((int(base[k][field]), int(trial[k][field])) for k in base),
        )


if __name__ == "__main__":
    main()
