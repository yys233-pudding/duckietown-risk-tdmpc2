"""Recompute the four frozen-encoder comparisons and STOP trials from simulator runs."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import hashlib
import torch
import yaml
from scripts.ablation_eval import BASE, PREVIEW
from scripts.train_frozen import GROUPS, SEEDS, BATCH, STEPS
from scripts.report_ablation import STARTS, MAPS, sha, read_rows, write_csv, passes

HELD = tuple((m, b + 41 * i) for m in MAPS for b in (3801, 4701) for i in range(3))
METRICS = ("ok", "coll", "off", "wrong_way", "sv", "pending")
FIELDS = (
    "start_pose",
    "steps",
    "laps_raw",
    "dist_m",
    "ot",
    "red_stops2s",
    "tag_stops2s",
    *METRICS,
    "stop_seen_frames",
    "violation_steps",
)


def validate_score(m, r):
    expected = passes(
        3 if m in MAPS[4:] else 2,
        r["laps_raw"],
        r["coll"],
        r["off"],
        r["sv"],
        r["red_stops2s"],
        r["tag_stops2s"],
        r["ot"],
        r["pending"],
    )
    if expected != r["ok"] or bool(r["violation_steps"]) != bool(r["sv"]):
        raise ValueError(f"Bad scoring {m}")


def extract(root, output, subset, arms, weights):
    frozen = subset == "frozen"
    dest = output / f"{subset}.json.gz"
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    cases = []
    for arm in arms:
        folder = root / arm
        files = sorted(folder.glob("*.json" if frozen else "*/*.report.json"))
        for p in files:
            c = json.loads(p.read_text())
            expected = dict(
                manifest=arm,
                mode="policy",
                config=cfg,
                protocol="ObsTag-v2",
                n_eps=3,
                actor_only=frozen,
                turn_brake=True,
                shared_red=True,
                preview_sha256=None if frozen else sha(PREVIEW),
                checkpoint_sha256=sha(weights / f"{arm}.pt" if frozen else BASE),
            )
            c["manifest"] = c.get("arm" if frozen else "trial")
            for k, v in expected.items():
                if c[k] != v:
                    raise ValueError(f"{p} {k} mismatch")
            if len(c["episodes"]) != 3:
                raise ValueError(p)
            for e in c["episodes"]:
                r = dict(
                    arm=arm,
                    map=c["map_name"],
                    seed=e["seed"],
                    checkpoint=c["checkpoint_sha256"],
                    preview=c["preview_sha256"],
                    **{f: e[f] for f in FIELDS},
                )
                if not frozen:
                    frames = json.loads(
                        (p.parent / f"{e['seed']}.frames.json").read_text()
                    )
                    r.update(frames=frames, audit=e["sign_audit"])
                cases.append(r)
    if not cases:
        raise ValueError("Missing source")
    with gzip.open(dest, "wt") as f:
        json.dump(cases, f, separators=(",", ":"), allow_nan=False)


def matched_distance(f):
    u, v = f["stop"][0][:2]
    visible = f["wide_vis"] if f["source"] in ("wide", "side") else f["projected"]
    return next((gt for x, y, _, _, gt in visible if np.hypot(u - x, v - y) < 5), None)


def audit_frames(r, memory_steps=0):
    frames = r.pop("frames")
    audit = r.pop("audit")
    if len(frames) != r["steps"] or [f["step"] for f in frames] != list(
        range(r["steps"])
    ):
        raise ValueError("Broken frame sequence")
    errors = []
    events = []
    remaining = 0
    complete = 0
    last = None
    for f in frames:
        # Remember only a primary STOP, never a detection during an active hold.
        if f["primary"] != "stop" or remaining:
            last = None
        elif f["stop"]:
            last = f
        if f["hold"] == 1:
            if (
                remaining
                or last is None
                or (last is not f and f["step"] - last["step"] >= memory_steps)
                or f["primary"] != "stop"
                or last["stop"][0][2] > 0.9505
            ):
                raise ValueError(f"Unverified STOP {r['map']} {r['seed']} {f}")
            remaining = 30
            events.append(
                dict(
                    arm=r["arm"],
                    map=r["map"],
                    seed=r["seed"],
                    step=f["step"],
                    source=last["source"],
                    dist_m=last["stop"][0][2],
                    **({"evidence_step": last["step"]} if memory_steps else {}),
                    projected_dist_m=None,
                    frames=min(30, len(frames) - f["step"]),
                )
            )
            if last is not f:
                events[-1]["projected_dist_m"] = matched_distance(last)
        if bool(remaining) != (f["mode"] == "STOP_2S") or (remaining and not f["zero"]):
            raise ValueError("Broken hold")
        if remaining:
            remaining -= 1
            if not remaining:
                complete += 1
        if f["stop"]:
            gt = matched_distance(f)
            if gt is not None:
                if f["hold"] == 1:
                    events[-1]["projected_dist_m"] = gt
                errors.append(abs(f["stop"][0][2] - gt))
    if (
        complete != r["tag_stops2s"]
        or (remaining and not r["pending"])
        or audit["triggers"] != len(events)
        or audit["held"] != sum(e["frames"] for e in events)
        or audit["seen"] != r["stop_seen_frames"]
        or sum(bool(f["stop"]) for f in frames) != r["stop_seen_frames"]
        or sum(bool(f["projected"]) for f in frames) != audit["inside"]
    ):
        raise ValueError("Inconsistent STOP count")
    r.update(
        inside=audit["inside"],
        wide_inside=sum(bool(f["wide_vis"]) for f in frames),
        native=sum(f["native"] for f in frames),
        retry=sum(f["retry"] for f in frames),
        wide=sum(f["wide"] for f in frames),
        closest=audit["closest"],
        triggers=len(events),
        matched=len(errors),
        abs_error_m=round(sum(errors), 6),
    )
    return events


def read_checked(output, subset, arms, weights):
    frozen = subset == "frozen"
    starts = HELD if subset == "held" else STARTS
    ref = read_rows(Path("results/ablation/episodes.csv"))
    data = {}
    events = []
    hashes = {a: sha(weights / f"{a}.pt" if frozen else BASE) for a in arms}
    preview = None if frozen else sha(PREVIEW)
    with gzip.open(output / f"{subset}.json.gz", "rt") as f:
        for r in json.load(f):
            a, m, s = r["arm"], r["map"], r["seed"]
            key = (a, m, s)
            if (
                key in data
                or hashes[a] != r.pop("checkpoint")
                or preview != r.pop("preview")
            ):
                raise ValueError(key)
            validate_score(m, r)
            if subset != "held":
                shared = ref["policy+", m, s]
                for field in (FIELDS if a == "baseline" else ["start_pose"]):
                    if shared[field] != r[field]:
                        raise ValueError(f"Archive mismatch {key} {field}")
            if not frozen:
                events.extend(audit_frames(r))
            data[key] = r
    if set(data) != {(a, *k) for a in arms for k in starts}:
        raise ValueError(f"Incomplete {subset}, {len(data)} rows")
    if subset == "held":
        poses = {(m, tuple(data["baseline", m, s]["start_pose"])) for m, s in starts}
        old = {(m, tuple(ref["policy+", m, s]["start_pose"])) for m, s in STARTS}
        if len(poses) != len(starts) or poses & old:
            raise ValueError("Reused holdout position")
        for a, m, s in data:
            if data[a, m, s]["start_pose"] != data["baseline", m, s]["start_pose"]:
                raise ValueError("New poses differ")
    write_csv(output / f"{subset}_episodes.csv", list(data.values()))
    write_csv(
        output / f"{subset}_maps.csv",
        [
            dict(
                map=m,
                **aggregate(
                    a, [r for (k, name, s), r in data.items() if k == a and name == m]
                ),
            )
            for a in arms
            for m in MAPS
        ],
    )
    if events:
        write_csv(output / f"{subset}_stops.csv", events)
    return data


def aggregate(name, rows):
    return dict(
        arm=name,
        n=len(rows),
        **{k: sum(r[k] for r in rows) for k in METRICS},
        mean_m=round(np.mean([r["dist_m"] for r in rows]), 3),
        tag_ok=sum(r["tag_stops2s"] > 0 for r in rows),
    )


def fingerprint(state):
    h = hashlib.sha256()
    for x in state.values():
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def probes(weights, output):
    info = {}
    for seed in SEEDS:
        checks = set()
        for g in GROUPS:
            key = f"{g}_{seed}"
            m = json.loads((weights / f"{key}.json").read_text())
            if (
                m["key"] != key
                or m["encoder_before"] != m["encoder_after"]
                or m["actor_before"] == m["actor_after"]
                or m["sha256"] != sha(weights / f"{key}.pt")
                or m["source"]
                != (
                    None
                    if g == "random"
                    else sha(Path("weights/ablation") / f"{key}.pt")
                )
                or (m["steps"], m["batch"], m["train_n"], m["score"]["n"])
                != (STEPS, BATCH, 23514, 6000)
            ):
                raise ValueError(key)
            checks.add(
                json.dumps(
                    [
                        m[k]
                        for k in [
                            "seed",
                            "initial",
                            "actor_before",
                            "schedule",
                            "training",
                            "testing",
                            "lr",
                        ]
                    ]
                )
            )
            state = torch.load(
                weights / f"{key}.pt", map_location="cpu", weights_only=True
            )
            if (
                fingerprint(state["policy"]) != m["actor_after"]
                or fingerprint(state["encoder"]) != m["encoder_before"]
                or m["actor_before"] == m["actor_after"]
            ):
                raise ValueError(f"{key} state does not match training record")
            if g != "random":
                orig = torch.load(
                    Path("weights/ablation") / f"{key}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                if (
                    fingerprint(orig["encoder"]) != m["encoder_after"]
                    or fingerprint(orig["policy"]) == m["actor_before"]
                ):
                    raise ValueError(f"Unmatched encoder or old actor {key}")
            info[key] = m
        if len(checks) != 1:
            raise ValueError(f"Mismatched initialization or data {seed}")
    future = json.loads((output / "forecast.json").read_text())
    for name, q in future.items():
        if q["horizon"] != 3 or q["score"]["n"] != 5946:
            raise ValueError(name)
    pairs = []
    for records in [info, future]:
        for metric in records["wm_31"]["score"]:
            if metric == "n":
                continue

            def epmeans(group):
                def values(ep):
                    return np.mean(
                        [records[f"{group}_{s}"]["episodes"][ep][metric] for s in SEEDS]
                    )

                return np.array([values(ep) for ep in ids])

            ids = sorted(records["wm_31"]["episodes"], key=int)
            n = np.array([records["wm_31"]["episodes"][ep]["n"] for ep in ids])
            delta = epmeans("wm") - epmeans("free")
            rng = np.random.default_rng(116)
            # Sample complete trajectories within maps, keeping all seeds paired.
            idx = np.hstack(
                [
                    rng.choice(j, size=(10000, len(j)))
                    for i in range(5)
                    for j in [np.flatnonzero(np.array(ids, int) // 100000 == i)]
                ]
            )
            lo, hi = np.percentile((delta * n)[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
            diff = np.average(delta, weights=n)
            pairs.append(
                dict(
                    metric=metric,
                    wm_minus_free=round(diff, 6),
                    lo=round(lo, 6),
                    hi=round(hi, 6),
                )
            )
    write_csv(output / "probe_deltas.csv", pairs)
    byseed = []
    for k, m in info.items():
        scores = {
            f: v for q in (m, future[k]) for f, v in q["score"].items() if f != "n"
        }
        byseed.append(dict(arm=k, **scores))
    write_csv(output / "probes_by_seed.csv", byseed)
    pooled = [
        dict(
            arm=g,
            **{
                f: round(
                    np.mean([r[f] for r in byseed if r["arm"].startswith(g + "_")]), 6
                )
                for f in byseed[0]
                if f != "arm"
            },
        )
        for g in GROUPS
    ]
    write_csv(output / "probes.csv", pooled)


def contrast(data, before, after, subset):
    starts = HELD if subset == "held" else STARTS
    suffixes = [f"_{seed}" for seed in SEEDS] if subset == "frozen" else [""]

    def mat(key):
        return np.array(
            [[data[(key + s, *k)]["ok"] for k in starts] for s in suffixes], float
        )

    delta = mat(after) - mat(before)
    d = delta.mean(0).reshape(len(MAPS), -1)
    rng = np.random.default_rng(116)
    idx = rng.integers(0, d.shape[1], size=(10000, *d.shape))
    values = d[np.arange(len(MAPS))[None, :, None], idx].mean((1, 2))
    lo, hi = np.percentile(100 * values, [2.5, 97.5])
    return dict(
        before=before,
        after=after,
        n=delta.size,
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        delta_pp=round(100 * delta.mean(), 2),
        lo=round(lo, 2),
        hi=round(hi, 2),
    )


def report(subset, weights, output, source):
    if subset == "probes":
        probes(weights, output)
        return
    frozen = subset == "frozen"
    arms = (
        [f"{g}_{seed}" for g in GROUPS for seed in SEEDS]
        if frozen
        else (
            ["baseline", "wide"]
            if subset == "held"
            else ["baseline", "calibrated", "recover", "wide"]
        )
    )
    if source:
        extract(source, output, subset, arms, weights)
    data = read_checked(output, subset, arms, weights)
    if frozen:
        pairs = [("random", "bc"), ("bc", "free"), ("free", "wm")]
    elif subset == "sign":
        pairs = [
            ("baseline", "calibrated"),
            ("calibrated", "recover"),
            ("recover", "wide"),
            ("baseline", "wide"),
        ]
    else:
        pairs = [("baseline", "wide")]
    write_csv(
        output / f"{subset}_contrasts.csv",
        [contrast(data, a, b, subset) for a, b in pairs],
    )
    rows = []
    if frozen:
        write_csv(
            output / "closed_by_seed.csv",
            [
                aggregate(k, [r for (a, m, s), r in data.items() if a == k])
                for k in arms
            ],
        )
        for g in GROUPS:
            rows.append(
                aggregate(
                    g, [r for (a, m, s), r in data.items() if a.startswith(g + "_")]
                )
            )
    else:
        for a in arms:
            batch = [r for (k, m, s), r in data.items() if k == a]
            ref = [data["baseline", r["map"], r["seed"]] for r in batch]
            rows.append(
                dict(
                    **aggregate(a, batch),
                    wins=sum(x["ok"] > y["ok"] for x, y in zip(batch, ref)),
                    losses=sum(x["ok"] < y["ok"] for x, y in zip(batch, ref)),
                    seen=sum(r["stop_seen_frames"] > 0 for r in batch),
                    triggers=sum(r["triggers"] for r in batch),
                    complete=sum(r["tag_stops2s"] for r in batch),
                    matched=sum(r["matched"] for r in batch),
                    range_mae_cm=round(
                        100
                        * sum(r["abs_error_m"] for r in batch)
                        / max(1, sum(r["matched"] for r in batch)),
                        2,
                    ),
                )
            )
    write_csv(output / f"{subset}_summary.csv", rows)
    print(subset, len(data), "verified episodes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("results/probes"))
    p.add_argument("--weights", type=Path, default=Path("weights/frozen"))
    p.add_argument("--subset", choices=["probes", "frozen", "sign", "held"])
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.source and not args.subset:
        p.error("Choose one subset for import")
    for s in ([args.subset] if args.subset else ["probes", "frozen", "sign", "held"]):
        report(s, args.weights, args.output, args.source)
