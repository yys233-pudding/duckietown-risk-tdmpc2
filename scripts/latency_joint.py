"""Measure single-observation model latency on identical real frame stacks, outside the simulator."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import time
from scripts.eval_joint import ARMS, Controller, SEEDS, fingerprint
from scripts.train_joint import WEIGHTS, FixedReplay
from train import set_seed


def export_inputs(path, folder):
    replay = FixedReplay(folder, holdout=3)
    # First 10 steps of each validation trajectory. No cross-episode histories.
    ep = replay.data["episode"]
    ids = np.concatenate(
        [replay.val[ep[replay.val] == e][:10] for e in np.unique(ep[replay.val])]
    )
    idx = np.maximum(ids[:, None] + np.arange(-3, 1), replay.first[ids, None])
    stacks = replay.data["frames"][idx].reshape(len(ids), 12, 64, 64)
    np.savez_compressed(
        path, images=stacks, vecs=replay.data["vecs"][ids], episode=ep[ids]
    )


def measure(path, weights, output):
    with np.load(path) as raw:
        x, v, ep = raw["images"], raw["vecs"], raw["episode"]
    tasks = [(arm, seed) for arm in ARMS for seed in SEEDS]
    np.random.default_rng(108).shuffle(tasks)
    rows = []
    for arm, seed in tasks:
        c = Controller(arm, seed, weights)
        set_seed(117)
        for i in range(12):
            c.infer(x[i], v[i])
        set_seed(337)
        timings = []
        for i in range(len(x)):
            if not i or ep[i] != ep[i - 1]:
                c.agent.reset_planner()
            start = time.perf_counter_ns()
            action, _, pred = c.infer(x[i], v[i])
            elapsed = time.perf_counter_ns() - start
            if not np.isfinite(action).all() or (
                pred is not None and not torch.isfinite(pred).all()
            ):
                raise ValueError(arm)
            timings.append(elapsed / 1e6)
        print(arm, seed, len(x), np.percentile(timings, [50, 95]), flush=True)
        for i, t in enumerate(timings):
            rows.append([arm, seed, i, t, c.sha])
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm", "training_seed", "frame", "model_ms", "checkpoint"])
        writer.writerows(rows)
    meta = dict(
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        inputs_sha256=fingerprint(path),
        csv_sha256=fingerprint(output),
    )
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--data", type=Path, default=Path("runs/joint/data"))
    p.add_argument("--inputs", type=Path, default=Path("results/joint/inputs.npz"))
    p.add_argument("--output", type=Path, default=Path("results/joint/latency.csv"))
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.export:
        args.inputs.parent.mkdir(exist_ok=True, parents=True)
        export_inputs(args.inputs, args.data)
    else:
        measure(args.inputs, args.weights, args.output)
