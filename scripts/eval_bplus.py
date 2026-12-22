"""Fixed B+ checkpoints. Audit STOP visibility without feeding projections to control."""

import argparse
import json
from pathlib import Path
import torch
from scripts.eval_joint import Controller, SEEDS, config
from scripts.sign_trials import Audit
from scripts.eval_unseen_obs_apriltag import MAP_BENCHMARKS, run_map_benchmark


def evaluate(args):
    spec = next(s for s in MAP_BENCHMARKS if s["map_name"] == args.map)
    controller = Controller("B+", args.seed, Path("weights/joint"))
    root = args.out / args.mode / str(args.seed) / args.map
    root.mkdir(exist_ok=True, parents=True)
    opt = "calibrated"
    if args.mode in ("turn", "both", "route"):
        from models.junction import JunctionRecovery

        controller.recovery = JunctionRecovery()
    elif args.mode not in ("base", "wide"):
        raise ValueError(args.mode)
    for packet in args.packets:
        out = root / f"{packet}.json"
        if out.exists():
            raise FileExistsError(out)
        if args.mode in ("route", "both"):
            from scripts.stop_trial import StopTrial

            trial = StopTrial(opt, root, args.capture, active=args.mode == "route")
        elif args.mode == "wide":
            from scripts.bplus_camera import WideAudit

            trial = WideAudit(opt, root, args.capture)
        else:
            trial = Audit(opt, root, args.capture)
        result = run_map_benchmark(
            spec,
            config(),
            str(controller.path),
            torch.device("cpu"),
            "policy",
            3,
            root,
            seed=packet,
            shared_red=True,
            turn_brake=True,
            joint=controller,
            sign_trial=trial,
        )
        result.update(
            variant=args.mode,
            training_seed=args.seed,
            packet=packet,
            sensor=getattr(trial, "camera_width", 480),
            arm="B+",
        )
        tmp = out.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
        )
        tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map")
    p.add_argument("mode")
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument(
        "--packets", nargs="+", type=int, default=[701, 1901, 2601, 5701, 6701]
    )
    p.add_argument("--out", type=Path, default=Path("runs/bplus"))
    p.add_argument("--capture", action="store_true")
    torch.set_num_threads(1)
    evaluate(p.parse_args())
