"""Run pre-specified matched ablations of v9 and fixed-replay learners."""

import argparse
import json
import hashlib
from pathlib import Path
import torch
import yaml

BASE = "weights/obstag_v2_candidate_128.pt"
PREVIEW = "weights/lane_preview_64.pt"
SEEDS = (701, 1901, 2601)
LEARNERS = ("bc", "sac", "free", "wm")
RELEASED = ("pursuit", "policy", "policy+", "mppi", "mppi+")


def settings(arm, folder):
    hybrid = arm.endswith("+") or arm == "pursuit"
    key = arm.rstrip("+")
    mode = key if key in ("mppi", "pursuit") else "policy"
    actor = key not in ("policy", "mppi", "pursuit")
    ckpt = str(folder / (key + ".pt")) if actor else (BASE if mode != "pursuit" else "")
    if actor and key.split("_")[0] not in (*LEARNERS, "random"):
        raise ValueError(arm)
    return dict(
        ckpt_path=ckpt,
        mode=mode,
        preview=PREVIEW if hybrid else None,
        turn_brake=True,
        shared_red=True,
        actor_only=actor,
    )


def main():
    from scripts.eval_unseen_obs_apriltag import MAP_BENCHMARKS, run_map_benchmark

    parser = argparse.ArgumentParser()
    parser.add_argument("map", choices=[s["map_name"] for s in MAP_BENCHMARKS])
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--weights", type=Path, default=Path("runs/ablation/weights"))
    parser.add_argument("--out", type=Path, default=Path("runs/ablation/eval"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    spec = next(s for s in MAP_BENCHMARKS if s["map_name"] == args.map)
    for arm in args.arms:
        options = settings(arm, args.weights)
        dest = args.out / arm
        dest.mkdir(exist_ok=True, parents=True)
        for seed in SEEDS:
            target = dest / f"{args.map}_{seed}.json"
            if target.exists():
                if not args.resume:
                    raise FileExistsError(target)
                case = json.loads(target.read_text())
                expected = dict(
                    arm=arm,
                    map_name=args.map,
                    config=cfg,
                    protocol="ObsTag-v2",
                    shared_red=True,
                    turn_brake=True,
                    mode=options["mode"],
                    actor_only=options["actor_only"],
                )
                for key, path in (
                    ("checkpoint_sha256", options["ckpt_path"]),
                    ("preview_sha256", options["preview"]),
                ):
                    expected[key] = (
                        hashlib.sha256(Path(path).read_bytes()).hexdigest()
                        if path
                        else None
                    )
                if any(case[k] != v for k, v in expected.items()) or [
                    e["seed"] for e in case["episodes"]
                ] != [seed + 41 * i for i in range(3)]:
                    raise ValueError(f"Different run {target}")
                continue
            report = run_map_benchmark(
                spec,
                cfg,
                device=torch.device("cpu"),
                out_dir=dest,
                seed=seed,
                n_eps=3,
                **options,
            )
            report["arm"] = arm
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
            tmp.replace(target)


if __name__ == "__main__":
    main()
