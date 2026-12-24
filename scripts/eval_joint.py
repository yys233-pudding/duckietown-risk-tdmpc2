"""Five matched controllers and three shared-head pure-pursuit readouts."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import torch

from models import RiskAwareTDMPC2Agent
from models.lane_recovery import LaneRecovery
from scripts.ablation_eval import SEEDS as PACKETS
from scripts.train_joint import SEEDS, UPDATES, WEIGHTS, config, preview

ARMS = ("A", "B", "C", "D", "E", "B+", "D+", "E+")


def source(arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError((arm, seed))
    return f"{'D' if arm[0]=='E' else arm[0]}_{seed}"


def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class Controller:
    def __init__(self, arm, seed, folder):
        self.key = source(arm, seed)
        self.mode = "mppi" if arm.startswith("E") else "policy"
        self.path = folder / f"{self.key}.pt"
        self.sha = fingerprint(self.path)
        meta = json.loads(self.path.with_suffix(".json").read_text())
        cfg = config()
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if (
            self.sha != meta["sha256"]
            or meta["config"] != cfg
            or state["key"] != self.key
            or state["steps"] != UPDATES
        ):
            raise ValueError(self.key)
        self.agent = RiskAwareTDMPC2Agent(cfg, torch.device("cpu"))
        self.recovery = LaneRecovery() if arm.endswith("+") else None
        needed = ["encoder", "policy"]
        if self.recovery:
            needed.append("aux_head")
        if self.mode == "mppi":
            needed.extend(
                ["dynamics_ensemble", "qs", "cost_qs", "reward_head", "cost_head"]
            )
        for k in needed:
            getattr(self.agent.model, k).load_state_dict(state["model"][k])
        self.agent.model.eval()

    @torch.no_grad()
    def infer(self, img, vec):
        x = torch.from_numpy(img).unsqueeze(0).float() / 255.0
        vt = torch.from_numpy(vec).unsqueeze(0).float()
        net = self.agent.model
        z = net.encode(x, vt, augment=False)
        pred = preview(net.aux_predict(z))[0] if self.recovery else None
        if self.mode == "mppi":
            a, plan = self.agent.plan_from_latent(z, vt, True)
        else:
            a = net.pi(z, deterministic=True)[0][0].numpy()
            plan = {}
        return a, plan, pred


def run(args):
    from scripts.eval_unseen_obs_apriltag import MAP_BENCHMARKS, run_map_benchmark

    spec = next(s for s in MAP_BENCHMARKS if s["map_name"] == args.map)
    for seed in args.seeds:
        for arm in args.arms:
            key = source(arm, seed)
            if args.wait:
                while not (args.weights / f"{key}.json").exists():
                    if "Traceback" in Path("runs/joint/training.log").read_text():
                        raise RuntimeError("Training failed")
                    time.sleep(10)
            controller = Controller(arm, seed, args.weights)
            folder = args.out / f"{arm}_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            print("Running", args.map, arm, seed, flush=True)
            for packet in PACKETS:
                path = folder / f"{args.map}_{packet}.json"
                match = dict(
                    arm=arm,
                    training_seed=seed,
                    packet=packet,
                    source=key,
                    checkpoint_sha256=controller.sha,
                    mode=controller.mode,
                    config=config(),
                    shared_red=True,
                    turn_brake=True,
                    map_name=args.map,
                    protocol="ObsTag-v2",
                    camera="calibrated75",
                    shared_head=bool(controller.recovery),
                )
                if args.resume and path.exists():
                    old = json.loads(path.read_text())
                    if any(old[k] != v for k, v in match.items()) or [
                        x["seed"] for x in old["episodes"]
                    ] != [packet + i * 41 for i in range(3)]:
                        raise ValueError(f"Stale {path}")
                    continue
                if path.exists():
                    raise FileExistsError(path)
                case = run_map_benchmark(
                    spec,
                    config(),
                    str(controller.path),
                    torch.device("cpu"),
                    controller.mode,
                    3,
                    folder,
                    seed=packet,
                    shared_red=True,
                    turn_brake=True,
                    joint=controller,
                )
                for k, v in match.items():
                    if k in case and case[k] != v:
                        raise ValueError(k)
                    case[k] = v
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(case, separators=(",", ":"), allow_nan=False) + "\n"
                )
                tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument(
        "--arms",
        choices=ARMS,
        nargs="+",
        default=("D", "D+", "E", "B", "B+", "A", "C", "E+"),
    )
    p.add_argument("--out", type=Path, default=Path("runs/joint/eval"))
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--resume", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
