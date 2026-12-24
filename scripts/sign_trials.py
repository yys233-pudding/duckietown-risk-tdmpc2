"""Instrument ObsTag. Geometry is used after the action, exclusively for auditing."""

import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from perception.sim_stop import StopRecovery, WIDE, MODES, calibrated
from scripts.ablation_eval import settings
from scripts.eval_unseen_obs_apriltag import MAP_BENCHMARKS, run_map_benchmark


def projected_tag(sim, sign, width, height, fov=None):
    # daffy simulator gluPerspective, view, forward shift and pitch.
    a = sim.cur_angle
    fwd = np.array([math.cos(a), 0.0, -math.sin(a)])
    right = np.array([-fwd[2], 0.0, fwd[0]])
    eye = (
        sim.cur_pos
        + sim.cam_offset
        + np.array([0.0, sim.cam_height, 0.0])
        + 0.066 * fwd
    )
    normal = np.array([math.sin(sign.angle), 0.0, math.cos(sign.angle)])
    center = (
        sign.pos
        + 0.002 * normal
        + np.array([0.0, sign.bottom_y + sign.board_h * 0.25, 0.0])
    )
    if (eye - center) @ normal <= 0:
        return None
    side = sign.board_w * 184 / 256
    dx = side / 2 * np.array([normal[2], 0.0, -normal[0]])
    dy = np.array([0.0, side / 2, 0.0])
    p = np.array(
        [
            center + x * dx + y * dy - eye
            for x, y in [(-1, 1), (1, 1), (1, -1), (-1, -1)]
        ]
    )
    theta = math.radians(sim.cam_angle[0])
    z = p @ fwd
    depth = z * math.cos(theta) - p[:, 1] * math.sin(theta)
    if depth.min() < 0.04:
        return None
    factor = height / 2 / math.tan(math.radians((fov or sim.cam_fov_y) / 2)) / depth
    u = width / 2 + factor * (p @ right)
    v = height / 2 - factor * (p[:, 1] * math.cos(theta) + z * math.sin(theta))
    if u.min() < 0 or u.max() >= width or v.min() < 0 or v.max() >= height:
        return None
    return [
        round(float(x), 3)
        for x in (
            u.mean(),
            v.mean(),
            u.max() - u.min(),
            v.max() - v.min(),
            np.linalg.norm(center - eye),
        )
    ]


class Audit:
    def __init__(self, mode, root, capture):
        self.mode = mode
        self.root = root
        self.capture = capture

    def configure(self, detector):
        self.detector = detector
        if self.mode != "baseline":
            self.detector = calibrated(75)
        self.recovery = StopRecovery(self.mode)
        return self.detector

    def sense(self, sim, frame, dets, step):
        self.native = list(dets)
        self.sampled = bool(
            self.recovery.peripheral
            and step % 3 == 0
            and not any(d.label == "stop" for d in dets)
        )
        rgb = None
        if self.sampled:
            old = sim.cam_fov_y
            try:
                sim.cam_fov_y = WIDE
                rgb = sim.render_obs()
            finally:
                sim.cam_fov_y = old
            if self.capture:
                cv2.imwrite(str(self.frames / f"wide_{step}.png"), rgb[:, :, ::-1])
        return self.recovery.supplement(frame, dets, rgb, step)

    def reset(self, seed):
        self.recovery.reset()
        self.records = []
        self.seed = seed
        if self.capture:
            self.frames = self.root / str(seed)
            self.frames.mkdir(parents=True, exist_ok=True)

    def log(self, sim, rgb, dets, dec, arbiter, act, step):
        vis = [
            projected_tag(sim, obj, rgb.shape[1], rgb.shape[0])
            for obj in sim.objects
            if getattr(obj, "sign_type", None) == "stop"
        ]
        vis = [x for x in vis if x]
        stops = [
            [round(float(x), 3) for x in (*d.center, d.dist_m, d.area_px)]
            for d in dets
            if d.label == "stop"
        ]
        if self.capture and (vis or stops or step % 10 == 0):
            cv2.imwrite(str(self.frames / f"{step}.png"), rgb[:, :, ::-1])
        wide_vis = (
            [
                projected_tag(sim, obj, 480, 480, WIDE)
                for obj in sim.objects
                if getattr(obj, "sign_type", None) == "stop"
            ]
            if self.sampled
            else []
        )
        self.records.append(
            dict(
                step=step,
                wide_vis=[p for p in wide_vis if p],
                native=any(d.label == "stop" for d in self.native),
                wide=bool(self.recovery.extra),
                retry=bool(self.recovery.retry),
                source=self.recovery.source,
                sampled=self.sampled,
                projected=vis,
                stop=stops,
                mode=dec.action_mode,
                primary=dec.active_sign,
                cooldown=arbiter.stop_cooldown_counter,
                hold=arbiter.stop_hold_counter,
                zero=bool(np.all(act == 0)),
            )
        )

    def finish(self):
        path = self.root / f"{self.seed}.frames.json"
        path.write_text(json.dumps(self.records, separators=(",", ":")) + "\n")
        return dict(
            backend=self.detector.backend,
            inside=sum(bool(r["projected"]) for r in self.records),
            seen=sum(bool(r["stop"]) for r in self.records),
            closest=min((d[2] for r in self.records for d in r["stop"]), default=None),
            triggers=sum(r["hold"] == 1 for r in self.records),
            held=sum(r["mode"] == "STOP_2S" for r in self.records),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map")
    p.add_argument("mode", choices=MODES)
    p.add_argument("--out", type=Path, default=Path("runs/sign/eval"))
    p.add_argument("--seeds", type=int, nargs="+", default=[701, 1901, 2601])
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    spec = next(s for s in MAP_BENCHMARKS if s["map_name"] == args.map)
    root = args.out / args.mode / args.map
    root.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        out = root / f"{seed}.report.json"
        if out.exists():
            raise FileExistsError(out)
        trial = Audit(args.mode, root, args.capture)
        result = run_map_benchmark(
            spec,
            cfg,
            device=torch.device("cpu"),
            out_dir=root,
            seed=seed,
            n_eps=args.episodes,
            sign_trial=trial,
            **settings("policy+", Path(".")),
        )
        result["trial"] = args.mode
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(out)
        print([r["sign_audit"] for r in result["episodes"]])
