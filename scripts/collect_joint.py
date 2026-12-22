"""Static obstacle training scenes with a pose-labelled preview at each transition."""

import argparse
import math
from pathlib import Path
import numpy as np
import torch
import yaml
from scripts.lane_data import (
    TRAIN,
    TAGS,
    curves,
    spawn_roadside_apriltag_signs,
    _spawn_custom_layout,
)
from models.lane_recovery import LaneRecovery
from envs import make_duckietown_env
from train import set_seed


class Route:
    """Match the current directed lane to the stitched centerlines used by LanePreview."""

    def __init__(self, sim):
        self.routes = curves(sim)
        self.x = np.stack([r[0][:80] for r in self.routes])
        self.t = np.stack([r[2][:80] for r in self.routes])
        self.tile = sim.road_tile_size

    def labels(self, sim, occupied):
        a = sim.cur_angle
        heading = np.array([math.cos(a), -math.sin(a)])
        left = np.array([heading[1], -heading[0]])
        pos = sim.cur_pos[[0, 2]]
        err = np.square(self.x - pos).sum(2)
        score = err + 0.115 * (1 - self.t @ heading)
        route, j = np.unravel_index(score.argmin(), score.shape)
        path, arc, tangent, ids, keys = self.routes[route]
        u = tangent[j]
        # Positive d is right of center. Positive phi requires positive steering.
        d = (pos - path[j]) @ np.array([-u[1], u[0]])
        phi = math.atan2(u @ left, u @ heading)
        at = np.minimum(
            np.searchsorted(arc, arc[j] + np.array([0.19, 0.31, 0.44])), len(path) - 1
        )
        lateral = (path[at] - pos) @ left
        parallel = tangent[at] @ heading
        gaps = [2.0, 2.0]
        for k, idx in enumerate(ids):
            coord, lane, kind = keys[idx]
            mid = k * 80 + 40
            distance = arc[mid] - arc[j]
            if kind != "straight" or not 0.12 < distance < 0.92:
                continue
            for other in (0, 1):
                if (coord, lane ^ other) not in occupied:
                    continue
                v = tangent[mid]
                delta = (
                    path[mid] - pos + other * 0.4 * self.tile * np.array([v[1], -v[0]])
                )
                fwd = delta @ heading
                if fwd > 0.1 and abs(delta @ left) < 0.68 * fwd + 0.038:
                    gaps[other] = min(gaps[other], distance)
        return np.array([d, phi, *lateral, *parallel, *gaps], np.float32)


def expert_input(y):
    gaps = y[8:]
    return torch.from_numpy(
        np.r_[y[:8], np.where(gaps < 1, 12.0, -12.0), 1 - gaps].astype(np.float32)
    )


def collect(name, count, out):
    seed = 23500 + TRAIN.index(name)
    set_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    cfg["env"].update(
        stage=3 if name in ("udem1_empty", "4way") else 2,
        train_maps=[name],
        map_name=name,
        sim_seed=seed,
        domain_rand=False,
        dynamics_rand=False,
        randomize_obstacles=False,
        camera_height=480,
        camera_width=480,
        max_episode_steps=600,
    )
    env = make_duckietown_env(cfg, False)
    env.H = env.W = 64
    sim = env.base_env
    env.reset()
    route = Route(sim)
    straight = [
        tuple(t["coords"]) for t in sim.drivable_tiles if t["kind"] == "straight"
    ]
    steps = ep = 0
    data = []
    while steps < count:
        for attempt in range(50):
            sim.seed(seed * 10000 + ep * 50 + attempt)
            env.reset()
            rng.shuffle(straight)
            layout = [
                (c, int(rng.integers(2)), rng.choice(["cone", "duckie"]))
                for c in straight[
                    : max(2, round(len(straight) * rng.uniform(0.22, 0.6)))
                ]
            ]
            occupied = {(c, lane) for c, lane, _ in layout}
            _spawn_custom_layout(env, layout)
            signs = [
                (c, lane, *TAGS[int(rng.integers(4))])
                for c in straight
                if rng.random() < 0.42
                for lane in (0, 1)
            ]
            spawn_roadside_apriltag_signs(env, signs)
            rgb = sim.render_obs()
            gt = env._extract_gt_state(rgb, {})
            if (
                gt["obs_dist"] > 0.72
                and not gt["off_road"]
                and abs(gt["d"]) < 0.11
                and abs(gt["phi"]) < 0.32
            ):
                break
        else:
            raise RuntimeError(name)
        env._frames.clear()
        env._frames.extend([env._frame_to_chw(rgb)] * 4)
        img, vec = env._build_obs()
        teacher = LaneRecovery()
        y = route.labels(sim, occupied)
        for i in range(min(count - steps, 240)):
            expert = np.array(
                teacher.follow(expert_input(y), rgb, vec, None, 1.0), np.float32
            )
            action = expert.copy()
            if expert[0] > 0:
                action += rng.normal(0, [0.05, [0.04, 0.12, 0.25][ep % 3]])
                action = np.clip(action, [0, -1], [1, 1]).astype(np.float32)
            obs, nvec, r, c, done, info = env.step(action)
            data.append((img[-3:].copy(), vec, y, action, expert, r, c, done, ep))
            img, vec, rgb = obs, nvec, info["rgb"]
            y = route.labels(sim, occupied)
            steps += 1
            if done:
                break
        data.append(
            (img[-3:].copy(), vec, y, np.zeros(2), np.zeros(2), 0.0, 0.0, False, ep)
        )
        ep += 1
        if ep % 5 == 0:
            print(name, steps, ep, flush=True)
    env.close()
    out.mkdir(exist_ok=True, parents=True)
    fields = (
        "frames vecs aux_gts actions expert_actions rewards costs dones episode".split()
    )
    arrays = {
        k: np.asarray(
            v,
            dtype=(
                np.uint8
                if k == "frames"
                else np.int32 if k == "episode" else np.float32
            ),
        )
        for k, v in zip(fields, zip(*data))
    }
    np.savez(out / f"{name}.npz", **arrays)
    print(name, steps, ep, int(arrays["dones"].sum()), "terminals", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map", choices=TRAIN)
    p.add_argument("--out", type=Path, default=Path("runs/joint/data"))
    p.add_argument("--steps", type=int, default=6000)
    args = p.parse_args()
    collect(args.map, args.steps, args.out)
