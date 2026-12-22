"""Generate pose-labelled training views. Only training maps are exposed here."""

import argparse
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

logging.disable(logging.WARNING)
from envs import make_duckietown_env
from scripts.demo_apriltag_closedloop import spawn_roadside_apriltag_signs
from scripts.eval_generalization import _spawn_custom_layout
from train import set_seed

TRAIN = ("loop_empty", "ETHZ_loop", "zigzag_dists", "4way", "udem1_empty")
TAGS = [(1, "stop"), (95, "duck-crossing"), (8, "4-way-intersect"), (6, "oneway-right")]


def curves(sim):
    # Stitch directed lanes by position and tangent, preferring straight crossings.
    lanes, keys = [], []
    for tile in sim.drivable_tiles:
        for index, cp in enumerate(tile["curves"]):
            t = np.linspace(0, 1, 81)[:, None]
            line = (
                np.hstack(
                    ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
                )
                @ cp[:, [0, 2]]
            )
            lanes.append(line)
            keys.append((tuple(tile["coords"]), index, tile["kind"]))
    lines = np.array(lanes)
    straight = np.linalg.norm(lines[:, -1] - lines[:, 0], axis=1)
    dirs = lines[:, 1] - lines[:, 0]
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    nxt = []
    for line in lines:
        end = line[-1] - line[-2]
        nxt.append(
            int(
                np.argmin(
                    np.linalg.norm(lines[:, 0] - line[-1], axis=1)
                    - 0.03 * straight
                    - 0.1 * dirs @ (end / np.linalg.norm(end))
                )
            )
        )
    routes = []
    for idx, (_, i, kind) in enumerate(keys):
        if "way" in kind and straight[idx] < sim.road_tile_size * 0.99:
            continue
        indices = [idx]
        for _ in range(5):
            indices.append(nxt[indices[-1]])
        path = np.concatenate([lines[k, :-1] for k in indices])
        ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
        if max(ds[:240]) > 0.06:
            continue
        arc = np.r_[0, np.cumsum(ds)]
        tangent = np.gradient(path, axis=0)
        tangent /= np.maximum(1e-8, np.linalg.norm(tangent, axis=1)[:, None])
        routes.append((path, arc, tangent, indices, keys))
    return routes


def collect(name, count, seed, folder, reuse=None):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    cfg["env"].update(
        stage=1,
        map_name=name,
        train_maps=[name],
        sim_seed=seed,
        domain_rand=False,
        dynamics_rand=False,
        camera_width=480,
        camera_height=480,
    )
    env = make_duckietown_env(cfg, mock=False)
    sim = env.base_env
    env.reset()
    routes = curves(sim)
    straight = [
        tuple(t["coords"]) for t in sim.drivable_tiles if t["kind"] == "straight"
    ]
    print(name, len(routes), len(straight), flush=True)
    views, targets = [], []
    old = np.load(reuse / f"{name}.npz") if reuse else None
    cached = old["views"] if reuse else None
    for n in range(count):
        if n % 120 == 0:
            rng.shuffle(straight)
            layout = [
                (c, int(rng.integers(2)), rng.choice(["cone", "duckie"]))
                for c in straight[
                    : max(2, round(len(straight) * rng.uniform(0.24, 0.65)))
                ]
            ]
            _spawn_custom_layout(env, layout)
            occupied = {(coord, lane) for coord, lane, _ in layout}
            signs = [
                (c, lane, *TAGS[int(rng.integers(4))])
                for c in straight
                if rng.random() < 0.45
                for lane in (0, 1)
            ]
            spawn_roadside_apriltag_signs(env, signs)
        path, arc, tangents, indices, keys = routes[int(rng.integers(len(routes)))]
        j = int(rng.integers(80))
        d = (
            rng.uniform(-0.305, 0.129)
            if rng.random() < 0.65
            else rng.normal(-0.03, 0.055)
        )
        phi = float(np.clip(rng.normal(0, 0.27), -0.72, 0.72))
        u = tangents[j]
        pos = path[j] + d * np.array([-u[1], u[0]])
        sim.cur_angle = -math.atan2(u[1], u[0]) - phi
        sim.cur_pos = np.array([pos[0], 0.0, pos[1]])
        left = np.array([-math.sin(sim.cur_angle), -math.cos(sim.cur_angle)])
        at = np.searchsorted(arc, arc[j] + np.array([0.19, 0.31, 0.44]))
        at = np.minimum(at, len(path) - 1)
        lateral = (path[at] - pos) @ left
        parallel = tangents[at] @ np.array(
            [math.cos(sim.cur_angle), -math.sin(sim.cur_angle)]
        )
        # Label both lanes along the route. Drop obstacles outside the camera
        # frustum to avoid training a turn on an invisible object behind a corner.
        gaps = [2.0, 2.0]
        for k, idx in enumerate(indices):
            coord, lane, kind = keys[idx]
            if kind != "straight":
                continue
            mid = 80 * k + 40
            distance = arc[mid] - arc[j]
            if not 0.12 < distance < 0.92:
                continue
            for other in (0, 1):
                if (coord, lane ^ other) not in occupied:
                    continue
                tangent = tangents[mid]
                delta = (
                    path[mid]
                    - pos
                    + other
                    * 0.4
                    * sim.road_tile_size
                    * np.array([tangent[1], -tangent[0]])
                )
                forward = delta @ np.array(
                    [math.cos(sim.cur_angle), -math.sin(sim.cur_angle)]
                )
                if forward > 0.10 and abs(delta @ left) < 0.68 * forward + 0.038:
                    gaps[other] = min(gaps[other], distance)
        if cached is None or n % 500 == 0:
            view = cv2.resize(sim.render_obs(), (64, 64), interpolation=cv2.INTER_AREA)
            if cached is not None:
                np.testing.assert_array_equal(view, cached[n])
        else:
            view = cached[n]
        views.append(view)
        targets.append([d, phi, *lateral, *parallel, *gaps])
        if n % 1000 == 999:
            print(name, n + 1, flush=True)
    if old is not None:
        np.testing.assert_array_equal(
            old["targets"][:, :8], np.array(targets, np.float32)[:, :8]
        )
    env.close()
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / f"{name}.npz",
        views=np.array(views),
        targets=np.array(targets, np.float32),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=TRAIN)
    parser.add_argument("--count", type=int, default=7200)
    parser.add_argument("--out", type=Path, default=Path("runs/lane/labels"))
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    collect(args.name, args.count, 1250 + TRAIN.index(args.name), args.out, args.reuse)
