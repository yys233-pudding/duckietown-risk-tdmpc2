"""Generate a shared fixed replay without using any trained weights."""

import argparse
from pathlib import Path
import numpy as np
import yaml
from scripts.lane_data import (
    TRAIN,
    TAGS,
    spawn_roadside_apriltag_signs,
    _spawn_custom_layout,
)
from envs import make_duckietown_env, PIDWarmstartPolicy
from train import set_seed


def collect(name, count, folder, seed_base=8100):
    seed = seed_base + TRAIN.index(name)
    set_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    cfg["env"].update(
        stage=3 if name in ("4way", "udem1_empty") else 2,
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
    env.H = env.W = 128
    sim = env.base_env
    straight = [
        tuple(t["coords"]) for t in sim.drivable_tiles if t["kind"] == "straight"
    ]
    steps = ep = 0
    data = []
    while steps < count:
        for attempt in range(50):
            sim.seed(seed * 10000 + ep * 50 + attempt)
            img, vec, info = env.reset()
            rng.shuffle(straight)
            layout = [
                (c, int(rng.integers(2)), rng.choice(["cone", "duckie"]))
                for c in straight[
                    : max(2, round(len(straight) * rng.uniform(0.22, 0.55)))
                ]
            ]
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
        teacher = PIDWarmstartPolicy()
        for i in range(min(count - steps, 240)):
            expert = teacher.act(gt, vec)
            action = expert.copy()
            if expert[0] > 0:
                action += rng.normal(0, 0.25 if ep % 3 == 2 else 0.045, 2)
                action = np.clip(action, [0.0, -1.0], [1.0, 1.0]).astype(np.float32)
            obs, nvec, r, c, done, info = env.step(action)
            data.append(
                (
                    img[-3:].copy(),
                    vec,
                    env._pack_aux_gt(gt),
                    action,
                    expert,
                    r,
                    c,
                    done,
                    ep,
                )
            )
            img, vec, gt = obs, nvec, info["gt"]
            steps += 1
            if done:
                break
        # A sentinel avoids training across reset; timeouts bootstrap from real successors.
        data.append(
            (
                img[-3:].copy(),
                vec,
                env._pack_aux_gt(gt),
                np.zeros(2),
                np.zeros(2),
                0.0,
                0.0,
                False,
                ep,
            )
        )
        ep += 1
        if ep % 5 == 0:
            print(name, steps, ep, flush=True)
    env.close()
    folder.mkdir(parents=True, exist_ok=True)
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
    np.savez(folder / f"{name}.npz", **arrays)
    print(name, steps, ep, int(arrays["dones"].sum()), "terminals")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("map", choices=TRAIN)
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--out", type=Path, default=Path("runs/ablation/data"))
    p.add_argument("--seed-base", type=int, default=8100)
    args = p.parse_args()
    collect(args.map, args.steps, args.out, args.seed_base)
