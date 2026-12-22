"""Main training & evaluation entrypoint for Duckietown (daffy) Risk-Aware TD-MPC2.

Examples:
  # 1. Fast local dry-run without OpenGL/gym-duckietown (verify shapes, loss & MPPI)
  python train.py --mock --stage 4 --total_steps 600 --warmstart_steps 150 --pretrain_updates 10

  # 2. Real Duckietown (daffy) Stage 1 (lane following) on Colab / local
  python train.py --stage 1 --save_dir /content/drive/MyDrive/duckie_runs/stage1

  # 3. Continue into Stage 2/3/4 from previous stage checkpoint (Curriculum Learning)
  python train.py --stage 2 --resume /content/drive/MyDrive/duckie_runs/stage1/latest.pt \
      --save_dir /content/drive/MyDrive/duckie_runs/stage2
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

from buffers import SequenceReplayBuffer
from scripts.benchmark_metrics import PassCounter
from envs import PIDWarmstartPolicy, make_duckietown_env
from envs.duckietown_risk_wrapper import STAGE_DEFAULT_MAPS
from models import RiskAwareTDMPC2Agent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def maybe_start_xvfb(use_xvfb: bool):
    if not use_xvfb:
        return None
    try:
        from pyvirtualdisplay import Display

        disp = Display(visible=0, size=(1400, 900))
        disp.start()
        os.environ["DISPLAY"] = f":{disp.display}"
        print(f"[INFO] Started Xvfb virtual display on DISPLAY=:{disp.display}")
        return disp
    except Exception as exc:
        print(f"[WARN] Failed to start pyvirtualdisplay ({exc}); continuing without it.")
        return None


def _annotate_frame(rgb: np.ndarray, text: str, top_down: np.ndarray | None = None) -> np.ndarray:
    try:
        import cv2

        front = cv2.resize(rgb, (336, 336), interpolation=cv2.INTER_NEAREST)
        if top_down is not None:
            td = cv2.resize(top_down, (336, 336), interpolation=cv2.INTER_AREA)
            body = np.hstack([front, td])
            w_bar = 672
        else:
            body = front
            w_bar = 336
        bar = np.zeros((32, w_bar, 3), dtype=np.uint8)
        cv2.putText(bar, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([bar, body])
    except Exception:
        return rgb


def save_eval_video(frames: list[np.ndarray], out_path: Path, fps: int = 15) -> None:
    if not frames:
        return
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(out_path), frames, fps=fps)
        print(f"[INFO] Saved evaluation video to {out_path}", flush=True)
    except Exception as exc:
        print(f"[WARN] Could not save video ({exc}). Install imageio[ffmpeg] to enable video export.", flush=True)


def evaluate(
    env,
    agent: RiskAwareTDMPC2Agent,
    num_episodes: int,
    record_video_path: Path | None = None,
    fps: int = 15,
) -> Dict[str, float]:
    ep_returns = []
    ep_costs = []
    ep_lengths = []
    collisions = 0
    off_roads = 0
    stop_violations = 0
    lat_errors = []
    plan_times_ms = []
    ep_overtakes_list = []
    ep_dists = []
    ep_laps_list = []
    ep_successes = 0
    best_frames: list[np.ndarray] = []
    best_ep_score = -1e9
    stage = int(getattr(env, "stage", 1))

    for ep in range(num_episodes):
        img, vec, info = env.reset()
        agent.reset_planner()
        done = False
        ep_ret = 0.0
        ep_cost = 0.0
        steps = 0
        dist_m = 0.0
        laps = 0.0
        had_collision = False
        had_off_road = False
        had_stop_viol = False
        counter = PassCounter(getattr(env.base_env, "objects", []))
        stopped = False
        ep_overtakes = 0
        ep_frames: list[np.ndarray] = []

        if record_video_path is not None and "rgb" in info:
            td = env.render_top_down() if hasattr(env, "render_top_down") else None
            ep_frames.append(_annotate_frame(info["rgb"], f"ep={ep} t=0 reset", top_down=td))

        while not done:
            t0 = time.perf_counter()
            action, plan_info = agent.act(img, vec, eval_mode=True)
            plan_times_ms.append((time.perf_counter() - t0) * 1000.0)

            img, vec, reward, cost, done, info = env.step(action)
            ep_ret += reward
            ep_cost += cost
            steps += 1
            dist_m = float(info.get("dist_traveled", 0.0))
            laps = float(info.get("laps", 0.0))
            lat_errors.append(abs(info["gt"]["d"]))
            is_blk = bool(info["gt"].get("has_blocking_obs", False))
            if counter.objects:
                ep_overtakes = counter.update(env.base_env.cur_pos, env.base_env.cur_angle, info["collision"])
            stopped |= bool(info["stop_completed"])
            had_collision = had_collision or info["collision"]
            had_off_road = had_off_road or info["off_road"]
            had_stop_viol = had_stop_viol or info["run_stop_line"]

            if record_video_path is not None and "rgb" in info:
                td = env.render_top_down() if hasattr(env, "render_top_down") else None
                blk_tag = " PASS" if is_blk else ""
                hud = (
                    f"t={steps} lap={laps:.2f} v={vec[0]:.2f} d={info['gt']['d']:+.2f} "
                    f"OT={ep_overtakes} rsk={plan_info['min_pred_risk']:.2f}{blk_tag}"
                )
                ep_frames.append(_annotate_frame(info["rgb"], hud, top_down=td))

        # Strict Full-Lap Success Judgment:
        # Must complete >= 1.00 FULL 360-DEGREE LAP around the track with 0 collision, 0 curb breach, and >=2 overtakes (S2/S4)!
        req_ot = 2 if stage in (2, 4) else 0
        ep_success = (
            (not had_collision)
            and (not had_off_road)
            and (not had_stop_viol)
            and (laps >= 1.00)
            and (ep_overtakes >= req_ot)
            and (stage != 3 or stopped)
        )
        ep_successes += int(ep_success)
        ep_returns.append(ep_ret)
        ep_costs.append(ep_cost)
        ep_lengths.append(steps)
        ep_dists.append(dist_m)
        ep_laps_list.append(laps)
        ep_overtakes_list.append(ep_overtakes)
        collisions += int(had_collision)
        off_roads += int(had_off_road)
        stop_violations += int(had_stop_viol)

        # Strongly prioritize verified FULL-LAP SUCCESS episodes for showcase video export
        ep_score = (
            800.0 * int(ep_success)
            + 200.0 * laps
            + ep_ret
            + 40.0 * ep_overtakes
            - 250.0 * int(had_collision)
            - 250.0 * int(had_off_road)
        )
        if record_video_path is not None and ep_score > best_ep_score:
            best_ep_score = ep_score
            best_frames = ep_frames

    if record_video_path is not None and best_frames:
        save_eval_video(best_frames, record_video_path, fps=fps)

    return {
        "eval_return": float(np.mean(ep_returns)),
        "eval_cost": float(np.mean(ep_costs)),
        "eval_len": float(np.mean(ep_lengths)),
        "eval_dist": float(np.mean(ep_dists)) if ep_dists else 0.0,
        "eval_laps": float(np.mean(ep_laps_list)) if ep_laps_list else 0.0,
        "success_rate": ep_successes / max(1, num_episodes),
        "avg_overtakes": float(np.mean(ep_overtakes_list)) if ep_overtakes_list else 0.0,
        "collision_rate": collisions / max(1, num_episodes),
        "off_road_rate": off_roads / max(1, num_episodes),
        "stop_viol_rate": stop_violations / max(1, num_episodes),
        "lat_rmse": float(np.sqrt(np.mean(np.square(lat_errors)))) if lat_errors else 0.0,
        "plan_ms": float(np.mean(plan_times_ms)) if plan_times_ms else 0.0,
    }


def collect_warmstart_data(
    env,
    buffer: SequenceReplayBuffer,
    num_steps: int,
) -> None:
    """Collect 50% clean PID + 50% noisy risky edge trajectories so Risk Head sees hazards early."""
    pid = PIDWarmstartPolicy()
    label_pid = PIDWarmstartPolicy()
    collected = 0
    ep_idx = 0
    # Under DR / Multi-Map / Dynamics-Rand, cap warmstart episodes at 180 steps so 12k steps span ~67 diverse worlds!
    multi_world = (
        bool(getattr(env, "domain_rand", False))
        or bool(getattr(env, "dynamics_rand", False))
        or bool(getattr(env, "randomize_obstacles", False))
        or len(getattr(env, "train_maps", [])) > 1
    )
    ws_ep_cap = 180 if multi_world else 10000
    while collected < num_steps:
        img, vec, info = env.reset()
        pid.reset_state()
        label_pid.reset_state()
        done = False
        ep_steps = 0
        # 67% clean safe overtaking demonstrations + 33% noisy hazard-exploring rollouts
        noise_std = 0.04 if (ep_idx % 3 != 2) else 0.30
        while not done and collected < num_steps and ep_steps < ws_ep_cap:
            expert_act = label_pid.act(info["gt"], vec=vec, noise_std=0.0)
            action = pid.act(info["gt"], vec=vec, noise_std=noise_std)
            next_img, next_vec, reward, cost, done, next_info = env.step(action)
            ep_steps += 1
            trunc_done = done or (ep_steps >= ws_ep_cap) or collected + 1 == num_steps
            buffer.add(
                img=img,
                vec=vec,
                action=action,
                reward=reward,
                cost=cost,
                aux_gt=info["aux_gt"],
                done=trunc_done,
                final_obs=(next_img, next_vec, next_info["aux_gt"]),
                expert_action=expert_act,
            )
            img, vec, info = next_img, next_vec, next_info
            collected += 1
        ep_idx += 1
    print(f"[INFO] Collected {collected} warm-start steps across {ep_idx} episodes (buffer size={len(buffer)}).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Risk-Aware TD-MPC2 for Duckietown (daffy)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--stage", type=int, default=None, choices=[1, 2, 3, 4])
    parser.add_argument("--map_name", type=str, default=None)
    parser.add_argument("--train_maps", type=str, default=None, help="Comma-separated list of maps for multi-map generalization training")
    parser.add_argument("--dynamics_rand", action="store_true", help="Enable actuator dynamics & gain/trim randomization")
    parser.add_argument("--randomize_obstacles", action="store_true", help="Randomize staggered obstacle tiles & kinds on every reset")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume or transfer from")
    parser.add_argument("--transfer", action="store_true", help="Transfer weights from a previous stage (resets Lagrange & optimizer)")
    parser.add_argument("--update_every", type=int, default=None)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--warmstart_steps", type=int, default=None)
    parser.add_argument("--pretrain_updates", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--eval_episodes", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--xvfb", action="store_true", help="Start Xvfb virtual display (required on Colab/headless Linux)")
    parser.add_argument("--mock", action="store_true", help="Run pure-NumPy mock Duckietown env without OpenGL")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    # Apply CLI overrides
    if args.stage is not None:
        cfg["env"]["stage"] = args.stage
        if args.map_name is None:
            cfg["env"]["map_name"] = STAGE_DEFAULT_MAPS[args.stage]
    if args.map_name is not None:
        cfg["env"]["map_name"] = args.map_name
    if args.train_maps is not None:
        cfg["env"]["train_maps"] = [m.strip() for m in args.train_maps.split(",") if m.strip()]
    if args.dynamics_rand:
        cfg["env"]["dynamics_rand"] = True
    if args.randomize_obstacles:
        cfg["env"]["randomize_obstacles"] = True
    if args.device is not None:
        cfg["device"] = args.device
    if args.save_dir is not None:
        cfg["train"]["save_dir"] = args.save_dir
    if args.update_every is not None:
        cfg["train"]["update_every"] = args.update_every
    if args.total_steps is not None:
        cfg["train"]["total_steps"] = args.total_steps
    if args.warmstart_steps is not None:
        cfg["train"]["warmstart_steps"] = args.warmstart_steps
    if args.pretrain_updates is not None:
        cfg["train"]["pretrain_updates"] = args.pretrain_updates
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.eval_every is not None:
        cfg["train"]["eval_every"] = args.eval_every
    if args.eval_episodes is not None:
        cfg["train"]["eval_episodes"] = args.eval_episodes
    if args.save_every is not None:
        cfg["train"]["save_every"] = args.save_every

    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["device"])
    save_dir = Path(cfg["train"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    disp = maybe_start_xvfb(args.xvfb and not args.mock)

    print(
        f"[INFO] Device={device} | Stage={cfg['env']['stage']} | Map={cfg['env']['map_name']} "
        f"| Mock={args.mock} | SaveDir={save_dir}"
    )

    # Reuse a single DuckietownEnv OpenGL context for both training and evaluation (prevents Pyglet dual-context crashes)
    env = make_duckietown_env(cfg, mock=args.mock)
    eval_env = env

    img_shape = (3 * int(cfg["env"]["frame_stack"]), int(cfg["env"]["camera_height"]), int(cfg["env"]["camera_width"]))
    buffer = SequenceReplayBuffer(
        capacity=int(cfg["train"]["buffer_capacity"]),
        img_shape=img_shape,
        vec_dim=int(cfg["model"]["vec_dim"]),
        action_dim=int(cfg["model"]["action_dim"]),
        aux_dim=int(cfg["model"]["aux_dim"]),
    )

    agent = RiskAwareTDMPC2Agent(cfg, device=device)
    param_count = sum(p.numel() for p in agent.model.parameters()) / 1e6
    print(f"[INFO] Risk-Aware TD-MPC2 initialized ({param_count:.2f}M parameters).")

    start_step = 0
    if args.resume:
        start_step = agent.load(args.resume, reset_lagrange=args.transfer)
        print(f"[INFO] Loaded checkpoint from {args.resume} (previous step={start_step}, transfer={args.transfer}).", flush=True)

    # Phase 1: Warm-start data collection (safe PID + noisy hazardous exploration)
    warmstart_steps = int(cfg["train"]["warmstart_steps"])
    if warmstart_steps > 0:
        collect_warmstart_data(env, buffer, warmstart_steps)

    # Phase 2: Offline pre-training on warm-start buffer (with safe-demo BC warmup for Policy Prior)
    batch_size = int(cfg["train"]["batch_size"])
    horizon = int(cfg["train"]["horizon"])
    pretrain_updates = int(cfg["train"]["pretrain_updates"])
    w_bc_pretrain = float(cfg["train"].get("w_bc_pretrain", 2.0))
    if pretrain_updates > 0 and len(buffer) > horizon + 2:
        t0 = time.perf_counter()
        metrics = {}
        for u in range(1, pretrain_updates + 1):
            batch = buffer.sample(batch_size=batch_size, horizon=horizon, device=device)
            metrics = agent.update(batch, bc_weight=w_bc_pretrain)
            if u % max(1, pretrain_updates // 5) == 0 or u == pretrain_updates:
                print(
                    f"[PRETRAIN {u}/{pretrain_updates}] "
                    f"wm={metrics['loss_wm']:.3f} cons={metrics['loss_cons']:.4f} "
                    f"cost={metrics['loss_cost']:.3f} aux={metrics['loss_aux']:.3f} "
                    f"lag={metrics['lagrange']:.2f}"
                )
        print(f"[INFO] Offline pre-training finished in {time.perf_counter() - t0:.1f}s.")

    # Phase 3: Online Risk-Aware MPPI + DAgger interaction + World Model updates
    total_steps = int(cfg["train"]["total_steps"])
    eval_every = int(cfg["train"]["eval_every"])
    save_every = int(cfg["train"]["save_every"])
    update_every = max(1, int(cfg["train"].get("update_every", 1)))
    w_bc_online = float(cfg["train"].get("w_bc_online", 2.5))
    teacher_pid = PIDWarmstartPolicy()
    best_score = -1e9
    train_metrics = None

    img, vec, info = env.reset()
    agent.reset_planner()
    ep_return = 0.0
    ep_cost = 0.0
    ep_len = 0
    ep_count = 0
    t_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        # Compute privileged teacher DAgger recovery label at the EXACT student-visited state (test time uses ZERO teacher!)
        expert_act = teacher_pid.act(info["gt"], vec=vec, noise_std=0.0)
        action, plan_info = agent.act(img, vec, eval_mode=False)
        next_img, next_vec, reward, cost, done, next_info = env.step(action)

        buffer.add(
            img=img,
            vec=vec,
            action=action,
            reward=reward,
            cost=cost,
            aux_gt=info["aux_gt"],
            done=done or (eval_every > 0 and step % eval_every == 0),
            final_obs=(next_img, next_vec, next_info["aux_gt"]),
            expert_action=expert_act,
        )

        ep_return += reward
        ep_cost += cost
        ep_len += 1
        img, vec, info = next_img, next_vec, next_info

        # Perform gradient update every `update_every` env steps (World Model on executed actions + DAgger-anchored Prior)
        if step % update_every == 0 and len(buffer) > max(batch_size, horizon + 10):
            batch = buffer.sample(batch_size=batch_size, horizon=horizon, device=device)
            train_metrics = agent.update(batch, bc_weight=w_bc_online)

        if done:
            ep_count += 1
            if ep_count % 5 == 0 or step == total_steps:
                sps = step / max(1e-3, time.perf_counter() - t_start)
                msg = (
                    f"[STEP {step}/{total_steps} | {sps:.1f} sps] "
                    f"ep={ep_count} ret={ep_return:.2f} cost={ep_cost:.2f} len={ep_len} "
                    f"safe_frac={plan_info['safe_traj_frac']:.2f}"
                )
                if train_metrics is not None:
                    msg += (
                        f" | wm={train_metrics['loss_wm']:.3f} "
                        f"cost_l={train_metrics['loss_cost']:.3f} "
                        f"aux={train_metrics['loss_aux']:.3f}"
                    )
                print(msg)
            img, vec, info = env.reset()
            agent.reset_planner()
            teacher_pid.reset_state()
            ep_return = 0.0
            ep_cost = 0.0
            ep_len = 0

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            video_path = save_dir / f"eval_step_{step}.mp4"
            eval_stats = evaluate(
                eval_env,
                agent,
                num_episodes=int(cfg["train"]["eval_episodes"]),
                record_video_path=video_path,
                fps=int(cfg["env"]["frame_rate"]),
            )
            print(
                f"[EVAL @ {step}] succ={eval_stats['success_rate']*100:.1f}% laps={eval_stats['eval_laps']:.2f} "
                f"dist={eval_stats['eval_dist']:.1f}m ret={eval_stats['eval_return']:.2f} cost={eval_stats['eval_cost']:.2f} "
                f"len={eval_stats['eval_len']:.1f} coll={eval_stats['collision_rate']*100:.1f}% "
                f"off={eval_stats['off_road_rate']*100:.1f}% stop_viol={eval_stats['stop_viol_rate']*100:.1f}% "
                f"lat_rmse={eval_stats['lat_rmse']:.3f}m plan={eval_stats['plan_ms']:.1f}ms "
                f"ot={eval_stats['avg_overtakes']:.2f}",
                flush=True,
            )
            # Composite safety-aware score prioritizing verified Full-Lap Success Rate!
            eval_score = (
                400.0 * eval_stats["success_rate"]
                + eval_stats["eval_return"]
                - 150.0 * eval_stats["collision_rate"]
                - 150.0 * eval_stats["off_road_rate"]
                - 100.0 * eval_stats["stop_viol_rate"]
            )
            if eval_score >= best_score:
                best_score = eval_score
                best_path = save_dir / "best.pt"
                agent.save(str(best_path), step=start_step + step)
                print(f"[INFO] New best checkpoint saved to {best_path} (score={best_score:.2f})", flush=True)
            # Reset training episode cleanly since eval_env shares the same OpenGL context
            img, vec, info = env.reset()
            agent.reset_planner()
            teacher_pid.reset_state()
            ep_return = 0.0
            ep_cost = 0.0
            ep_len = 0

        if save_every > 0 and (step % save_every == 0 or step == total_steps):
            ckpt_path = save_dir / "latest.pt"
            agent.save(str(ckpt_path), step=start_step + step)
            print(f"[INFO] Saved checkpoint to {ckpt_path}", flush=True)

    env.close()
    if eval_env is not env:
        eval_env.close()
    if disp is not None:
        disp.stop()
    print("[DONE] Training complete.")


if __name__ == "__main__":
    main()
