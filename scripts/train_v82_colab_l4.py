#!/usr/bin/env python3
"""v8.2 (128x128) Multi-Intersection + Obstacle-Overlay + Multi-Map Generalization Fine-Tuning (Colab L4 GPU).

Targets the exact failure modes discovered during strict 6-map unseen + red-line + obstacle + AprilTag testing:
  1. Multi-intersection red stop-lines WITH simultaneous overlaid obstacles (udem1_empty + 4way):
     - Teaches crisp 2.0s red-line braking immediately before/after left-lane overtaking.
  2. Tight-curve multi-map obstacle overtaking (ETHZ_loop + zigzag_dists + loop_empty WITH randomized obstacles):
     - Zero leakage: strictly held-out unseen maps (Montreal_loop, ETH_large_loop, small_loop, Caltech_loop01)
       are NEVER touched during training!
  3. Counterfactual obstacle-crash & red-line-violation episodes in replay buffer + -10.0 collision penalty:
     - Keeps both Policy Prior pi(z) and Risk-Aware MPPI (Q/cost/dynamics) tightly aligned.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml

logging.disable(logging.WARNING)

from buffers import SequenceReplayBuffer
from envs import make_duckietown_env
from envs.duckietown_risk_wrapper import PIDWarmstartPolicy
from models import RiskAwareTDMPC2Agent
from train import set_seed


def collect_v82_warmstart(
    env,
    agent: RiskAwareTDMPC2Agent,
    buffer: SequenceReplayBuffer,
    total_steps: int,
    ep_cap: int = 320,
) -> None:
    """Collect balanced expert + counterfactual-violation + noisy-student data across all 8 map slots."""
    pid = PIDWarmstartPolicy()
    collected = 0
    eps = 0
    colls, offs, svs, stops_ok = 0, 0, 0, 0

    while collected < total_steps:
        img, vec, info = env.reset()
        pid.reset_state()
        done = False
        ep_steps = 0
        # 65% safe expert (with light jitter), 22% counterfactual (blind to obs or red line -> teaches true Q/cost!), 13% student pi
        u = float(np.random.rand())
        if u < 0.22:
            mode = "counterfactual"
        elif u < 0.35:
            mode = "student_noisy"
        else:
            mode = "expert"

        prev_sd = False
        while not done and collected < total_steps and ep_steps < ep_cap:
            gt = info["gt"]
            expert_act = pid.act(gt, vec=vec, noise_std=0.0)

            if mode == "counterfactual":
                gt_cf = dict(gt)
                if gt.get("has_blocking_obs", False):
                    # Drive straight/right into obstacle to give Q/cost exact counterfactual crash transitions
                    gt_cf["has_blocking_obs"] = False
                    gt_cf["block_fwd"] = 5.0
                elif gt.get("in_stop_zone", False) and float(np.random.rand()) < 0.55:
                    # Occasionally roll through red stop-line so cost_head/Q learns high stop-violation risk
                    gt_cf["in_stop_zone"] = False
                action = pid.act(gt_cf, vec=vec, noise_std=0.10)
            elif mode == "student_noisy":
                with torch.no_grad():
                    o = torch.as_tensor(img, dtype=torch.float32, device=agent.device).unsqueeze(0) / 255.0
                    vt = torch.as_tensor(vec, dtype=torch.float32, device=agent.device).unsqueeze(0)
                    z = agent.model.encode(o, vt, augment=False)
                    a_det = agent.model.pi(z, deterministic=True)[0].squeeze(0).cpu().numpy()
                action = a_det + np.random.normal(0.0, [0.05, 0.12], size=2).astype(np.float32)
                action[0] = float(np.clip(action[0], 0.0, 1.0))
                action[1] = float(np.clip(action[1], -1.0, 1.0))
            else:
                noise_std = 0.09 if (eps % 3 == 0) else 0.03
                action = pid.act(gt, vec=vec, noise_std=noise_std)

            next_img, next_vec, reward, cost, done, next_info = env.step(action)
            ep_steps += 1
            trunc_done = done or (ep_steps >= ep_cap)
            buffer.add(
                img=img,
                vec=vec,
                action=action,
                reward=float(reward),
                cost=float(cost),
                aux_gt=info["aux_gt"],
                done=bool(trunc_done),
                expert_action=expert_act,
            )
            collected += 1
            if next_info["collision"]:
                colls += 1
            if next_info["off_road"]:
                offs += 1
            if next_info["run_stop_line"]:
                svs += 1
            sd = bool(next_info.get("stop_completed", False))
            if sd and not prev_sd:
                stops_ok += 1
            prev_sd = sd

            img, vec, info = next_img, next_vec, next_info

        eps += 1
        if eps % 12 == 0 or collected >= total_steps:
            print(
                f"  [WARMSTART {collected:5d}/{total_steps}] eps={eps:3d} "
                f"colls={colls:2d} offs={offs:2d} svs={svs:2d} stops2s={stops_ok:2d}",
                flush=True,
            )


def main() -> None:
    set_seed(82)
    t_all = time.perf_counter()

    cfg = yaml.safe_load(open("/content/workspace/runs/v81_m4/hires_mppi/config_v81.yaml", "r", encoding="utf-8"))

    # 8-slot curriculum: 50% multi-intersection red-line + overlaid obstacles, 50% multi-map obstacles (ZERO unseen maps!)
    cfg["env"]["stage"] = 4
    cfg["env"]["map_name"] = "udem1_empty"
    cfg["env"]["train_maps"] = [
        "udem1_empty",
        "4way",
        "loop_empty",
        "ETHZ_loop",
        "udem1_empty",
        "4way",
        "zigzag_dists",
        "loop_empty",
    ]
    cfg["env"]["obstacles_on_stop_maps"] = True
    cfg["env"]["randomize_obstacles"] = True
    cfg["env"]["dynamics_rand"] = True
    cfg["env"]["domain_rand"] = False  # Clean textures + RandomShift/Photometric aug inside encoder for crisp multi-map transfer
    cfg["env"]["max_episode_steps"] = 600

    # Calibrated Risk-Aware MPPI + training weights for multi-intersection overlay + obstacle overtaking
    cfg["mppi"]["max_std"] = 0.09
    cfg["mppi"]["w_mppi_risk"] = 6.0
    cfg["mppi"]["risk_threshold"] = 0.25
    cfg["mppi"]["w_mppi_smooth_v"] = 0.35
    cfg["mppi"]["w_mppi_smooth_w"] = 0.45
    cfg["mppi"]["action_ema_alpha"] = 0.85

    cfg["train"]["lr"] = 2.0e-4
    cfg["train"]["enc_lr_scale"] = 0.30
    cfg["train"]["batch_size"] = 64
    cfg["train"]["horizon"] = 5
    cfg["train"]["w_cons"] = 10.0
    cfg["train"]["w_reward"] = 1.0
    cfg["train"]["w_value"] = 1.8
    cfg["train"]["w_cost"] = 5.0
    cfg["train"]["w_cost_value"] = 3.0
    cfg["train"]["w_aux"] = 3.5
    cfg["train"]["w_bc_pretrain"] = 10.0
    cfg["train"]["w_bc_online"] = 9.0
    cfg["train"]["use_amp"] = True

    save_dir = Path("/content/v82_out/hires_overlay")
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config_v82.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Starting v8.2 Multi-Intersection Obstacle-Overlay Fine-Tuning on device={device}", flush=True)

    env = make_duckietown_env(cfg, mock=False)
    agent = RiskAwareTDMPC2Agent(cfg, device=device)
    src_ckpt = "/content/workspace/runs/v81_m4/hires_mppi/best.pt"
    prev_step = agent.load(src_ckpt, reset_lagrange=True)
    print(f"[INFO] Loaded v8.1 128x128 checkpoint {src_ckpt} (prev_step={prev_step})", flush=True)

    img_shape = (3 * int(cfg["env"]["frame_stack"]), int(cfg["env"]["camera_height"]), int(cfg["env"]["camera_width"]))
    buffer = SequenceReplayBuffer(
        capacity=32000,
        img_shape=img_shape,
        vec_dim=int(cfg["model"]["vec_dim"]),
        action_dim=int(cfg["model"]["action_dim"]),
        aux_dim=int(cfg["model"]["aux_dim"]),
    )

    # --- Phase 1: Collect 12,000 multi-intersection overlay + counterfactual warmstart steps ---
    print("\n=== Phase 1: Collecting 12,000 Multi-Intersection Overlay + Multi-Map Steps ===", flush=True)
    t_p1 = time.perf_counter()
    collect_v82_warmstart(env, agent, buffer, total_steps=12000, ep_cap=320)
    print(f"[INFO] Phase 1 done in {time.perf_counter()-t_p1:.1f}s (buf={len(buffer)})", flush=True)

    # --- Phase 2: 1,600 Full End-to-End BF16 AMP Updates (Encoder + WM + Q/Cost + Policy) ---
    print("\n=== Phase 2: 1,600 End-to-End BF16 Updates ===", flush=True)
    t_p2 = time.perf_counter()
    for u in range(1, 1601):
        batch = buffer.sample(batch_size=64, horizon=5, device=device, hazard_frac=0.55)
        m = agent.update(batch, bc_weight=float(cfg["train"]["w_bc_pretrain"]))
        if u % 320 == 0 or u == 1600:
            print(
                f"  [PRETRAIN {u:4d}/1600 | {time.perf_counter()-t_p2:5.1f}s] "
                f"wm={m['loss_wm']:.3f} cons={m['loss_cons']:.4f} q={m['loss_q']:.3f} "
                f"cost={m['loss_cost']:.3f} qc={m['loss_qc']:.3f} aux={m['loss_aux']:.4f} lag={m['lagrange']:.2f}",
                flush=True,
            )

    # --- Phase 3: 4,000 Online Live-MPPI + Online DAgger Steps (2,000 live updates!) ---
    print("\n=== Phase 3: 4,000 Online Live-MPPI + Online DAgger Steps (2,000 Updates) ===", flush=True)
    t_p3 = time.perf_counter()
    teacher = PIDWarmstartPolicy()
    img, vec, info = env.reset()
    agent.reset_planner()
    teacher.reset_state()
    ep_count, ep_colls, ep_offs, ep_svs, ep_stops, ep_ots = 0, 0, 0, 0, 0, 0
    was_blk = False
    prev_sd = False
    online_upd = 0

    for step in range(1, 4001):
        gt = info["gt"]
        expert_act = teacher.act(gt, vec=vec, noise_std=0.0)
        act, pinfo = agent.act(img, vec, eval_mode=False)
        next_img, next_vec, reward, cost, done, next_info = env.step(act)

        buffer.add(
            img=img,
            vec=vec,
            action=act,
            reward=float(reward),
            cost=float(cost),
            aux_gt=info["aux_gt"],
            done=bool(done),
            expert_action=expert_act,
        )

        is_blk = bool(next_info["gt"].get("has_blocking_obs", False))
        if was_blk and (not is_blk) and (not next_info["collision"]):
            ep_ots += 1
        was_blk = is_blk
        sd = bool(next_info.get("stop_completed", False))
        if sd and not prev_sd:
            ep_stops += 1
        prev_sd = sd

        if step % 2 == 0:
            batch = buffer.sample(batch_size=64, horizon=5, device=device, hazard_frac=0.55)
            m = agent.update(batch, bc_weight=float(cfg["train"]["w_bc_online"]))
            online_upd += 1

        if done:
            ep_count += 1
            ep_colls += int(next_info["collision"])
            ep_offs += int(next_info["off_road"])
            ep_svs += int(next_info["run_stop_line"])
            img, vec, info = env.reset()
            agent.reset_planner()
            teacher.reset_state()
            was_blk = False
            prev_sd = False
        else:
            img, vec, info = next_img, next_vec, next_info

        if step % 800 == 0:
            print(
                f"  [ONLINE {step:4d}/4000 | upd={online_upd} | {time.perf_counter()-t_p3:5.1f}s] "
                f"eps={ep_count:2d} colls={ep_colls:2d} offs={ep_offs:2d} svs={ep_svs:2d} "
                f"S_red={ep_stops:2d} ot={ep_ots:2d} | wm={m['loss_wm']:.3f} cost={m['loss_cost']:.3f} aux={m['loss_aux']:.4f}",
                flush=True,
            )

    # --- Phase 4: 800 Final Head-Alignment Updates (freeze encoder -> crisp Q/cost/dynamics + policy alignment!) ---
    print("\n=== Phase 4: 800 Final Q/Cost & Policy Head-Calibration Updates ===", flush=True)
    t_p4 = time.perf_counter()
    for p in agent.model.encoder.parameters():
        p.requires_grad_(False)
    for u in range(1, 801):
        batch = buffer.sample(batch_size=64, horizon=5, device=device, hazard_frac=0.60)
        m = agent.update(batch, bc_weight=float(cfg["train"]["w_bc_online"]))
        if u % 400 == 0:
            print(
                f"  [POLISH {u:3d}/800 | {time.perf_counter()-t_p4:4.1f}s] "
                f"wm={m['loss_wm']:.3f} q={m['loss_q']:.3f} cost={m['loss_cost']:.3f} qc={m['loss_qc']:.3f}",
                flush=True,
            )
    for p in agent.model.parameters():
        p.requires_grad_(True)

    final_step = prev_step + 1600 + online_upd + 800
    agent.save(str(save_dir / "best.pt"), step=final_step)
    agent.save(str(save_dir / "latest.pt"), step=final_step)
    env.close()
    print(f"\n[SAVED] {save_dir / 'best.pt'} (step={final_step}) in {time.perf_counter()-t_all:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
