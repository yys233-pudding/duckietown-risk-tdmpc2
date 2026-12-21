#!/usr/bin/env python3
"""v8.1 (128x128) Q/Cost & Dynamics Calibration for Risk-Aware MPPI Overtaking.

Fixes the causal confounding discovered in v8.0 (128x128):
  - Frozen 128x128 visual encoder + safe policy prior pi(z) are preserved with ZERO drift
    (keeps 100% unseen-map zero-shot pass & 75% udem1 2.0s stop compliance).
  - Collects a rich multi-layout latent replay buffer combining:
      * Safe overtakes (randomized static 4-6 obstacles + dynamic patrol/step_in)
      * Counterfactual "blind lane-follower" obstacle crashes (drives straight/right into
        blocking obstacles -> true corridor cost + collision cost=1.0 + reward=-10.0)
      * Multi-map (udem1_empty stop-lines, ETHZ_loop, zigzag_dists) safe + violation trajectories
  - Runs 2,200 offline latent-head updates + 800 online live-MPPI updates (= 3,000 total Q/cost
    updates) on (dynamics_ensemble, reward_head, qs, cost_head, cost_qs).
"""

from __future__ import annotations

import logging
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

logging.disable(logging.WARNING)

from envs import make_duckietown_env
from envs.duckietown_risk_wrapper import PIDWarmstartPolicy
from models import RiskAwareTDMPC2Agent
from scripts.eval_generalization import _spawn_custom_layout
from train import set_seed


class LatentSequenceBuffer:
    """Compact latent-space sequence replay buffer with Hazard-Prioritized Sampling."""

    def __init__(self, capacity: int, latent_dim: int, action_dim: int, aux_dim: int) -> None:
        self.capacity = capacity
        self.zs = np.zeros((capacity, latent_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.costs = np.zeros((capacity, 1), dtype=np.float32)
        self.aux_gts = np.zeros((capacity, aux_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.hazards = np.zeros((capacity,), dtype=np.bool_)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        z: np.ndarray,
        action: np.ndarray,
        reward: float,
        cost: float,
        aux_gt: np.ndarray,
        done: bool,
        is_hazard: bool,
    ) -> None:
        idx = self.ptr
        self.zs[idx] = z
        self.actions[idx] = action
        self.rewards[idx, 0] = reward
        self.costs[idx, 0] = cost
        self.aux_gts[idx] = aux_gt
        self.dones[idx, 0] = float(done)
        self.hazards[idx] = is_hazard or (cost > 0.20) or bool(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(
        self,
        batch_size: int,
        horizon: int,
        device: torch.device,
        hazard_frac: float = 0.55,
    ) -> Dict[str, torch.Tensor]:
        max_start = self.size - horizon - 1
        assert max_start > 10, f"Buffer too small ({self.size})"

        # Find valid start indices (no episode boundary inside [i, i + H - 1])
        valid = np.ones(max_start, dtype=np.bool_)
        for offset in range(horizon - 1):
            valid &= self.dones[offset : max_start + offset, 0] < 0.5
        # Never cross circular write pointer when full
        if self.size == self.capacity:
            for offset in range(horizon + 1):
                bad = (self.ptr - 1 - offset) % self.capacity
                if bad < max_start:
                    valid[bad] = False

        valid_idx = np.nonzero(valid)[0]
        # Hazard window: any step in [i, i + H) is hazardous (blocking obstacle, high cost, or terminal collision!)
        haz_any = np.zeros(max_start, dtype=np.bool_)
        for offset in range(horizon):
            haz_any |= self.hazards[offset : max_start + offset]
        haz_idx = np.nonzero(valid & haz_any)[0]

        n_haz = int(batch_size * hazard_frac) if len(haz_idx) > 0 else 0
        n_uni = batch_size - n_haz
        parts = []
        if n_haz > 0:
            parts.append(np.random.choice(haz_idx, size=n_haz, replace=True))
        if n_uni > 0:
            parts.append(np.random.choice(valid_idx, size=n_uni, replace=True))
        starts = np.concatenate(parts)

        # Build (H+1, B, ...) and (H, B, ...)
        z_seq = np.stack([self.zs[starts + t] for t in range(horizon + 1)], axis=0)
        act_seq = np.stack([self.actions[starts + t] for t in range(horizon)], axis=0)
        rew_seq = np.stack([self.rewards[starts + t] for t in range(horizon)], axis=0)
        cost_seq = np.stack([self.costs[starts + t] for t in range(horizon)], axis=0)
        aux_seq = np.stack([self.aux_gts[starts + t] for t in range(horizon + 1)], axis=0)
        done_seq = np.stack([self.dones[starts + t] for t in range(horizon)], axis=0)

        return {
            "zs": torch.as_tensor(z_seq, dtype=torch.float32, device=device),
            "actions": torch.as_tensor(act_seq, dtype=torch.float32, device=device),
            "rewards": torch.as_tensor(rew_seq, dtype=torch.float32, device=device),
            "costs": torch.as_tensor(cost_seq, dtype=torch.float32, device=device),
            "aux_gts": torch.as_tensor(aux_seq, dtype=torch.float32, device=device),
            "dones": torch.as_tensor(done_seq, dtype=torch.float32, device=device),
        }


LOOP_STRAIGHTS = [
    (1, 2), (1, 3), (1, 4),
    (2, 1), (3, 1), (4, 1), (5, 1),
    (6, 2), (6, 3),
    (5, 4), (3, 5), (2, 5),
]
OBS_KINDS = ["duckie", "cone", "duckiebot"]


def sample_random_loop_layout(n_min: int = 4, n_max: int = 6) -> List[Tuple[Tuple[int, int], int, str]]:
    """Sample a diverse randomized staggered obstacle layout across all 12 loop_empty straight tiles."""
    n = int(np.random.randint(n_min, n_max + 1))
    chosen_idx = np.random.choice(len(LOOP_STRAIGHTS), size=n, replace=False)
    layout = []
    for k, idx in enumerate(chosen_idx):
        coords = LOOP_STRAIGHTS[int(idx)]
        lane = int((k + np.random.randint(0, 2)) % 2)
        kind = OBS_KINDS[int(np.random.randint(0, len(OBS_KINDS)))]
        layout.append((coords, lane, kind))
    return layout


@torch.no_grad()
def encode_obs(agent: RiskAwareTDMPC2Agent, img: np.ndarray, vec: np.ndarray) -> np.ndarray:
    o = torch.as_tensor(img, dtype=torch.float32, device=agent.device).unsqueeze(0) / 255.0
    v = torch.as_tensor(vec, dtype=torch.float32, device=agent.device).unsqueeze(0)
    return agent.model.encode(o, v, augment=False).squeeze(0).cpu().numpy()


def collect_regime_steps(
    agent: RiskAwareTDMPC2Agent,
    env,
    buffer: LatentSequenceBuffer,
    target_steps: int,
    regime_name: str,
    use_random_layout: bool = False,
    dynamic_speed_range: Tuple[float, float] = (0.0, 0.0),
    blind_prob: float = 0.30,
    pi_prob: float = 0.15,
    ep_cap: int = 320,
) -> Dict[str, int]:
    """Collect safe + counterfactual-crash + pi rollout steps into the latent replay buffer."""
    pid = PIDWarmstartPolicy()
    collected = 0
    eps = 0
    colls = 0
    offs = 0
    svs = 0

    while collected < target_steps:
        # Pick rollout policy for this episode
        u = float(np.random.rand())
        if u < blind_prob:
            mode = "blind"      # Counterfactual: ignores obstacles (or red lines) -> teaches true crash/violation cost!
        elif u < blind_prob + pi_prob:
            mode = "pi_noisy"   # Student prior distribution
        else:
            mode = "expert"     # Safe overtaker / stop-line expert

        dyn_spd = (
            float(np.random.uniform(dynamic_speed_range[0], dynamic_speed_range[1]))
            if dynamic_speed_range[1] > 0.0
            else 0.0
        )

        # Reset with optional fresh randomized 4-6 obstacle layout
        for _ in range(25):
            img, vec, info = env.reset()
            if not use_random_layout:
                break
            layout = sample_random_loop_layout(4, 6)
            _spawn_custom_layout(env, layout, dynamic_speed=dyn_spd)
            rgb = env.base_env.render_obs()
            chw = env._frame_to_chw(rgb)
            env._frames.clear()
            for _k in range(env.frame_stack):
                env._frames.append(chw)
            img, vec = env._build_obs()
            info["gt"] = env._extract_gt_state(rgb, {})
            info["aux_gt"] = env._pack_aux_gt(info["gt"])
            info["rgb"] = rgb
            if info["gt"]["obs_dist"] > 0.72 and not info["gt"]["off_road"]:
                break

        pid.reset_state()
        z = encode_obs(agent, img, vec)
        done = False
        ep_steps = 0

        while not done and collected < target_steps and ep_steps < ep_cap:
            gt = info["gt"]
            if mode == "blind":
                # Drive right-lane straight into blocking obstacle (or mild random right bias) so Q/cost sees true crash!
                gt_blind = dict(gt)
                gt_blind["has_blocking_obs"] = False
                gt_blind["block_fwd"] = 5.0
                if env.stage == 3 and float(np.random.rand()) < 0.7:
                    gt_blind["in_stop_zone"] = False
                action = pid.act(gt_blind, vec=vec, noise_std=0.10)
                if gt.get("has_blocking_obs", False) and gt.get("block_fwd", 5.0) < 1.1:
                    # Sometimes nudge slightly straight/right to cover all non-overtaking actions near obstacle
                    action[1] = float(np.clip(action[1] + np.random.uniform(-0.25, 0.05), -1.0, 1.0))
            elif mode == "pi_noisy":
                with torch.no_grad():
                    zt = torch.as_tensor(z, dtype=torch.float32, device=agent.device).unsqueeze(0)
                    a_det = agent.model.pi(zt, deterministic=True)[0].squeeze(0).cpu().numpy()
                action = a_det + np.random.normal(0.0, [0.06, 0.14], size=2).astype(np.float32)
                action[0] = float(np.clip(action[0], 0.0, 1.0))
                action[1] = float(np.clip(action[1], -1.0, 1.0))
            else:
                noise_std = 0.12 if (eps % 3 == 0) else 0.04
                action = pid.act(gt, vec=vec, noise_std=noise_std)

            next_img, next_vec, reward, cost, done, next_info = env.step(action)
            ep_steps += 1
            trunc_done = done or (ep_steps >= ep_cap)
            is_haz = bool(
                gt.get("has_blocking_obs", False)
                or gt.get("in_stop_zone", False)
                or next_info["collision"]
                or next_info["off_road"]
                or next_info["run_stop_line"]
            )
            buffer.add(
                z=z,
                action=action,
                reward=float(reward),
                cost=float(cost),
                aux_gt=info["aux_gt"],
                done=bool(trunc_done),
                is_hazard=is_haz,
            )
            collected += 1
            if next_info["collision"]:
                colls += 1
            if next_info["off_road"]:
                offs += 1
            if next_info["run_stop_line"]:
                svs += 1

            img, vec, info = next_img, next_vec, next_info
            z = encode_obs(agent, img, vec)

        eps += 1

    print(
        f"[DATA {regime_name:20s}] steps={collected:4d} eps={eps:3d} "
        f"colls={colls:3d} offs={offs:3d} svs={svs:2d} | buf={len(buffer)}",
        flush=True,
    )
    return {"steps": collected, "colls": colls, "offs": offs, "svs": svs}


def update_latent_heads(
    agent: RiskAwareTDMPC2Agent,
    head_optim: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    z_noise_std: float = 0.005,
) -> Dict[str, float]:
    """Update dynamics_ensemble, reward_head, qs, cost_head, cost_qs on latent sequences (encoder & policy frozen!)."""
    agent.model.train()
    agent.model.encoder.eval()
    agent.model.policy.eval()

    zs = batch["zs"]           # (H+1, B, D)
    actions = batch["actions"] # (H, B, 2)
    rewards = batch["rewards"] # (H, B, 1)
    costs = batch["costs"]     # (H, B, 1)
    aux_gts = batch["aux_gts"] # (H+1, B, aux_dim)
    dones = batch["dones"]     # (H, B, 1)

    H = actions.shape[0]
    gamma = float(agent.tcfg["gamma"])
    gamma_c = float(agent.tcfg["gamma_cost"])
    rho = float(agent.tcfg["rho"])

    # Compute TD targets using frozen pi(z) + target Q / Cost-Q ensembles
    with torch.no_grad():
        td_targets = []
        cost_td_targets = []
        for t in range(H):
            z_tp1 = zs[t + 1]
            a_tp1, _ = agent.model.pi(z_tp1, deterministic=False)
            q_all = agent.target_model.q_values(z_tp1, a_tp1)
            perm = torch.randperm(agent.model.num_q, device=agent.device)[:2]
            q_next = q_all[perm].min(dim=0).values
            td_targets.append((rewards[t] + gamma * (1.0 - dones[t]) * q_next).float())

            qc_next = agent.target_model.cost_q_values(z_tp1, a_tp1).max(dim=0).values
            cost_td_targets.append((costs[t] + gamma_c * (1.0 - dones[t]) * qc_next).float())

    z = zs[0]
    if z_noise_std > 0.0:
        z = z + torch.randn_like(z) * z_noise_std

    loss_cons = torch.tensor(0.0, device=agent.device)
    loss_rew = torch.tensor(0.0, device=agent.device)
    loss_q = torch.tensor(0.0, device=agent.device)
    loss_cost = torch.tensor(0.0, device=agent.device)
    loss_qc = torch.tensor(0.0, device=agent.device)
    loss_aux = torch.tensor(0.0, device=agent.device)

    for t in range(H):
        w_t = rho ** t
        a_t = actions[t]

        rew_logits = agent.model.reward_logits(z, a_t).float()
        rew_tgt = agent.model.two_hot(rewards[t])
        loss_rew = loss_rew + w_t * (-(rew_tgt * F.log_softmax(rew_logits, dim=-1)).sum(dim=-1).mean())

        q_logits = agent.model.q_logits(z, a_t).float()
        q_tgt = agent.model.two_hot(td_targets[t]).unsqueeze(0)
        loss_q = loss_q + w_t * (-(q_tgt * F.log_softmax(q_logits, dim=-1)).sum(dim=-1).mean())

        c_logits = agent.model.cost_logits(z, a_t).float()
        # Upweight high-cost & collision transitions 3x so cost_head never washes out obstacle collision risk!
        c_weight = 1.0 + 3.0 * (costs[t] > 0.35).float()
        bce = F.binary_cross_entropy_with_logits(c_logits, costs[t], reduction="none")
        loss_cost = loss_cost + w_t * ((bce * c_weight).sum() / (c_weight.sum() + 1e-6))

        qc_preds = agent.model.cost_q_values(z, a_t).float()
        qc_tgt = cost_td_targets[t].unsqueeze(0).expand_as(qc_preds)
        qc_mse = ((qc_preds - qc_tgt) ** 2 * c_weight.unsqueeze(0)).sum() / (c_weight.sum() * agent.model.num_cost_q + 1e-6)
        loss_qc = loss_qc + w_t * qc_mse

        z_next_mean, _, z_next_all = agent.model.next_latent(z, a_t)
        target_z = zs[t + 1].unsqueeze(0).expand_as(z_next_all)
        loss_cons = loss_cons + w_t * F.mse_loss(z_next_all.float(), target_z.float())

        loss_aux = loss_aux + w_t * F.mse_loss(agent.model.aux_predict(z_next_mean).float(), aux_gts[t + 1])
        z = z_next_mean

    total_loss = (
        10.0 * loss_cons
        + 1.5 * loss_rew
        + 2.5 * loss_q
        + 6.0 * loss_cost
        + 4.0 * loss_qc
        + 2.0 * loss_aux
    ) / H

    head_optim.zero_grad(set_to_none=True)
    total_loss.backward()
    nn.utils.clip_grad_norm_(
        [p for group in head_optim.param_groups for p in group["params"]],
        float(agent.tcfg["grad_clip_norm"]),
    )
    head_optim.step()

    # Soft EMA update of target model
    tau = 0.015
    with torch.no_grad():
        for p, tp in zip(agent.model.parameters(), agent.target_model.parameters()):
            tp.data.lerp_(p.data, tau)

    return {
        "loss_wm": float(total_loss.item()),
        "loss_cons": float((loss_cons / H).item()),
        "loss_rew": float((loss_rew / H).item()),
        "loss_q": float((loss_q / H).item()),
        "loss_cost": float((loss_cost / H).item()),
        "loss_qc": float((loss_qc / H).item()),
    }


def run_obstacle_diagnostic(agent: RiskAwareTDMPC2Agent, cfg: Dict, tag: str) -> None:
    """Measure RET/RSK[LEFT, STRAIGHT, RIGHT, PI] on the exact seed=200 obstacle encounter."""
    set_seed(200)
    c = yaml.safe_load(yaml.safe_dump(cfg))
    c["env"]["stage"] = 2
    c["env"]["map_name"] = "loop_empty"
    c["env"]["domain_rand"] = False
    c["env"]["dynamics_rand"] = False
    c["env"]["randomize_obstacles"] = False
    env = make_duckietown_env(c, mock=False)
    img, vec, info = env.reset()
    agent.reset_planner()
    print(f"\n--- DIAGNOSTIC [{tag}] ---", flush=True)
    shown = 0
    for t in range(450):
        with torch.no_grad():
            o = torch.as_tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0
            vt = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
            z = agent.model.encode(o, vt, augment=False)
            a_pi = agent.model.pi(z, deterministic=True)[0].squeeze(0).numpy()
        gt = info["gt"]
        if gt.get("has_blocking_obs", False) and gt.get("block_fwd", 5.0) < 1.15 and t % 6 == 0:
            with torch.no_grad():
                acts = torch.zeros((8, 4, 2))
                acts[:, 0] = torch.tensor([0.65, +0.60])
                acts[:, 1] = torch.tensor([0.65, 0.00])
                acts[:, 2] = torch.tensor([0.65, -0.60])
                acts[:, 3] = torch.tensor(a_pi)
                rets, rsks = agent._rollout_value_and_risk(z, acts, vt[:, :2])
                a_mppi, _ = agent.act(img, vec, eval_mode=True)
            print(
                f"  t={t:3d} bfwd={gt['block_fwd']:.2f} d={gt['d']:+.2f} | "
                f"pi=({a_pi[0]:.2f},{a_pi[1]:+.2f}) mppi=({a_mppi[0]:.2f},{a_mppi[1]:+.2f}) | "
                f"RET[L,S,R,pi]=[{rets[0]:.1f},{rets[1]:.1f},{rets[2]:.1f},{rets[3]:.1f}] | "
                f"RSK[L,S,R,pi]=[{rsks[0]:.2f},{rsks[1]:.2f},{rsks[2]:.2f},{rsks[3]:.2f}]",
                flush=True,
            )
            shown += 1
            if shown >= 8:
                break
        img, vec, _, _, done, info = env.step(a_pi)
        if done:
            break
    env.close()


def main() -> None:
    set_seed(42)
    t_all = time.perf_counter()
    cfg = yaml.safe_load(open("/workspace/configs/v8_hires.yaml", "r", encoding="utf-8"))
    # Calibrated Risk-Aware MPPI hyperparameters for 128x128 overtaking + curb safety
    cfg["mppi"]["max_std"] = 0.09
    cfg["mppi"]["w_mppi_risk"] = 6.0
    cfg["mppi"]["risk_threshold"] = 0.25
    cfg["mppi"]["w_mppi_smooth_v"] = 0.35
    cfg["mppi"]["w_mppi_smooth_w"] = 0.45
    cfg["mppi"]["action_ema_alpha"] = 0.85

    save_dir = Path("/workspace/runs/v81_m4/hires_mppi")
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config_v81.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = torch.device("cpu")
    agent = RiskAwareTDMPC2Agent(cfg, device=device)
    src_ckpt = "/workspace/runs/v8_m4/hires/latest.pt"
    prev_step = agent.load(src_ckpt, reset_lagrange=False)
    print(f"[INFO] Loaded v8.0 128x128 checkpoint {src_ckpt} (step={prev_step})", flush=True)

    # Freeze encoder & policy so 128x128 perception & safe prior have ZERO drift!
    for p in agent.model.encoder.parameters():
        p.requires_grad_(False)
    for p in agent.model.policy.parameters():
        p.requires_grad_(False)

    head_params = (
        list(agent.model.dynamics_ensemble.parameters())
        + list(agent.model.reward_head.parameters())
        + list(agent.model.qs.parameters())
        + list(agent.model.cost_head.parameters())
        + list(agent.model.cost_qs.parameters())
        + list(agent.model.aux_head.parameters())
    )
    head_optim = torch.optim.Adam(head_params, lr=3.5e-4)

    buf = LatentSequenceBuffer(
        capacity=30000,
        latent_dim=int(cfg["model"]["latent_dim"]),
        action_dim=int(cfg["model"]["action_dim"]),
        aux_dim=int(cfg["model"]["aux_dim"]),
    )

    # --- Phase 1: Collect diverse static/dynamic + counterfactual-crash + multi-map latent buffer ---
    print("\n=== Phase 1: Collecting Diverse Counterfactual + Multi-Layout Latent Buffer ===", flush=True)
    # 1a. loop_empty randomized static (4-6 obs, random tiles & kinds)
    c_s2 = yaml.safe_load(yaml.safe_dump(cfg))
    c_s2["env"]["stage"] = 2; c_s2["env"]["map_name"] = "loop_empty"
    c_s2["env"]["domain_rand"] = False; c_s2["env"]["dynamics_rand"] = True; c_s2["env"]["randomize_obstacles"] = True
    env_s2 = make_duckietown_env(c_s2, mock=False)
    collect_regime_steps(agent, env_s2, buf, target_steps=3800, regime_name="loop_rand_static",
                         use_random_layout=True, dynamic_speed_range=(0.0, 0.0), blind_prob=0.35, pi_prob=0.15)

    # 1b. loop_empty randomized dynamic (patrol + step_in, 0.14 - 0.24 m/s, with mild DR on half)
    collect_regime_steps(agent, env_s2, buf, target_steps=3200, regime_name="loop_rand_dynamic",
                         use_random_layout=True, dynamic_speed_range=(0.14, 0.24), blind_prob=0.30, pi_prob=0.15)
    env_s2.close()

    # 1c. udem1_empty Stage 3 (red stop-lines 2.0s compliance + stop-violation counterfactuals)
    c_s3 = yaml.safe_load(yaml.safe_dump(cfg))
    c_s3["env"]["stage"] = 3; c_s3["env"]["map_name"] = "udem1_empty"
    c_s3["env"]["domain_rand"] = False; c_s3["env"]["dynamics_rand"] = True; c_s3["env"]["randomize_obstacles"] = False
    env_s3 = make_duckietown_env(c_s3, mock=False)
    collect_regime_steps(agent, env_s3, buf, target_steps=1400, regime_name="udem1_stop2s",
                         use_random_layout=False, blind_prob=0.25, pi_prob=0.15)
    env_s3.close()

    # 1d. ETHZ_loop + zigzag_dists tight curves (preserves 100% unseen-map curb safety)
    c_mm = yaml.safe_load(yaml.safe_dump(cfg))
    c_mm["env"]["stage"] = 1; c_mm["env"]["map_name"] = "ETHZ_loop"
    c_mm["env"]["train_maps"] = ["ETHZ_loop", "zigzag_dists"]
    c_mm["env"]["domain_rand"] = False; c_mm["env"]["dynamics_rand"] = True; c_mm["env"]["randomize_obstacles"] = False
    env_mm = make_duckietown_env(c_mm, mock=False)
    collect_regime_steps(agent, env_mm, buf, target_steps=1600, regime_name="ETHZ_zigzag_curves",
                         use_random_layout=False, blind_prob=0.20, pi_prob=0.20)
    env_mm.close()

    print(f"[INFO] Phase 1 done in {time.perf_counter() - t_all:.1f}s | total latent transitions={len(buf)}", flush=True)

    # --- Phase 2: 2,200 Offline Q/Cost/Dynamics Gradient Updates ---
    print("\n=== Phase 2: 2,200 Offline Q/Cost/Dynamics Gradient Updates ===", flush=True)
    t_p2 = time.perf_counter()
    for u in range(1, 2201):
        batch = buf.sample(batch_size=128, horizon=5, device=device, hazard_frac=0.55)
        m = update_latent_heads(agent, head_optim, batch, z_noise_std=0.005)
        if u % 440 == 0 or u == 2200:
            print(
                f"  [OFFLINE {u:4d}/2200 | {time.perf_counter()-t_p2:5.1f}s] "
                f"wm={m['loss_wm']:.3f} cons={m['loss_cons']:.4f} rew={m['loss_rew']:.3f} "
                f"q={m['loss_q']:.3f} cost={m['loss_cost']:.3f} qc={m['loss_qc']:.3f}",
                flush=True,
            )

    run_obstacle_diagnostic(agent, cfg, tag="After 2200 Offline Q/Cost Updates")

    # --- Phase 3: Online Live-MPPI Calibration (1,600 env steps + 800 Q/cost updates -> 3,000 total!) ---
    print("\n=== Phase 3: Online Live-MPPI Calibration (+800 Q/Cost Updates = 3,000 Total) ===", flush=True)
    c_on = yaml.safe_load(yaml.safe_dump(cfg))
    c_on["env"]["stage"] = 2; c_on["env"]["map_name"] = "loop_empty"
    c_on["env"]["domain_rand"] = False; c_on["env"]["dynamics_rand"] = True; c_on["env"]["randomize_obstacles"] = True
    env_on = make_duckietown_env(c_on, mock=False)

    online_steps = 1600
    online_updates = 0
    ep_count = 0
    ep_colls = 0
    ep_offs = 0
    ep_ots = 0

    def _reset_online(ep_i: int):
        dyn = float(np.random.uniform(0.14, 0.22)) if (ep_i % 2 == 1) else 0.0
        for _ in range(25):
            im, vc, inf = env_on.reset()
            _spawn_custom_layout(env_on, sample_random_loop_layout(4, 6), dynamic_speed=dyn)
            rgb = env_on.base_env.render_obs()
            chw = env_on._frame_to_chw(rgb)
            env_on._frames.clear()
            for _k in range(env_on.frame_stack):
                env_on._frames.append(chw)
            im, vc = env_on._build_obs()
            inf["gt"] = env_on._extract_gt_state(rgb, {})
            inf["aux_gt"] = env_on._pack_aux_gt(inf["gt"])
            inf["rgb"] = rgb
            if inf["gt"]["obs_dist"] > 0.72 and not inf["gt"]["off_road"]:
                break
        return im, vc, inf

    img, vec, info = _reset_online(0)
    agent.reset_planner()
    z = encode_obs(agent, img, vec)
    was_blk = False
    t_p3 = time.perf_counter()

    for s in range(1, online_steps + 1):
        act, _pinfo = agent.act(img, vec, eval_mode=False)
        next_img, next_vec, reward, cost, done, next_info = env_on.step(act)
        gt = info["gt"]
        is_blk = bool(next_info["gt"].get("has_blocking_obs", False))
        if was_blk and (not is_blk) and (not next_info["collision"]):
            ep_ots += 1
        was_blk = is_blk

        is_haz = bool(gt.get("has_blocking_obs", False) or next_info["collision"] or next_info["off_road"])
        buf.add(z=z, action=act, reward=float(reward), cost=float(cost), aux_gt=info["aux_gt"], done=bool(done), is_hazard=is_haz)

        if s % 2 == 0:
            batch = buf.sample(batch_size=128, horizon=5, device=device, hazard_frac=0.55)
            m = update_latent_heads(agent, head_optim, batch, z_noise_std=0.004)
            online_updates += 1

        if done:
            ep_count += 1
            ep_colls += int(next_info["collision"])
            ep_offs += int(next_info["off_road"])
            img, vec, info = _reset_online(ep_count)
            agent.reset_planner()
            z = encode_obs(agent, img, vec)
            was_blk = False
        else:
            img, vec, info = next_img, next_vec, next_info
            z = encode_obs(agent, img, vec)

        if s % 400 == 0:
            print(
                f"  [ONLINE {s:4d}/{online_steps} | upd={2200+online_updates} | {time.perf_counter()-t_p3:5.1f}s] "
                f"eps={ep_count} colls={ep_colls} offs={ep_offs} ots={ep_ots} | "
                f"q={m['loss_q']:.3f} cost={m['loss_cost']:.3f} qc={m['loss_qc']:.3f}",
                flush=True,
            )

    env_on.close()

    # Re-enable requires_grad flags before saving clean checkpoint
    for p in agent.model.parameters():
        p.requires_grad_(True)
    final_step = prev_step + 2200 + online_updates
    agent.save(str(save_dir / "best.pt"), step=final_step)
    agent.save(str(save_dir / "latest.pt"), step=final_step)
    print(f"\n[SAVED] {save_dir / 'best.pt'} (step={final_step}) in {time.perf_counter()-t_all:.1f}s total!", flush=True)

    run_obstacle_diagnostic(agent, cfg, tag="Final v8.1 After 3000 Q/Cost Updates")


if __name__ == "__main__":
    main()
