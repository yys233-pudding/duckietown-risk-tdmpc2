"""Episode-aware sequence replay buffer for Risk-Aware TD-MPC2.

Stores uint8 stacked frames in CPU RAM to minimize memory footprint and
samples contiguous horizon-H transition chunks without crossing episode boundaries.
"""

from __future__ import annotations

from typing import Dict
import numpy as np
import torch


class SequenceReplayBuffer:
    def __init__(
        self,
        capacity: int,
        img_shape: tuple[int, int, int],
        vec_dim: int,
        action_dim: int,
        aux_dim: int,
    ) -> None:
        self.capacity = int(capacity)
        self.img_shape = img_shape
        self.vec_dim = vec_dim
        self.action_dim = action_dim
        self.aux_dim = aux_dim

        self.imgs = np.zeros((self.capacity, *img_shape), dtype=np.uint8)
        self.vecs = np.zeros((self.capacity, vec_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.expert_actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.costs = np.zeros((self.capacity,), dtype=np.float32)
        self.aux_gts = np.zeros((self.capacity, aux_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.bool_)
        self.episode_ids = np.full((self.capacity,), -1, dtype=np.int64)

        self.ptr = 0
        self.size = 0
        self.current_ep_id = 0

    def add(
        self,
        img: np.ndarray,
        vec: np.ndarray,
        action: np.ndarray,
        reward: float,
        cost: float,
        aux_gt: np.ndarray,
        done: bool,
        expert_action: np.ndarray | None = None,
        final_obs: tuple | None = None,
    ) -> None:
        """Append one transition step (obs_t, a_t, r_t, c_t, aux_gt_t, done_t, a_expert_t)."""
        if done and final_obs is None:
            raise ValueError("A terminal transition requires its actual final observation")
        self.imgs[self.ptr] = img.astype(np.uint8)
        self.vecs[self.ptr] = vec.astype(np.float32)
        self.actions[self.ptr] = action.astype(np.float32)
        self.expert_actions[self.ptr] = (action if expert_action is None else expert_action).astype(np.float32)
        self.rewards[self.ptr] = float(reward)
        self.costs[self.ptr] = float(cost)
        self.aux_gts[self.ptr] = aux_gt.astype(np.float32)
        self.dones[self.ptr] = bool(done)
        self.episode_ids[self.ptr] = self.current_ep_id

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        if done:
            # Extra observation-only slot belongs to the old episode. A valid
            # window can only use it as its last observation, never as an action.
            self.imgs[self.ptr], self.vecs[self.ptr], self.aux_gts[self.ptr] = final_obs
            self.episode_ids[self.ptr] = self.current_ep_id
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            self.current_ep_id += 1

    def __len__(self) -> int:
        return self.size

    def sample(
        self,
        batch_size: int,
        horizon: int,
        device: torch.device,
        hazard_frac: float = 0.50,
    ) -> Dict[str, torch.Tensor]:
        """Sample valid contiguous sequences of length `horizon + 1` for obs and `horizon` for transitions.

        Uses Hazard-Prioritized Replay (`hazard_frac=0.50`): half of every mini-batch is drawn from
        hazard-active states (same-lane blocking obstacle, red stop line, or high risk cost > 0.20) so
        multi-map empty-road frames never dilute obstacle-overtaking or stop-line braking gradients!
        """
        hazards = (self.aux_gts[:self.size, 5] > 0.5) | (self.costs[:self.size] > 0.20)
        obs_idx = sample_windows(self.episode_ids, self.size, self.ptr, hazards,
                                 horizon, batch_size, hazard_frac)
        act_idx = obs_idx[:, :-1]

        # Return shape: time-first (T, B, ...) to match TD-MPC2 rollout loops
        imgs = torch.from_numpy(self.imgs[obs_idx]).permute(1, 0, 2, 3, 4).to(device=device, dtype=torch.float32) / 255.0
        vecs = torch.from_numpy(self.vecs[obs_idx]).permute(1, 0, 2).to(device=device)
        actions = torch.from_numpy(self.actions[act_idx]).permute(1, 0, 2).to(device=device)
        expert_actions = torch.from_numpy(self.expert_actions[act_idx]).permute(1, 0, 2).to(device=device)
        rewards = torch.from_numpy(self.rewards[act_idx]).permute(1, 0).unsqueeze(-1).to(device=device)
        costs = torch.from_numpy(self.costs[act_idx]).permute(1, 0).unsqueeze(-1).to(device=device)
        aux_gts = torch.from_numpy(self.aux_gts[obs_idx]).permute(1, 0, 2).to(device=device)
        dones = torch.from_numpy(self.dones[act_idx].astype(np.float32)).permute(1, 0).unsqueeze(-1).to(device=device)

        return {
            "imgs": imgs,                     # (H+1, B, C, H_img, W_img) in [0, 1]
            "vecs": vecs,                     # (H+1, B, vec_dim)
            "actions": actions,               # (H, B, action_dim)
            "expert_actions": expert_actions, # (H, B, action_dim) DAgger teacher recovery label
            "rewards": rewards,               # (H, B, 1)
            "costs": costs,                   # (H, B, 1)
            "aux_gts": aux_gts,               # (H+1, B, aux_dim)
            "dones": dones,                   # (H, B, 1)
        }

def sample_windows(episodes, size, ptr, hazards, horizon, batch_size, hazard_frac):
    """Select H actions and H+1 observations in chronological ring order."""
    if not 0 < horizon < size or not 0 <= hazard_frac <= 1:
        raise ValueError("Invalid horizon, replay size or hazard fraction")
    order = (np.arange(size) + ptr) % size
    ids = episodes[order]
    valid = np.flatnonzero(ids[:-horizon] == ids[horizon:])
    if not valid.size:
        raise ValueError("No complete sequence available within one episode")
    counts = np.r_[0, np.cumsum(hazards[order])]
    risky = valid[counts[valid + horizon] > counts[valid]]
    n = round(batch_size * hazard_frac) if risky.size else 0
    starts = np.random.choice(valid, batch_size)
    if n:
        starts[:n] = np.random.choice(risky, n)
    return order[starts[:, None] + np.arange(horizon + 1)]
