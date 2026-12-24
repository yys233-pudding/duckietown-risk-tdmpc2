"""Risk-Aware TD-MPC2 for Duckietown Autonomous Driving.

Core components:
- SimNorm latent normalization (TD-MPC2)
- 4-layer CNN visual encoder + 4D proprio/rule vector fusion + RandomShiftAug
- Dynamics Ensemble (M MLPs) predicting next latent mean & epistemic variance
- Decoupled Reward Head + 5x Q Ensemble (101-bin symlog discrete regression)
- Decoupled Cost/Risk Head (BCE) + 2x Conservative Cost Q Ensemble (max target)
- Training-only Auxiliary Perception Head (grounds Stop signs, lanes & obstacles)
- Constrained Risk-Aware MPPI planner with uncertainty penalty & failsafe braking
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# TD-MPC2 Math Helpers (Symlog + Two-Hot Discrete Regression + SimNorm)
# ---------------------------------------------------------------------------

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class SimNorm(nn.Module):
    """Simplicial Normalization from TD-MPC2: projects groups onto probability simplices."""

    def __init__(self, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)


class RandomShiftAug(nn.Module):
    """DrQ-v2 / TD-MPC2 random spatial shift augmentation for visual RL."""

    def __init__(self, pad: int = 4) -> None:
        super().__init__()
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        n, c, h, w = x.size()
        assert h == w, "RandomShiftAug expects square images."
        x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device, dtype=x.dtype)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype)
        shift *= 2.0 / (h + 2 * self.pad)
        grid = base_grid + shift
        out = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
        # Consistent-across-stack photometric color/brightness jitter + mild sensor noise for Sim-to-Real & OOD invariance
        if c % 3 == 0:
            k = c // 3
            out_v = out.view(n, k, 3, h, w)
            gain = torch.empty((n, 1, 3, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.72, 1.24)
            bias = torch.empty((n, 1, 3, 1, 1), device=x.device, dtype=x.dtype).uniform_(-0.10, 0.10)
            noise_std = torch.empty((n, 1, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.0, 0.035)
            out = (out_v * gain + bias + torch.randn_like(out_v) * noise_std).clamp_(0.0, 1.0).view(n, c, h, w)
        return out


def mlp(
    in_dim: int,
    mlp_dim: int,
    out_dim: int,
    num_layers: int = 2,
    act: nn.Module | None = None,
    out_act: nn.Module | None = None,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    act_fn = act or nn.SiLU(inplace=False)
    curr = in_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(curr, mlp_dim))
        layers.append(nn.LayerNorm(mlp_dim))
        layers.append(deepcopy(act_fn))
        curr = mlp_dim
    layers.append(nn.Linear(curr, out_dim))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class VisualStateEncoder(nn.Module):
    """4-layer lightweight CNN + 4D proprio/rule vector fusion -> SimNorm latent z."""

    def __init__(
        self,
        in_channels: int,
        img_size: int,
        vec_dim: int,
        latent_dim: int,
        simnorm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, img_size, img_size)
            conv_out_dim = self.conv(dummy).shape[-1]

        self.vec_proj = nn.Sequential(
            nn.Linear(vec_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(conv_out_dim + 64, latent_dim),
            nn.LayerNorm(latent_dim),
            SimNorm(simnorm_dim),
        )

    def forward(self, img: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        # Center image from [0, 1] to [-0.5, 0.5]
        img_feat = self.conv(img - 0.5)
        vec_feat = self.vec_proj(vec)
        return self.head(torch.cat([img_feat, vec_feat], dim=-1))


class RiskAwareTDMPC2(nn.Module):
    """Full Risk-Aware TD-MPC2 World Model network."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        mcfg = cfg["model"]
        ecfg = cfg["env"]

        self.latent_dim = int(mcfg["latent_dim"])
        self.mlp_dim = int(mcfg["mlp_dim"])
        self.simnorm_dim = int(mcfg["simnorm_dim"])
        self.action_dim = int(mcfg["action_dim"])
        self.vec_dim = int(mcfg["vec_dim"])
        self.aux_dim = int(mcfg["aux_dim"])
        self.ensemble_m = int(mcfg["ensemble_dynamics"])
        self.num_q = int(mcfg["num_q"])
        self.num_cost_q = int(mcfg["num_cost_q"])
        self.num_bins = int(mcfg["num_bins"])
        self.vmin = float(mcfg["vmin"])
        self.vmax = float(mcfg["vmax"])
        self.log_std_min = float(mcfg["log_std_min"])
        self.log_std_max = float(mcfg["log_std_max"])

        in_channels = 3 * int(ecfg["frame_stack"])
        img_size = int(ecfg["camera_height"])

        self.aug = RandomShiftAug(pad=4)
        self.encoder = VisualStateEncoder(
            in_channels=in_channels,
            img_size=img_size,
            vec_dim=self.vec_dim,
            latent_dim=self.latent_dim,
            simnorm_dim=self.simnorm_dim,
        )

        # Uncertainty-aware dynamics ensemble (M MLPs)
        self.dynamics_ensemble = nn.ModuleList(
            [
                mlp(
                    self.latent_dim + self.action_dim,
                    self.mlp_dim,
                    self.latent_dim,
                    num_layers=2,
                    out_act=SimNorm(self.simnorm_dim),
                )
                for _ in range(self.ensemble_m)
            ]
        )

        # Reward head & Q ensemble (101-bin discrete regression)
        self.reward_head = mlp(self.latent_dim + self.action_dim, self.mlp_dim, self.num_bins, num_layers=2)
        self.qs = nn.ModuleList(
            [mlp(self.latent_dim + self.action_dim, self.mlp_dim, self.num_bins, num_layers=2) for _ in range(self.num_q)]
        )

        # Safety cost head (logit -> BCE) & conservative Cost Q ensemble
        self.cost_head = mlp(self.latent_dim + self.action_dim, self.mlp_dim, 1, num_layers=2)
        self.cost_qs = nn.ModuleList(
            [mlp(self.latent_dim + self.action_dim, self.mlp_dim, 1, num_layers=2) for _ in range(self.num_cost_q)]
        )

        # Training-only auxiliary perception head (disabled during inference for speed)
        self.aux_head = mlp(self.latent_dim, self.mlp_dim, self.aux_dim, num_layers=2)

        # Policy prior: outputs mean and log_std in unconstrained space
        self.policy = mlp(self.latent_dim, self.mlp_dim, 2 * self.action_dim, num_layers=2)

        self.register_buffer("bins", torch.linspace(self.vmin, self.vmax, self.num_bins))
        self.bin_size = (self.vmax - self.vmin) / (self.num_bins - 1)

        # Action bounds: v in [0, 1], omega in [-1, 1]
        self.register_buffer("act_low", torch.tensor([float(ecfg["v_min"]), float(ecfg["omega_min"])], dtype=torch.float32))
        self.register_buffer("act_high", torch.tensor([float(ecfg["v_max"]), float(ecfg["omega_max"])], dtype=torch.float32))

    # --- Discrete regression helpers ---
    def two_hot(self, x: torch.Tensor) -> torch.Tensor:
        """Convert scalar tensor x (..., 1) to two-hot distribution over symlog bins."""
        x = torch.clamp(symlog(x), self.vmin, self.vmax).squeeze(-1)
        bin_idx = torch.floor((x - self.vmin) / self.bin_size).long()
        bin_idx = torch.clamp(bin_idx, 0, self.num_bins - 2)
        bin_offset = ((x - self.vmin) / self.bin_size - bin_idx.float()).unsqueeze(-1)
        soft_two_hot = torch.zeros((*x.shape, self.num_bins), device=x.device, dtype=x.dtype)
        soft_two_hot.scatter_(-1, bin_idx.unsqueeze(-1), 1.0 - bin_offset)
        soft_two_hot.scatter_(-1, (bin_idx + 1).unsqueeze(-1), bin_offset)
        return soft_two_hot

    def two_hot_inv(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        val = torch.sum(probs * self.bins, dim=-1, keepdim=True)
        return symexp(val)

    # --- Forward modules ---
    def encode(self, img: torch.Tensor, vec: torch.Tensor, augment: bool = False) -> torch.Tensor:
        if augment:
            img = self.aug(img)
        return self.encoder(img, vec)

    def next_latent(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict next latent via M-member ensemble; returns (mean, epistemic_var, all_preds)."""
        za = torch.cat([z, a], dim=-1)
        preds = torch.stack([dyn(za) for dyn in self.dynamics_ensemble], dim=0)  # (M, ..., D)
        mean = preds.mean(dim=0)
        # Epistemic variance scalar per sample (..., 1)
        var = ((preds - mean.unsqueeze(0)) ** 2).mean(dim=0).mean(dim=-1, keepdim=True)
        return mean, var, preds

    def reward_logits(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.reward_head(torch.cat([z, a], dim=-1))

    def reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.two_hot_inv(self.reward_logits(z, a))

    def q_logits(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        za = torch.cat([z, a], dim=-1)
        return torch.stack([q(za) for q in self.qs], dim=0)  # (num_q, ..., num_bins)

    def q_values(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        logits = self.q_logits(z, a)
        return self.two_hot_inv(logits)  # (num_q, ..., 1)

    def cost_logits(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.cost_head(torch.cat([z, a], dim=-1))

    def cost_prob(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.cost_logits(z, a))

    def cost_q_values(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        za = torch.cat([z, a], dim=-1)
        return F.softplus(torch.stack([cq(za) for cq in self.cost_qs], dim=0))  # non-negative cost Q

    def aux_predict(self, z: torch.Tensor) -> torch.Tensor:
        return self.aux_head(z)

    def _scale_action(self, raw_tanh: torch.Tensor) -> torch.Tensor:
        """Map [-1, 1] tanh output to [act_low, act_high] (i.e. v in [0, 1], omega in [-1, 1])."""
        return self.act_low + 0.5 * (raw_tanh + 1.0) * (self.act_high - self.act_low)

    def pi(self, z: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.policy(z).chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (torch.tanh(log_std) + 1.0)
        std = torch.exp(log_std)

        if deterministic:
            u = mu
        else:
            eps = torch.randn_like(mu)
            u = mu + std * eps

        raw_tanh = torch.tanh(u)
        action = self._scale_action(raw_tanh)

        # Approximate Gaussian + tanh log_prob for entropy regularization
        log_prob = -0.5 * (((u - mu) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_prob -= torch.log(1.0 - raw_tanh.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob


class RiskAwareTDMPC2Agent:
    """Trainer + Constrained Risk-Aware MPPI Planner."""

    def __init__(self, cfg: Dict[str, Any], device: torch.device) -> None:
        self.cfg = cfg
        self.tcfg = cfg["train"]
        self.mppi_cfg = cfg["mppi"]
        self.device = device

        self.model = RiskAwareTDMPC2(cfg).to(device)
        self.target_model = deepcopy(self.model).to(device)
        self.target_model.eval()
        for p in self.target_model.parameters():
            p.requires_grad_(False)

        # Separate learning rate for visual encoder (TD-MPC2 trick for stability)
        enc_params = list(self.model.encoder.parameters())
        wm_params = (
            list(self.model.dynamics_ensemble.parameters())
            + list(self.model.reward_head.parameters())
            + list(self.model.qs.parameters())
            + list(self.model.cost_head.parameters())
            + list(self.model.cost_qs.parameters())
            + list(self.model.aux_head.parameters())
        )
        self.wm_optim = torch.optim.Adam(
            [
                {"params": enc_params, "lr": float(self.tcfg["lr"]) * float(self.tcfg["enc_lr_scale"])},
                {"params": wm_params, "lr": float(self.tcfg["lr"])},
            ]
        )
        self.pi_optim = torch.optim.Adam(self.model.policy.parameters(), lr=float(self.tcfg["lr"]))

        # Dual variable (Lagrange multiplier) for safe policy prior
        self.log_lagrange = torch.tensor(
            math.log(max(1e-3, float(self.tcfg["lagrange_init"]))),
            device=device,
            requires_grad=True,
        )
        self.lagrange_optim = torch.optim.Adam([self.log_lagrange], lr=float(self.tcfg["lagrange_lr"]))

        # Automatic Mixed Precision (BF16 on A100/L4, FP16 on T4)
        self.use_amp = bool(self.tcfg.get("use_amp", True)) and (device.type == "cuda")
        if self.use_amp:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))
        else:
            self.amp_dtype = torch.float32
            self.scaler = None

        self._prev_mppi_mean: torch.Tensor | None = None

    def reset_planner(self) -> None:
        self._prev_mppi_mean = None

    @torch.no_grad()
    def _rollout_value_and_risk(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate N candidate trajectories of shape (H, N, action_dim) with explicit analytical smoothness cost."""
        H, N, _ = actions.shape
        gamma = float(self.tcfg["gamma"])
        gamma_c = float(self.tcfg["gamma_cost"])
        kappa_unc = float(self.mppi_cfg["kappa_unc"])
        w_sv = float(self.mppi_cfg.get("w_mppi_smooth_v", 0.6))
        w_sw = float(self.mppi_cfg.get("w_mppi_smooth_w", 1.2))

        # Compute scale-normalized per-step average risk in ~[0, 1] (no infinite-horizon scale explosion!)
        z = z0.expand(N, -1)
        a_prev = prev_action.expand(N, -1)
        total_return = torch.zeros((N, 1), device=self.device)
        step_risk_sum = torch.zeros((N, 1), device=self.device)
        disc_r = 1.0

        for t in range(H):
            a_t = actions[t]
            r_t = self.model.reward(z, a_t)
            c_t = self.model.cost_prob(z, a_t)
            z_next, var_t, _ = self.model.next_latent(z, a_t)

            # Explicit analytical smoothness penalty eliminates bang-bang MPPI jitter
            da = a_t - a_prev
            smooth_cost = w_sv * da[:, 0:1].pow(2) + w_sw * da[:, 1:2].pow(2)

            total_return += disc_r * (r_t - smooth_cost)
            step_risk_sum += c_t + kappa_unc * var_t
            disc_r *= gamma
            a_prev = a_t
            z = z_next

        # Terminal value & normalized terminal risk contribution
        a_term, _ = self.model.pi(z, deterministic=True)
        q_term = self.model.q_values(z, a_term).mean(dim=0)
        qc_term = self.model.cost_q_values(z, a_term).max(dim=0).values
        # Convert discounted Cost-Q sum into equivalent per-step average risk via (1 - gamma_c)
        mean_risk = (step_risk_sum / float(H)) + 0.5 * (1.0 - gamma_c) * qc_term

        total_return += disc_r * q_term
        return total_return.squeeze(-1), mean_risk.squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        img: np.ndarray,
        vec: np.ndarray,
        eval_mode: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Select action via Constrained Risk-Aware MPPI + Failsafe braking."""
        self.model.eval()
        img_t = torch.from_numpy(img).unsqueeze(0).to(device=self.device, dtype=torch.float32) / 255.0
        vec_t = torch.from_numpy(vec).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        z0 = self.model.encode(img_t, vec_t, augment=False)  # (1, D)
        return self.plan_from_latent(z0, vec_t, eval_mode)

    @torch.no_grad()
    def plan_from_latent(self, z0: torch.Tensor, vec_t: torch.Tensor, eval_mode: bool):
        """Share an encoded observation with the geometric control head."""

        H = int(self.mppi_cfg["horizon"])
        N = int(self.mppi_cfg["num_samples"] if eval_mode else self.mppi_cfg.get("train_num_samples", self.mppi_cfg["num_samples"]))
        N_pi = min(int(self.mppi_cfg["num_pi_trajs"]), N // 2)
        iters = int(self.mppi_cfg["iterations"] if eval_mode else self.mppi_cfg.get("train_iterations", self.mppi_cfg["iterations"]))
        temp = float(self.mppi_cfg["temperature"])
        min_std = float(self.mppi_cfg["min_std"])
        max_std = float(self.mppi_cfg["max_std"])
        risk_thresh = float(self.mppi_cfg["risk_threshold"])
        emerg_thresh = float(self.mppi_cfg["emergency_threshold"])

        low = self.model.act_low
        high = self.model.act_high

        # 1. Sample N_pi trajectories from Policy Prior for warm-starting
        pi_actions = torch.zeros((H, N_pi, self.model.action_dim), device=self.device)
        z_pi = z0.expand(N_pi, -1)
        for t in range(H):
            a_pi, _ = self.model.pi(z_pi, deterministic=(t == 0 and eval_mode))
            pi_actions[t] = a_pi
            z_pi, _, _ = self.model.next_latent(z_pi, a_pi)

        # 2. Initialize Gaussian sampling distribution:
        # In eval mode, temporally blend Safe Policy Prior (70%) with shifted previous plan (30%) for silky jerk-free flow!
        if eval_mode and self._prev_mppi_mean is not None:
            shifted_prev = torch.cat([self._prev_mppi_mean[1:], self._prev_mppi_mean[-1:]], dim=0)
            mean = 0.70 * pi_actions[:, 0, :] + 0.30 * shifted_prev
        elif eval_mode:
            mean = pi_actions[:, 0, :].clone()
        elif self._prev_mppi_mean is not None:
            mean = torch.cat([self._prev_mppi_mean[1:], self._prev_mppi_mean[-1:]], dim=0)
        else:
            mean = pi_actions[:, 0, :].clone()
        std = torch.full((H, self.model.action_dim), max_std, device=self.device)

        best_risk_val = 0.0
        safe_frac = 1.0
        failsafe_triggered = 0.0

        # 3. Iterative Risk-Filtered MPPI (run inside AMP autocast on CUDA for fast rollouts)
        prev_action = vec_t[:, :2]
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            for _ in range(iters):
                noise = torch.randn((H, N - N_pi, self.model.action_dim), device=self.device)
                sampled = mean.unsqueeze(1) + std.unsqueeze(1) * noise
                sampled = torch.clamp(sampled, low, high)
                actions = torch.cat([pi_actions, sampled], dim=1)  # (H, N, act_dim)

                returns, risks = self._rollout_value_and_risk(z0, actions, prev_action)
                returns = returns.float()
                risks = risks.float()

                safe_mask = risks <= risk_thresh
                safe_frac = float(safe_mask.float().mean().item())
                w_mppi_risk = float(self.mppi_cfg.get("w_mppi_risk", 4.0))

                if safe_mask.any():
                    # Filter: optimize return minus mild risk cost among safe trajectories
                    safe_idx = torch.nonzero(safe_mask, as_tuple=False).squeeze(-1)
                    cand_actions = actions[:, safe_idx, :]
                    cand_scores = returns[safe_idx] - 0.5 * w_mppi_risk * risks[safe_idx]
                else:
                    # Smooth risk-penalized fallback: steer around hazard rather than freezing in place!
                    cand_actions = actions
                    cand_scores = returns - w_mppi_risk * risks

                # Top-k elite weighting (keeps MPPI sharp and clean)
                k = min(32, cand_scores.shape[0])
                top_scores, top_idx = torch.topk(cand_scores, k=k, dim=0)
                elite_actions = cand_actions[:, top_idx, :]

                score_max = top_scores.max()
                weights = torch.exp((top_scores - score_max) / max(1e-4, temp))
                weights = weights / (weights.sum() + 1e-8)

                w_view = weights.view(1, k, 1)
                mean = (w_view * elite_actions).sum(dim=1)
                var = (w_view * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1)
                std = torch.clamp(torch.sqrt(var + 1e-6), min_std, max_std)
                best_risk_val = float(risks.min().item())

        self._prev_mppi_mean = mean.clone()
        chosen = mean[0].clone()

        # Lightweight temporal EMA low-pass in eval mode (eliminates high-frequency steering jitter while keeping crisp 0.0 stops)
        ema_alpha = float(self.mppi_cfg.get("action_ema_alpha", 0.68))
        if eval_mode and ema_alpha < 0.999 and float(chosen[0].item()) > 0.10 and float(prev_action[0, 0].item()) > 0.05:
            chosen = ema_alpha * chosen + (1.0 - ema_alpha) * prev_action[0]
            chosen = torch.clamp(chosen, low, high)

        if not eval_mode:
            chosen = chosen + torch.randn_like(chosen) * std[0] * 0.25
            chosen = torch.clamp(chosen, low, high)

        # 4. Soft Emergency Slowdown ONLY on extreme imminent crash risk (never freeze steering!)
        if eval_mode and best_risk_val > emerg_thresh:
            chosen[0] = chosen[0] * 0.4
            failsafe_triggered = 1.0

        plan_info = {
            "min_pred_risk": best_risk_val,
            "safe_traj_frac": safe_frac,
            "failsafe": failsafe_triggered,
        }
        return chosen.cpu().numpy(), plan_info

    def update(self, batch: Dict[str, torch.Tensor], bc_weight: float = 0.0, *, world_model: bool = True) -> Dict[str, float]:
        """Joint Risk-Aware TD-MPC2 world model + safe policy prior update (optional BC warmup during offline pretrain)."""
        self.model.train()
        imgs = batch["imgs"]         # (H+1, B, C, H_img, W_img)
        vecs = batch["vecs"]         # (H+1, B, vec_dim)
        actions = batch["actions"]   # (H, B, act_dim)
        rewards = batch["rewards"]   # (H, B, 1)
        costs = batch["costs"]       # (H, B, 1)
        aux_gts = batch["aux_gts"]   # (H+1, B, aux_dim)
        dones = batch["dones"]       # (H, B, 1)

        H, B = actions.shape[:2]
        gamma = float(self.tcfg["gamma"])
        gamma_c = float(self.tcfg["gamma_cost"])
        rho = float(self.tcfg["rho"])

        # Encode ground-truth next observations with stop-gradient for consistency targets
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            next_z_targets = [
                self.model.encode(imgs[t + 1], vecs[t + 1], augment=True) for t in range(H)
            ]
            # Compute TD targets for reward Q and conservative cost Q
            td_targets = []
            cost_td_targets = []
            for t in range(H):
                z_tp1 = next_z_targets[t]
                a_tp1, _ = self.model.pi(z_tp1, deterministic=False)
                # Random 2-subset min over target Q ensemble
                q_all = self.target_model.q_values(z_tp1, a_tp1)  # (num_q, B, 1)
                perm = torch.randperm(self.model.num_q, device=self.device)[:2]
                q_next = q_all[perm].min(dim=0).values
                td_targets.append((rewards[t] + gamma * (1.0 - dones[t]) * q_next).float())

                # Conservative MAX over target Cost Q ensemble
                qc_next = self.target_model.cost_q_values(z_tp1, a_tp1).max(dim=0).values
                cost_td_targets.append((costs[t] + gamma_c * (1.0 - dones[t]) * qc_next).float())

        # Multi-step autoregressive rollout from z_0
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            z = self.model.encode(imgs[0], vecs[0], augment=True)
            z0_live = z
            zs_for_pi = [z.detach()]

            loss_cons = torch.tensor(0.0, device=self.device)
            loss_rew = torch.tensor(0.0, device=self.device)
            loss_q = torch.tensor(0.0, device=self.device)
            loss_cost = torch.tensor(0.0, device=self.device)
            loss_qc = torch.tensor(0.0, device=self.device)
            loss_aux = F.mse_loss(self.model.aux_predict(z).float(), aux_gts[0])

            for t in range(H):
                w_t = rho ** t
                a_t = actions[t]

                # Shared critic targets, BC, auxiliary labels and sequence weights.
                q_logits = self.model.q_logits(z, a_t).float()
                q_target_dist = self.model.two_hot(td_targets[t]).unsqueeze(0)
                loss_q = loss_q + w_t * (-(q_target_dist * F.log_softmax(q_logits, dim=-1)).sum(dim=-1).mean())

                qc_preds = self.model.cost_q_values(z, a_t).float()
                loss_qc = loss_qc + w_t * F.mse_loss(qc_preds, cost_td_targets[t].unsqueeze(0).expand_as(qc_preds))

                if world_model:
                    rew_logits = self.model.reward_logits(z, a_t).float()
                    rew_target_dist = self.model.two_hot(rewards[t])
                    loss_rew = loss_rew + w_t * (-(rew_target_dist * F.log_softmax(rew_logits, dim=-1)).sum(dim=-1).mean())
                    c_logits = self.model.cost_logits(z, a_t).float()
                    loss_cost = loss_cost + w_t * F.binary_cross_entropy_with_logits(c_logits, costs[t])
                    z_next_mean, _, z_next_all = self.model.next_latent(z, a_t)
                    target_z = next_z_targets[t].unsqueeze(0).expand_as(z_next_all)
                    loss_cons = loss_cons + w_t * F.mse_loss(z_next_all.float(), target_z.float())
                else:
                    # No model predictions or losses. Reuse the actual detached
                    # successor already encoded for the Bellman targets.
                    z_next_mean = next_z_targets[t]

                # 4. Auxiliary perception supervision on predicted latent
                loss_aux = loss_aux + w_t * F.mse_loss(self.model.aux_predict(z_next_mean).float(), aux_gts[t + 1])

                z = z_next_mean
                zs_for_pi.append(z.detach())

            total_wm_loss = (
                float(self.tcfg["w_cons"]) * loss_cons
                + float(self.tcfg["w_reward"]) * loss_rew
                + float(self.tcfg["w_value"]) * loss_q
                + float(self.tcfg["w_cost"]) * loss_cost
                + float(self.tcfg["w_cost_value"]) * loss_qc
                + float(self.tcfg["w_aux"]) * loss_aux
            ) / H

            # Jointly align visual encoder with precise steering/overtaking action targets (prevents detached CNN drift!)
            if bc_weight > 0.0:
                a_enc_det, _ = self.model.pi(z0_live, deterministic=True)
                tgt0 = batch.get("expert_actions", actions)[0]
                boost0 = 1.0 + 2.5 * (tgt0[:, 1:2].abs() > 0.25).float()
                loss_enc_bc = ((a_enc_det.float() - tgt0) ** 2 * boost0).sum() / (boost0.sum() * self.model.action_dim + 1e-6)
                total_wm_loss = total_wm_loss + 2.0 * loss_enc_bc

        self.wm_optim.zero_grad(set_to_none=True)
        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.scale(total_wm_loss).backward()
            self.scaler.unscale_(self.wm_optim)
            nn.utils.clip_grad_norm_(self.model.parameters(), float(self.tcfg["grad_clip_norm"]))
            self.scaler.step(self.wm_optim)
        else:
            total_wm_loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), float(self.tcfg["grad_clip_norm"]))
            self.wm_optim.step()

        # --- Safe Policy Prior update with Lagrangian multiplier ---
        for p in self.model.qs.parameters():
            p.requires_grad_(False)
        for p in self.model.cost_qs.parameters():
            p.requires_grad_(False)

        lag_max = float(self.tcfg.get("lagrange_max", 3.0))
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            z_pi_batch = torch.cat(zs_for_pi[:-1], dim=0)  # (H*B, D)
            a_pi, log_prob = self.model.pi(z_pi_batch, deterministic=False)
            q_pi = self.model.q_values(z_pi_batch, a_pi).float().mean(dim=0)
            qc_pi = self.model.cost_q_values(z_pi_batch, a_pi).float().max(dim=0).values
            # Normalize Cost-Q to per-step average scale so Lagrange balances cleanly with Q
            qc_norm = (1.0 - gamma_c) * qc_pi
            lagrange = torch.exp(self.log_lagrange).detach().clamp(0.05, lag_max)
            # TD3+BC scale normalization (Fujimoto & Gu, NeurIPS 2021): prevents huge Q (~60) from drowning DAgger action precision!
            rl_raw = q_pi - lagrange * qc_pi
            q_scale = rl_raw.abs().mean().detach().clamp(min=1.0)
            pi_loss = (-(rl_raw / q_scale) + float(self.tcfg["entropy_coef"]) * log_prob.float()).mean()

            # Online DAgger + Safe-Prior Anchoring: supervise pi(z) with exact teacher recovery action `expert_actions`
            # on ALL student-visited states (eliminates covariate shift so car recovers cleanly from near-curb states!)
            if bc_weight > 0.0:
                a_pi_det, _ = self.model.pi(z_pi_batch, deterministic=True)
                target_acts = batch.get("expert_actions", actions).reshape(-1, self.model.action_dim)
                # Upweight active overtaking / curb-recovery steering steps (|omega| > 0.25) 3.5x
                steer_boost = 1.0 + 2.5 * (target_acts[:, 1:2].abs() > 0.25).float()
                bc_mse = ((a_pi_det.float() - target_acts) ** 2 * steer_boost).sum() / (steer_boost.sum() * self.model.action_dim + 1e-6)
                pi_loss = pi_loss + bc_weight * bc_mse

        self.pi_optim.zero_grad(set_to_none=True)
        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.scale(pi_loss).backward()
            self.scaler.unscale_(self.pi_optim)
            nn.utils.clip_grad_norm_(self.model.policy.parameters(), float(self.tcfg["grad_clip_norm"]))
            self.scaler.step(self.pi_optim)
            self.scaler.update()
        else:
            pi_loss.backward()
            nn.utils.clip_grad_norm_(self.model.policy.parameters(), float(self.tcfg["grad_clip_norm"]))
            self.pi_optim.step()

        for p in self.model.qs.parameters():
            p.requires_grad_(True)
        for p in self.model.cost_qs.parameters():
            p.requires_grad_(True)

        # Update Lagrange multiplier against normalized per-step cost limit and clamp safely
        cost_limit = float(self.tcfg["cost_limit"])
        lagrange_loss = -self.log_lagrange * (qc_norm.detach().mean() - cost_limit)
        self.lagrange_optim.zero_grad(set_to_none=True)
        lagrange_loss.backward()
        self.lagrange_optim.step()
        with torch.no_grad():
            self.log_lagrange.data.clamp_(-3.0, math.log(lag_max))

        # Soft EMA update of target network
        tau = float(self.tcfg["tau"])
        with torch.no_grad():
            for p, tp in zip(self.model.parameters(), self.target_model.parameters()):
                tp.data.lerp_(p.data, tau)

        return {
            "loss_wm": float(total_wm_loss.item()),
            "loss_cons": float((loss_cons / H).item()),
            "loss_rew": float((loss_rew / H).item()),
            "loss_q": float((loss_q / H).item()),
            "loss_cost": float((loss_cost / H).item()),
            "loss_qc": float((loss_qc / H).item()),
            "loss_aux": float((loss_aux / H).item()),
            "loss_pi": float(pi_loss.item()),
            "lagrange": float(torch.exp(self.log_lagrange).item()),
        }

    def save(self, path: str, step: int) -> None:
        torch.save(
            {
                "step": step,
                "model": self.model.state_dict(),
                "target_model": self.target_model.state_dict(),
                "wm_optim": self.wm_optim.state_dict(),
                "pi_optim": self.pi_optim.state_dict(),
                "log_lagrange": self.log_lagrange.detach().cpu(),
                "cfg": self.cfg,
            },
            path,
        )

    def load(self, path: str, reset_lagrange: bool = False) -> int:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if reset_lagrange:
            # Shape-safe partial transfer (enables seamless 84x84 -> 128x128 resolution upgrade while keeping 90%+ weights!)
            cur_sd = self.model.state_dict()
            src_sd = ckpt["model"]
            filtered = {k: v for k, v in src_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
            skipped = [k for k in src_sd if k not in filtered]
            self.model.load_state_dict(filtered, strict=False)
            t_src = ckpt.get("target_model", src_sd)
            t_filt = {k: v for k, v in t_src.items() if k in cur_sd and cur_sd[k].shape == v.shape}
            self.target_model.load_state_dict(t_filt, strict=False)
            if skipped:
                print(f"[INFO] Partial resolution transfer: loaded {len(filtered)}/{len(cur_sd)} tensors (re-initialized: {skipped})")
            init_val = math.log(max(1e-3, float(self.tcfg["lagrange_init"])))
            self.log_lagrange.data.fill_(init_val)
        else:
            self.model.load_state_dict(ckpt["model"])
            self.target_model.load_state_dict(ckpt["target_model"])
            if "wm_optim" in ckpt:
                self.wm_optim.load_state_dict(ckpt["wm_optim"])
            if "pi_optim" in ckpt:
                self.pi_optim.load_state_dict(ckpt["pi_optim"])
            if "log_lagrange" in ckpt:
                self.log_lagrange.data.copy_(ckpt["log_lagrange"].to(self.device).clamp(-4.0, math.log(20.0)))
        return int(ckpt.get("step", 0))
