"""Fixed-replay controls. No pretrained encoder, world model, or preview is loaded."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml
from models import RiskAwareTDMPC2Agent
from models.risk_tdmpc2 import mlp
from train import set_seed

MAPS = ("loop_empty", "ETHZ_loop", "zigzag_dists", "4way", "udem1_empty")
SEEDS = (31, 67, 103)
ARMS = ("bc", "sac", "free", "wm")
H = 3
B = 16


class FixedReplay:
    def __init__(self, folder, holdout=1):
        groups = []
        self.manifest = {}
        for i, name in enumerate(MAPS):
            with np.load(folder / f"{name}.npz") as raw:
                group = {k: raw[k] for k in raw.files}
            ep = group.pop("episode")
            group["episode"] = ep + 100000 * i
            group["val"] = ep > ep.max() - holdout
            groups.append(group)
            digest = hashlib.sha256()
            for key in sorted(group):
                digest.update(group[key].tobytes())
            self.manifest[name] = dict(
                hash=digest.hexdigest(),
                episodes=int(ep.max() + 1),
                transitions=int(len(ep) - ep.max() - 1),
                terminations=int(group["dones"].sum()),
                held_out=int(group["val"].sum() - holdout),
            )
        self.init({key: np.concatenate([g[key] for g in groups]) for key in groups[0]})

    def init(self, data):
        self.data = data
        ep = data["episode"]
        self.first = np.maximum.accumulate(
            np.where(np.r_[True, ep[1:] != ep[:-1]], np.arange(len(ep)), 0)
        )
        self.starts = np.flatnonzero((ep[:-H] == ep[H:]) & ~data["val"][:-H])
        self.val = np.flatnonzero((ep[:-1] == ep[1:]) & data["val"][:-1])
        if not len(self.val) or not len(self.starts):
            raise ValueError("Replay must have train and validation episodes")

    def imgs(self, idx, device):
        frames = np.maximum(idx[..., None] + np.arange(-3, 1), self.first[idx, None])
        x = self.data["frames"][frames].reshape(
            *idx.shape, 12, *self.data["frames"].shape[-2:]
        )
        return torch.from_numpy(x).to(device=device, dtype=torch.float32) / 255.0

    def batch(self, starts, device):
        idx = starts[None, :] + np.arange(H + 1)[:, None]
        batch = {"imgs": self.imgs(idx, device)}
        for key in [
            "vecs",
            "aux_gts",
            "actions",
            "expert_actions",
            "costs",
            "rewards",
            "dones",
        ]:
            ids = idx if key in ["vecs", "aux_gts"] else idx[:-1]
            v = torch.from_numpy(self.data[key][ids]).to(device)
            batch[key] = v.unsqueeze(-1) if v.ndim == 2 else v
        return batch

    @torch.no_grad()
    def validate(self, model, device):
        errors = []
        for i in range(0, len(self.val), 32):
            idx = self.val[i : i + 32]
            vec = torch.from_numpy(self.data["vecs"][idx]).to(device)
            z = model.encode(self.imgs(idx, device), vec, augment=False)
            action = model.pi(z, deterministic=True)[0].cpu().numpy()
            errors.append(np.abs(action - self.data["expert_actions"][idx]))
        return np.concatenate(errors).mean(0).tolist()


def optimize(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 20.0)
    opt.step()


class Baseline:
    """BC or twin-Q SAC on the same recorded transitions. No latent dynamics."""

    def __init__(self, agent, arm):
        self.net = agent.model
        self.arm = arm
        cfg = agent.tcfg
        self.actor = agent.pi_optim
        self.gamma = cfg["gamma"]
        self.tau = cfg["tau"]
        self.alpha = 0.03
        params = [
            dict(
                params=self.net.encoder.parameters(), lr=cfg["lr"] * cfg["enc_lr_scale"]
            )
        ]
        if arm == "sac":
            self.q = nn.ModuleList(
                [mlp(self.net.latent_dim + 2, self.net.mlp_dim, 1) for _ in range(2)]
            ).to(agent.device)
            self.target = deepcopy(self.q).requires_grad_(False)
            params.append(dict(params=self.q.parameters()))
        else:
            params.append(dict(params=self.net.policy.parameters()))
        self.opt = torch.optim.Adam(params, lr=cfg["lr"])

    def update(self, b):
        x, v = b["imgs"].flatten(0, 1), b["vecs"].flatten(0, 1)
        z = self.net.encode(x, v, augment=True).reshape(H + 1, B, -1)
        current = z[:-1].flatten(0, 1)
        if self.arm == "bc":
            pred, _ = self.net.pi(current, deterministic=True)
            labels = b["expert_actions"].flatten(0, 1)
            w = 1 + 2.5 * (labels[:, 1:2].abs() > 0.25).float()
            loss = ((pred - labels).square() * w).mean() / w.mean()
            optimize(self.opt, loss)
            return dict(bc=float(loss.item()))
        with torch.no_grad():
            future = z[1:].flatten(0, 1)
            a, lp = self.net.pi(future)
            sx = torch.cat([future, a], -1)
            value = torch.minimum(
                self.target[0](sx), self.target[1](sx)
            ) - self.alpha * (lp + math.log(2))
            reward = (b["rewards"] - 0.5 * b["costs"]).flatten(0, 1)
            y = reward + self.gamma * (1 - b["dones"].flatten(0, 1)) * value
        sa = torch.cat([current, b["actions"].flatten(0, 1)], -1)
        critic = sum(F.mse_loss(q(sa), y) for q in self.q)
        optimize(self.opt, critic)
        self.q.requires_grad_(False)
        a, lp = self.net.pi(current.detach())
        sa = torch.cat([current.detach(), a], -1)
        actor = (
            self.alpha * (lp + math.log(2))
            - torch.minimum(self.q[0](sa), self.q[1](sa))
        ).mean()
        optimize(self.actor, actor)
        self.q.requires_grad_(True)
        with torch.no_grad():
            for a, bp in zip(self.target.parameters(), self.q.parameters()):
                a.lerp_(bp, self.tau)
        return dict(critic=critic.item(), actor=actor.item())


def train(args, data, arm, seed):
    start = time.monotonic()
    device = torch.device(args.device)
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    cfg["train"].update(batch_size=B, horizon=H, use_amp=False)
    set_seed(seed)
    agent = RiskAwareTDMPC2Agent(cfg, device)
    net = agent.model
    digest = hashlib.sha256()
    for module in [net.encoder, net.policy]:
        for param in module.parameters():
            digest.update(param.detach().cpu().numpy().tobytes())
    baseline = Baseline(agent, arm) if arm in ("bc", "sac") else None
    set_seed(seed + 500)
    schedule = np.random.default_rng(seed).choice(data.starts, (args.updates, B))
    record = dict(
        arm=arm,
        seed=seed,
        device=args.device,
        updates=args.updates,
        horizon=H,
        batch=B,
        initial=digest.hexdigest(),
        schedule=hashlib.sha256(schedule.tobytes()).hexdigest(),
        data=data.manifest,
        log=[],
    )
    prefix = args.out / f"{arm}_{seed}"
    if prefix.with_suffix(".pt").exists():
        raise FileExistsError(prefix)
    for step, ids in enumerate(schedule, 1):
        batch = data.batch(ids, device)
        stats = (
            baseline.update(batch)
            if baseline
            else agent.update(batch, bc_weight=10.0, world_model=arm == "wm")
        )
        if not all(math.isfinite(x) for x in stats.values()):
            raise ValueError((step, stats))
        if step == 1 or step % 200 == 0 or step == len(schedule):
            log = dict(step=step, seconds=round(time.monotonic() - start, 1), **stats)
            record["log"].append(log)
            print(prefix, log, flush=True)
    record["val_mae"] = data.validate(net, device)
    print(prefix, "validation", record["val_mae"], flush=True)
    state = {
        name: {k: v.cpu() for k, v in getattr(net, name).state_dict().items()}
        for name in ("encoder", "policy")
    }
    torch.save(
        dict(**state, arm=arm, seed=seed, steps=args.updates), prefix.with_suffix(".pt")
    )
    record["sha256"] = hashlib.sha256(
        prefix.with_suffix(".pt").read_bytes()
    ).hexdigest()
    prefix.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps")
    p.add_argument("--data", type=Path, default=Path("runs/ablation/data"))
    p.add_argument("--out", type=Path, default=Path("runs/ablation/weights"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--updates", type=int, default=2000)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    data = FixedReplay(args.data)
    print("Replay", data.manifest, flush=True)
    for seed in args.seeds:
        for arm in args.arms:
            train(args, data, arm, seed)
