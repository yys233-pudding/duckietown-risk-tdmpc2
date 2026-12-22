"""A/B/C/D matched training. E only switches on MPPI at evaluation time."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from models import RiskAwareTDMPC2Agent
from scripts.train_ablation import FixedReplay, SEEDS, H
from scripts.train_frozen import digest
from train import set_seed

GROUPS = ("A", "B", "C", "D")
BATCH = 32
UPDATES = 4000
WEIGHTS = Path("runs/joint/weights")
SCALE = [0.15, 0.36, 0.15, 0.2, 0.24, 0.55, 0.55, 0.55, 1.0, 1.0, 1.0, 1.0]
OFFSET = [-0.08, 0.0, -0.08, -0.08, -0.08, 0.7, 0.7, 0.7, 0.0, 0.0, 0.0, 0.0]


def config():
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    cfg["env"].update(camera_width=64, camera_height=64)
    cfg["model"]["aux_dim"] = 12
    cfg["train"].update(
        batch_size=BATCH,
        horizon=H,
        lr=0.00045,
        enc_lr_scale=0.65,
        use_amp=False,
        w_aux=0.0,
    )
    return cfg


def preview(out):
    return out * out.new_tensor(SCALE) + out.new_tensor(OFFSET)


def geometry_loss(out, y):
    # Same 12 targets as LanePreview, normalized lane regression, two binary logits and masked gap.
    residual = (preview(out)[..., :8] - y[..., :8]) / out.new_tensor(SCALE[:8])
    lane = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.15)
    gaps = y[..., 8:10]
    active = (gaps < 1).float()
    detect = F.binary_cross_entropy_with_logits(
        out[..., 8:10], active, weight=1 + 2 * active
    )
    gap = ((out[..., 10:12] - (1 - gaps)).abs() * active).mean()
    return lane + 0.3 * detect + 2.4 * gap


def regression(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def train_step(agent, b, group):
    """Keep the actor and critic on identical real states across all cells.
    Only C/D unroll dynamics. Only B/D can read the training geometry labels.
    """
    if group not in GROUPS:
        raise ValueError(group)
    net = agent.model
    tc = agent.tcfg
    a = b["actions"]
    h, n = a.shape[:2]
    all_z = net.encode(
        b["imgs"].flatten(0, 1), b["vecs"].flatten(0, 1), augment=False
    ).reshape(h + 1, n, -1)
    z = all_z[:-1].flatten(0, 1)
    actual = a.flatten(0, 1)
    nxt = all_z[1:].flatten(0, 1).detach()
    r = b["rewards"].flatten(0, 1)
    cost = b["costs"].flatten(0, 1)
    live = 1 - b["dones"].flatten(0, 1)
    with torch.no_grad():
        a1, _ = net.pi(nxt)
        ensemble = agent.target_model.q_values(nxt, a1)
        subset = torch.randperm(net.num_q, device=agent.device)[:2]
        q1 = ensemble[subset].min(0).values
        qc1 = agent.target_model.cost_q_values(nxt, a1).max(0).values
        q_target = net.two_hot(r + tc["gamma"] * live * q1)
        cost_target = cost + tc["gamma_cost"] * live * qc1
    q = regression(net.q_logits(z, actual), q_target)
    qc = net.cost_q_values(z, actual)
    cq = F.mse_loss(qc, cost_target.expand_as(qc))

    # A common expert anchor trains the visual encoder and actor in every cell.
    predicted = net.pi(z, deterministic=True)[0]
    target = b["expert_actions"].flatten(0, 1)
    w = 1 + 2.5 * (target[:, 1:2].abs() > 0.25).float()
    bc = ((predicted - target).square() * w).mean() / w.mean()
    # Critic parameters receive TD gradients only. Stop actor RL gradients at the encoder.
    net.qs.requires_grad_(False)
    net.cost_qs.requires_grad_(False)
    proposal, lp = net.pi(z.detach())
    value = net.q_values(z.detach(), proposal).mean(0)
    risk = net.cost_q_values(z.detach(), proposal).max(0).values
    net.qs.requires_grad_(True)
    net.cost_qs.requires_grad_(True)
    score = value - agent.log_lagrange.exp().detach() * risk
    rl = (
        -score / score.abs().mean().detach().clamp(min=1) + tc["entropy_coef"] * lp
    ).mean()

    geometry = transition = reward = hazard = future = z.new_zeros(())
    if group in ("B", "D"):
        geometry = geometry_loss(net.aux_predict(z), b["aux_gts"][:-1].flatten(0, 1))
    if group in ("C", "D"):
        states = [all_z[0]]
        for t in range(h):
            new, _, stack = net.next_latent(states[-1], a[t])
            transition = (
                transition + (stack - all_z[t + 1].detach()).square().mean() / h
            )
            states.append(new)
        roll = torch.cat(states[:-1])
        reward = regression(net.reward_logits(roll, actual), net.two_hot(r))
        hazard = F.binary_cross_entropy_with_logits(net.cost_logits(roll, actual), cost)
        if group == "D":
            future = geometry_loss(
                net.aux_predict(torch.cat(states[1:])), b["aux_gts"][1:].flatten(0, 1)
            )
    loss = (
        25 * bc
        + 0.1 * rl
        + 0.25 * (q + cq)
        + geometry
        + 10 * transition
        + 0.25 * reward
        + hazard
        + 0.5 * future
    )
    agent.wm_optim.zero_grad(set_to_none=True)
    agent.pi_optim.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), tc["grad_clip_norm"])
    agent.wm_optim.step()
    agent.pi_optim.step()
    agent.lagrange_optim.zero_grad(set_to_none=True)
    dual = -agent.log_lagrange * (
        (1 - tc["gamma_cost"]) * risk.detach().mean() - tc["cost_limit"]
    )
    dual.backward()
    agent.lagrange_optim.step()
    with torch.no_grad():
        agent.log_lagrange.clamp_(-3.0, math.log(tc["lagrange_max"]))
        for part in ("qs", "cost_qs"):
            for p, tp in zip(
                getattr(net, part).parameters(),
                getattr(agent.target_model, part).parameters(),
            ):
                tp.lerp_(p, tc["tau"])
    return dict(
        loss=loss.detach(),
        bc=bc.detach(),
        rl=rl.detach(),
        q=q.detach(),
        cq=cq.detach(),
        geometry=geometry.detach(),
        transition=transition.detach(),
        reward=reward.detach(),
        hazard=hazard.detach(),
        future=future.detach(),
    )


@torch.no_grad()
def validate(net, data, group, device):
    net.eval()
    errors = []
    for i in range(0, len(data.val), 64):
        ids = data.val[i : i + 64]
        z = net.encode(
            data.imgs(ids, device), torch.from_numpy(data.data["vecs"][ids]).to(device)
        )
        actions = net.pi(z, deterministic=True)[0].cpu().numpy()
        err = np.abs(actions - data.data["expert_actions"][ids])
        if group in ("B", "D"):
            p = preview(net.aux_predict(z)).cpu().numpy()
            y = data.data["aux_gts"][ids]
            err = np.c_[
                err, np.abs(p[:, :4] - y[:, :4]), (p[:, 8] > 0) != (y[:, 8] < 1)
            ]
        errors.append(err)
    return dict(
        zip(
            ["v", "w", "d", "phi", "y19", "y31", "ego_error"],
            np.concatenate(errors).mean(0).tolist(),
        )
    )


def train(data, group, seed, device, steps, folder):
    key = f"{group}_{seed}"
    path = folder / f"{key}.pt"
    if path.exists():
        raise FileExistsError(path)
    set_seed(seed)
    cfg = config()
    agent = RiskAwareTDMPC2Agent(cfg, device)
    net = agent.model
    initial = digest(net)
    schedule = np.random.default_rng(seed).choice(data.starts, (steps, BATCH))
    meta = dict(
        key=key,
        seed=seed,
        group=group,
        device=str(device),
        updates=steps,
        config=cfg,
        initial=initial,
        schedule=hashlib.sha256(schedule.tobytes()).hexdigest(),
        data=data.manifest,
        log=[],
    )
    start = time.monotonic()
    for step, ids in enumerate(schedule, 1):
        mult = 0.1 + 0.45 * (1 + math.cos(math.pi * (step - 1) / steps))
        for g, scale in zip(
            [*agent.wm_optim.param_groups, *agent.pi_optim.param_groups],
            [cfg["train"]["enc_lr_scale"], 1.0, 1.0],
        ):
            g["lr"] = mult * scale * cfg["train"]["lr"]
        batch = data.batch(ids, device)
        if group in ("A", "C"):
            del batch["aux_gts"]
        losses = train_step(agent, batch, group)
        if step == 1 or step % 200 == 0 or step == steps:
            log = dict(
                step=step,
                seconds=round(time.monotonic() - start, 1),
                **{k: v.item() for k, v in losses.items()},
            )
            if not all(math.isfinite(v) for v in log.values()):
                raise ValueError(log)
            meta["log"].append(log)
            print(key, log, flush=True)
    meta["val"] = validate(net, data, group, device)
    print(key, "validation", meta["val"], flush=True)
    keys = ["encoder", "policy"]
    if group in ("B", "D"):
        keys.append("aux_head")
    if group == "D":
        keys.extend(["dynamics_ensemble", "qs", "cost_qs", "reward_head", "cost_head"])
    state = {
        k: {a: t.cpu() for a, t in getattr(net, k).state_dict().items()} for k in keys
    }
    torch.save(dict(key=key, model=state, steps=steps), path)
    meta["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WEIGHTS)
    p.add_argument("--data", type=Path, default=Path("runs/joint/data"))
    p.add_argument("--device", default="mps")
    p.add_argument("--updates", type=int, default=UPDATES)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=("D", "B", "A", "C"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    dataset = FixedReplay(args.data, holdout=3)
    print(dataset.manifest, flush=True)
    for seed in args.seeds:
        for group in args.groups:
            train(
                dataset, group, seed, torch.device(args.device), args.updates, args.out
            )
