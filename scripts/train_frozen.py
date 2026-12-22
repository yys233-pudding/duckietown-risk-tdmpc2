"""Frozen encoders. Matched fresh BC actors and ridge probes, no future or preview inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from models import RiskAwareTDMPC2Agent
from scripts.train_ablation import FixedReplay, SEEDS, optimize
from train import set_seed

GROUPS = ("random", "bc", "free", "wm")
TEST = Path("runs/frozen/data")
BATCH = 64
STEPS = 2000


def digest(*modules):
    h = hashlib.sha256()
    for module in modules:
        for v in module.state_dict().values():
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def indices(data, training):
    ep = data.data["episode"]
    same = ep[:-1] == ep[1:]
    if training:
        same &= ~data.data["val"][:-1]
    return np.flatnonzero(same)


@torch.no_grad()
def features(model, data, idx, device):
    outputs = []
    for i in range(0, len(idx), 96):
        ids = idx[i : i + 96]
        vec = torch.from_numpy(data.data["vecs"][ids]).to(device)
        outputs.append(model.encode(data.imgs(ids, device), vec, augment=False).cpu())
    return torch.cat(outputs)


def ridge(x, y, test):
    # Fixed penalty. Center using training means only, no intercept penalty.
    x = x.astype(np.float64)
    mu = x.mean(0)
    x -= mu
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean(0)))
    return (test - mu) @ w + y.mean(0)


def train_one(cfg, train, test, group, seed, device, folder, steps):
    key = f"{group}_{seed}"
    path = folder / key
    if path.with_suffix(".pt").exists():
        raise FileExistsError(key)
    set_seed(seed)
    net = RiskAwareTDMPC2Agent(cfg, torch.device("cpu")).model
    initial = digest(net.encoder, net.policy)
    source = None
    if group != "random":
        base = Path("weights/ablation") / key
        meta = json.loads(base.with_suffix(".json").read_text())
        source = hashlib.sha256(base.with_suffix(".pt").read_bytes()).hexdigest()
        if (source, initial, train.manifest, seed, group) != (
            meta["sha256"],
            meta["initial"],
            meta["data"],
            meta["seed"],
            meta["arm"],
        ):
            raise ValueError(f"unmatched source {key}")
        state = torch.load(
            base.with_suffix(".pt"), map_location="cpu", weights_only=True
        )
        net.encoder.load_state_dict(state["encoder"])
    set_seed(seed + 9100)
    fresh = RiskAwareTDMPC2Agent(cfg, torch.device("cpu")).model.policy
    net.policy = fresh
    net.requires_grad_(False).eval()
    enc = digest(net.encoder)
    actor = digest(net.policy)
    ti, vi = indices(train, True), indices(test, False)
    net.encoder.to(device)
    x = features(net, train, ti, device)
    xt = features(net, test, vi, device)
    net.encoder.cpu()
    print(key, "features", x.shape, xt.shape, flush=True)
    schedule = np.random.default_rng(seed + 9100).integers(len(x), size=(steps, BATCH))
    net.policy.requires_grad_(True).train()
    opt = torch.optim.Adam(net.policy.parameters(), lr=cfg["train"]["lr"])
    y = torch.from_numpy(train.data["expert_actions"][ti])
    logs = []
    for step, ids in enumerate(schedule, 1):
        a = net.pi(x[ids], deterministic=True)[0]
        labels = y[ids]
        w = 1 + 2.5 * (labels[:, 1:2].abs() > 0.25).float()
        loss = ((a - labels).square() * w).mean() / w.mean()
        if not torch.isfinite(loss):
            raise ValueError((key, step))
        optimize(opt, loss)
        if step % 500 == 0 or step == steps:
            logs.append([step, loss.item()])
    net.policy.eval()
    if (
        enc != digest(net.encoder)
        or actor == digest(net.policy)
        or any(t.grad is not None for t in net.encoder.parameters())
    ):
        raise RuntimeError("Freeze check failed")
    with torch.no_grad():
        pred = net.pi(xt, deterministic=True)[0].numpy()
    aux = ridge(x.numpy(), train.data["aux_gts"][ti, :3], xt.numpy())
    errors = np.abs(
        np.c_[
            pred - test.data["expert_actions"][vi],
            (aux - test.data["aux_gts"][vi, :3]) * [50, 180 / np.pi, 200],
        ]
    )
    episodes = test.data["episode"][vi]
    metrics = ["speed", "steer", "lateral_cm", "heading_deg", "gap_cm"]

    def summary(e):
        return dict(n=len(e), **dict(zip(metrics, e.mean(0).tolist())))

    score = summary(errors)
    print(key, score, flush=True)
    if not np.isfinite(errors).all():
        raise ValueError("Invalid probe")
    target = path.with_suffix(".pt")
    torch.save(
        dict(
            encoder=net.encoder.state_dict(),
            policy=net.policy.state_dict(),
            seed=seed,
            arm=group,
            steps=steps,
        ),
        target,
    )
    result = dict(
        key=key,
        seed=seed,
        source=source,
        initial=initial,
        encoder_before=enc,
        encoder_after=digest(net.encoder),
        actor_before=actor,
        actor_after=digest(net.policy),
        steps=steps,
        batch=BATCH,
        lr=cfg["train"]["lr"],
        schedule=hashlib.sha256(schedule.tobytes()).hexdigest(),
        training=train.manifest,
        testing=test.manifest,
        train_n=len(ti),
        score=score,
        loss=logs,
        episodes={str(e): summary(errors[episodes == e]) for e in np.unique(episodes)},
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/frozen/weights"))
    p.add_argument("--device", default="mps")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    train = FixedReplay(Path("runs/ablation/data"))
    test = FixedReplay(TEST)
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    for seed in args.seeds:
        for group in args.groups:
            train_one(cfg, train, test, group, seed, args.device, args.out, args.steps)
