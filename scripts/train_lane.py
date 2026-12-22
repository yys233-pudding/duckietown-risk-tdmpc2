"""Train a road preview network, reserving the last six layouts of each map."""

import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models.lane_recovery import LanePreview
from train import set_seed


def train(args):
    set_seed(args.seed)
    torch.set_num_threads(3)
    records = []
    for name in ("loop_empty", "zigzag_dists", "ETHZ_loop", "4way", "udem1_empty"):
        with np.load(args.data / f"{name}.npz") as raw:
            records.append((raw["views"], raw["targets"]))
    x, y = [torch.from_numpy(np.concatenate(z)) for z in zip(*records)]
    x = x.permute(0, 3, 1, 2)
    assert len(x) == 36000
    valid = torch.arange(len(x)) % 7200 >= 6480
    tr = torch.where(~valid)[0]
    va = torch.where(valid)[0]
    net = LanePreview().to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.005)
    best = float("inf")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        net.train()
        order = tr[torch.randperm(len(tr))]
        for group in opt.param_groups:
            group["lr"] = 0.00008 + 0.0010 * (
                1 + math.cos(math.pi * epoch / args.epochs)
            )
        for ids in order.split(128):
            obs = x[ids].to(args.device)
            target = y[ids].to(args.device)
            pred = net(obs)
            err = (pred[:, :8] - target[:, :8]) / net.scale[:8]
            geometry = F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.15)
            gaps = target[:, 8:10]
            active = (gaps < 1.0).float()
            detection = F.binary_cross_entropy_with_logits(
                pred[:, 8:10], active, weight=1 + 2 * active
            )
            gap_error = ((pred[:, 10:12] - (1.0 - gaps)).abs() * active).mean()
            loss = geometry + 0.3 * detection + 2.4 * gap_error
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(x[ids].to(args.device)).cpu() for ids in va.split(128)])
            t = y[va]
            close = (t[:, 8:10] > 0.18) & (t[:, 8:10] < 0.68)
            prob = p[:, 8:10].sigmoid()
            mae = (p[:, :5] - t[:, :5]).abs().mean(0)
            gap = (p[:, 10:12][close] - (1.0 - t[:, 8:10][close])).abs().mean()
            miss = (prob[close] < 0.5).float().mean()
            fp = (prob[t[:, 8:10] > 1.0] > 0.5).float().mean()
            score = float(mae[2:4].mean() + 0.3 * gap + 0.1 * (miss + fp))
            print(
                epoch + 1,
                "MAE",
                *[round(float(a), 5) for a in mae],
                "gap miss fp score",
                *[round(float(a), 5) for a in [gap, miss, fp, score]],
                flush=True,
            )
            if score < best:
                best = score
                torch.save(
                    dict(
                        net={k: v.cpu() for k, v in net.state_dict().items()},
                        seed=args.seed,
                        epoch=epoch + 1,
                        score=best,
                    ),
                    args.out,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--data", type=Path, default=Path("runs/lane/labels"))
    parser.add_argument("--out", type=Path, default=Path("runs/lane/lanes.pt"))
    train(parser.parse_args())
