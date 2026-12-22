"""Secondary probe of future geometry given the recorded actions. Never drives the car."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from models import RiskAwareTDMPC2Agent
from scripts.train_frozen import (
    TEST,
    GROUPS,
    SEEDS,
    FixedReplay,
    digest,
    features,
    ridge,
)

HORIZON = 3
UNITS = np.array([50, 180 / np.pi, 200.0])


def windows(replay, training):
    d = replay.data
    ep = d["episode"]
    eligible = ep[:-HORIZON] == ep[HORIZON:]
    if training:
        eligible &= ~d["val"][:-HORIZON]
    ids = np.flatnonzero(eligible)
    actions = d["actions"][ids[:, None] + np.arange(HORIZON)].reshape(len(ids), -1)
    target = d["aux_gts"][ids + HORIZON, :3]
    return ids, actions, target


def forecast(train, test, weights, device):
    ti, a, y = windows(train, True)
    vi, b, yt = windows(test, False)
    episodes = test.data["episode"][vi]
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    net = (
        RiskAwareTDMPC2Agent(cfg, torch.device("cpu"))
        .model.eval()
        .requires_grad_(False)
    )
    out = {}
    for key in ["vec"] + [f"{g}_{seed}" for seed in SEEDS for g in GROUPS]:
        if key == "vec":
            x, xt = train.data["vecs"][ti], test.data["vecs"][vi]
        else:
            report = json.loads((weights / f"{key}.json").read_text())
            state = torch.load(
                weights / f"{key}.pt", map_location="cpu", weights_only=True
            )
            net.encoder.load_state_dict(state["encoder"])
            if (
                digest(net.encoder) != report["encoder_before"]
                or report["testing"] != test.manifest
                or report["training"] != train.manifest
            ):
                raise ValueError(key)
            net.encoder.to(device)
            x = features(net, train, ti, device).numpy()
            xt = features(net, test, vi, device).numpy()
            net.encoder.cpu()
        pred = ridge(np.c_[x, a], y, np.c_[xt, b])
        error = np.abs((pred - yt) * UNITS)
        if not np.isfinite(error).all():
            raise ValueError(key)

        def score(e):
            return dict(
                n=len(e),
                **dict(zip(["d3_cm", "phi3_deg", "gap3_cm"], e.mean(0).tolist())),
            )

        out[key] = dict(
            train_n=len(ti),
            horizon=HORIZON,
            score=score(error),
            episodes={str(i): score(error[episodes == i]) for i in np.unique(episodes)},
        )
        print(key, out[key]["score"], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("runs/frozen/weights"))
    p.add_argument("--out", type=Path, default=Path("runs/frozen/forecast.json"))
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    torch.set_num_threads(2)
    result = forecast(
        FixedReplay(Path("runs/ablation/data")),
        FixedReplay(TEST),
        args.weights,
        args.device,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
