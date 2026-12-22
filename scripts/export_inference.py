"""Export a standalone, CPU-loadable checkpoint, preserving the learned dual variable."""
import argparse
import hashlib
from pathlib import Path

import torch

from models import RiskAwareTDMPC2Agent


def export(source, output):
    original = torch.load(source, map_location="cpu", weights_only=True)
    data = {k: original[k] for k in ("model", "target_model", "cfg", "step", "log_lagrange")}
    data["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    for name in ("model", "target_model"):
        if not all(torch.isfinite(t).all() for t in data[name].values()):
            raise ValueError(f"Nonfinite {name} weights")
    with output.open("xb") as f:
        torch.save(data, f)
    agent = RiskAwareTDMPC2Agent(data["cfg"], torch.device("cpu"))
    if agent.load(str(output)) != data["step"]:
        raise ValueError("Incorrect training step")
    for name in ("model", "target_model"):
        state = getattr(agent, name).state_dict()
        if not all(torch.equal(state[k], t) for k, t in original[name].items()):
            raise ValueError(f"Export changed {name} weights")
    if not torch.equal(agent.log_lagrange, data["log_lagrange"]):
        raise ValueError("Export changed the dual variable")
    print(output, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.source, args.output)
