"""Measure the daffy heading convention and normalized steering gain."""

import logging
import math
from pathlib import Path

import numpy as np
import yaml

logging.disable(logging.WARNING)
from envs import make_duckietown_env


def sample(omega):
    cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
    cfg["env"].update(
        stage=1,
        map_name="loop_empty",
        train_maps=["loop_empty"],
        sim_seed=7,
        domain_rand=False,
        dynamics_rand=False,
    )
    env = make_duckietown_env(cfg, False)
    env.reset()
    sim = env.base_env
    for i in range(18):
        pos, angle = sim.cur_pos.copy(), sim.cur_angle
        pose = sim.get_lane_pos2(pos, angle)
        *_, done, info = env.step(np.array([0.6, omega]))
        travel = np.linalg.norm(sim.cur_pos - pos)
        rotation = math.atan2(
            math.sin(sim.cur_angle - angle), math.cos(sim.cur_angle - angle)
        )
        dd = info["gt"]["d"] - pose.dist
        if i in (0, 1, 2, 8, 17):
            print(
                i,
                omega,
                *[round(float(x), 6) for x in (travel, rotation, pose.angle_rad, dd)]
            )
        if done:
            raise RuntimeError("Unexpected termination")
    if omega == 0.0:
        np.testing.assert_allclose(dd, travel * math.sin(pose.angle_rad), atol=0.00005)
    else:
        print("curvature_gain", round(rotation / travel * 0.6 / omega, 3))
    env.close()


if __name__ == "__main__":
    print("step omega travel_m rotation_rad phi_rad delta_d_m")
    for omega in (0.0, 0.2, -0.2):
        sample(omega)
