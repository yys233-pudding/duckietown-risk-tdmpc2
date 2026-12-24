"""Duck1 B+ inference. All inputs are camera pixels and controller state."""

from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from models import RiskAwareTDMPC2
from models.junction import JunctionRecovery
from models.lane_recovery import turn_speed
from perception.apriltag_signs import SignBehaviorArbiter
from perception.route_stop import RouteStop
from perception.side_stop import SideStop
from perception.sim_stop import calibrated
from envs.duckietown_risk_wrapper import _detect_red_stop_line_ratio

F = 240.0 / math.tan(math.radians(37.5))
MAX_V = 0.10
MAX_W = 6.38 * MAX_V
SCALE = (0.15, 0.36, 0.15, 0.2, 0.24, 0.55, 0.55, 0.55, 1, 1, 1, 1)
OFFSET = (-0.08, 0, -0.08, -0.08, -0.08, 0.7, 0.7, 0.7, 0, 0, 0, 0)


class View:
    """Map the calibrated raw lens to the simulator rays, leaving missing rays black."""

    def __init__(self, width, height, K, D, model):
        if model != "plumb_bob" or len(D) != 5:
            raise ValueError("Expected five-coefficient plumb_bob calibration")
        self.shape = (height, width)
        k = np.asarray(K, np.float64).reshape(3, 3)
        d = np.asarray(D, np.float64)
        if not (
            np.isfinite(k).all() and np.isfinite(d).all() and min(k[0, 0], k[1, 1]) > 0
        ):
            raise ValueError("Invalid intrinsics")
        new = np.array([[F, 0, 720], [0, F, 240], [0, 0, 1.0]], np.float64)
        x, y = cv2.initUndistortRectifyMap(k, d, None, new, (1440, 480), cv2.CV_32FC1)
        valid = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
        if not valid[:, 480:960].all():
            raise ValueError("75 degree driving crop not fully covered")
        x[~valid] = -1
        y[~valid] = -1
        self.maps = cv2.convertMaps(x, y, cv2.CV_16SC2)
        self.wide = np.zeros((480, 1440, 3), np.uint8)
        self.central = (slice(None), slice(480, 960))
        self.margins = (
            (slice(64, 320), slice(None, 480)),
            (slice(64, 320), slice(960, None)),
        )

        # Solve the two image-edge intersections along each principal
        # ray axis. Include the half-pixel margins of the physical image.
        def extent(axis, size):
            k1, k2, p1, p2, k3 = d
            focal, center = k[axis, axis], k[axis, 2]
            tangential = p1 if axis else p2
            total = 0.0
            for sign in (-1, 1):

                def project(r):
                    t = sign * r
                    r2 = t * t
                    radial = 1 + r2 * (k1 + r2 * (k2 + k3 * r2))
                    return center + focal * (t * radial + 3 * tangential * r2)

                lo, hi = 0.0, 3.0
                for _ in range(40):
                    mid = (lo + hi) * 0.5
                    if -0.5 <= project(mid) < size - 0.5:
                        lo = mid
                    else:
                        hi = mid
                total += math.degrees(math.atan(lo))
            return round(total, 2)

        self.coverage = dict(
            raw=[width, height],
            valid_fraction=round(float(valid.mean()), 4),
            horizontal_deg=extent(0, width),
            vertical_deg=extent(1, height),
            drive_deg=[75, 75],
        )

    def apply(self, bgr, sample_side):
        if bgr.shape[:2] != self.shape:
            raise ValueError("CameraInfo resolution mismatch")
        # SideStop reads just rows 64:320 every third step. Unsampled side
        # pixels in this reusable buffer must not be used by another consumer.
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for roi in ((self.central,) + self.margins if sample_side else (self.central,)):
            cv2.remap(
                rgb,
                self.maps[0][roi],
                self.maps[1][roi],
                cv2.INTER_LINEAR,
                dst=self.wide[roi],
            )
        return self.wide


def forward_normal(d, backend):
    # dt-apriltags uses the opposite tag normal to the simulator's IPPE-square.
    if backend in ("dt_apriltags", "pupil_apriltags"):
        return replace(d, yaw_deg=(d.yaw_deg % 360.0) - 180.0)
    return d


class Controller:
    def __init__(self, path):
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha != meta["sha256"] or meta["group"] != "B":
            raise ValueError("B checkpoint metadata mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["key"] != meta["key"] or state["steps"] != 4000:
            raise ValueError("Invalid training run")
        self.key = state["key"]
        self.net = RiskAwareTDMPC2(meta["config"])
        for name in ("encoder", "policy", "aux_head"):
            getattr(self.net, name).load_state_dict(state["model"][name], strict=True)
        self.net.eval()
        self.scale = torch.tensor(SCALE)
        self.offset = torch.tensor(OFFSET)
        self.center = calibrated(75)
        self.side = SideStop()
        self.center.tag_size_m = self.side.detector.tag_size_m = 0.065
        if (
            self.center.backend == "none"
            or self.side.detector.backend != self.center.backend
        ):
            raise RuntimeError("AprilTag detection unavailable")
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.reset()

    def reset(self):
        self.stack = deque(maxlen=4)
        self.side.reset()
        self.vec = np.zeros(4, np.float32)
        self.arbiter = SignBehaviorArbiter(
            control_hz=15,
            stop_hold_sec=2,
            stop_trigger_dist_m=0.95,
            caution_trigger_dist_m=1.55,
            turn_trigger_dist_m=1.15,
            stop_cooldown_sec=7,
        )
        self.follow = JunctionRecovery()
        self.route = RouteStop()
        self.step = 0
        self.red_hold = 0
        self.red_cooldown = 0

    @torch.no_grad()
    def infer(self, rgb):
        frame = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA).transpose(
            2, 0, 1
        )
        self.stack.append(frame)
        while len(self.stack) < 4:
            self.stack.append(frame)
        im = torch.from_numpy(np.concatenate(self.stack))[None].float() / 255
        z = self.net.encode(im, torch.from_numpy(self.vec)[None], augment=False)
        pred = self.net.aux_predict(z)[0] * self.scale + self.offset
        actor = self.net.pi(z, deterministic=True)[0][0].numpy()
        if not torch.isfinite(pred).all() or not np.isfinite(actor).all():
            raise ValueError("Non-finite model output")
        return actor, pred

    def detect(self, wide):
        native = self.center.detect(wide[:, 480:960])
        return self.side.supplement(wide, native, self.step)

    def control(self, wide, dt=1 / 15):
        if wide.shape != (480, 1440, 3):
            raise ValueError("Wrong virtual camera")
        rgb = wide[:, 480:960]
        detection = self.worker.submit(self.detect, wide)
        actor, pred = self.infer(rgb)
        dets = detection.result()
        dets = [forward_normal(d, self.center.backend) for d in dets]
        # Integrate commanded metres and radians using the low speed physical limits.
        motion = self.vec.copy()
        motion[0] *= MAX_V * dt / 0.02325
        motion[1] *= MAX_W * dt / 0.148
        dec = self.route.update(self.arbiter, dets, pred, motion, rgb)
        v, w = self.follow.follow(pred, rgb, motion, actor, dec.speed_cap)
        v, w = self.route.speed(v, w)
        requested = w
        v, w = self.arbiter.apply_to_action(v, w, dec)
        if dec.forbid_left or dec.forbid_right:
            v = turn_speed(v, requested, w)
        if not np.isfinite([v, w]).all():
            raise ValueError("Non-finite command")
        # No simulator state on the robot. Latch a visible stripe for a full hold.
        red = _detect_red_stop_line_ratio(rgb) > 0.075
        if self.red_cooldown:
            self.red_cooldown -= 1
        elif red or self.red_hold:
            self.red_hold += 1
            v = w = 0.0
            if self.red_hold >= 30:
                self.red_cooldown = 70
                self.red_hold = 0
        if dec.force_stop or v <= 0:
            v = w = 0.0
        else:
            v = min(v, float(self.vec[0]) + 0.22)
            w = float(np.clip(w, self.vec[1] - 0.28, self.vec[1] + 0.28))
        self.vec[:] = (v, w, self.red_hold / 30, float(self.red_cooldown > 0))
        self.step += 1
        return (
            float(v) * MAX_V,
            float(w) * MAX_W,
            dict(
                action=dec.action_mode,
                stop=self.route.info["choice"],
                red=bool(red),
                tags=[d.tag_id for d in dets],
                d=round(float(pred[0]), 4),
                phi=round(float(pred[1]), 4),
                guard=bool(self.follow.trace.get("guard")),
            ),
        )
