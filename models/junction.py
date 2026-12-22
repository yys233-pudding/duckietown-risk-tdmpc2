"""Image-only turn guard for a straight curb across an approaching T junction."""

import math
import numpy as np
from models.lane_recovery import LaneRecovery


def cross_curb(rgb):
    # Backproject the far edge of the white strip onto the ground plane.
    band = rgb[180:340:2, 40:441:20]
    bright = (band.min(2) > 145) & (np.ptp(band, axis=2) < 30)
    col = np.flatnonzero(bright.any(0))
    if len(col) < 16:
        return None
    v = 180 + 2 * bright.argmax(axis=0)[col]
    u = 40 + col * 20
    f = 312.77
    c, s = math.cos(math.radians(19.15)), math.sin(math.radians(19.15))
    depth = 0.108 / (s + c * (v - 240) / f)
    x = (u - 240) * depth / f
    y = 0.066 + depth * (c - s * (v - 240) / f)
    dx = x - x.mean()
    a = dx @ y / (dx @ dx)
    b = y.mean() - a * x.mean()
    if np.max(np.abs(y - a * x - b)) > 0.014:
        return None
    return math.atan(-a), b / math.sqrt(1 + a * a)


class JunctionRecovery(LaneRecovery):
    def reset(self):
        super().reset()
        self.angle = None
        self.remaining = 0
        self.votes_curb = 0
        self.events = 0

    def follow(self, pred, rgb, vec, action, speed_cap, failsafe=False):
        v, w = super().follow(pred, rgb, vec, action, speed_cap, failsafe)
        if self.angle is None:
            curb = cross_curb(rgb)
            if (
                curb
                and 0.12 < curb[0] < 0.65
                and 0.35 < curb[1] < 0.465
                and pred[4] > 0.065
                and w > 0
            ):
                self.votes_curb += 1
                if self.votes_curb >= 2:
                    self.angle, dist = curb
                    # Arc ending parallel to the curb at a nominal 26.7 cm offset.
                    self.radius = (dist - 0.267) / (1 - math.sin(self.angle))
                    self.remaining = 0.52
                    self.events += 1
            else:
                self.votes_curb = 0
        else:
            # Daffy at 15 Hz. Integrate the previous executed normalized commands.
            self.angle += 0.148 * float(vec[1])
            self.remaining -= 0.02325 * float(vec[0])
            if self.remaining <= 0:
                self.angle = None
                self.votes_curb = 0
        if self.angle is not None and 1.3 < self.angle < 1.85:
            # At the turn exit, confirm the orange base at ground level.
            r, g, b = rgb[180:310:3, 105:370:3].transpose(2, 0, 1)
            mask = (r > 175) & (g > 75) & (g < 165) & (b < 50)
            if mask.sum() > 60:
                row = 180 + 3 * np.nonzero(mask)[0].max()
                ray = math.radians(19.15) + math.atan((row - 240) / 312.77)
                self.gap = min(self.gap or 2.0, 0.066 + 0.108 / math.tan(ray) + 0.04)
        if self.angle is not None and v > 0:
            v = min(v, 0.56)
            turn = v / (6.38 * self.radius)
            error = math.pi / 2 - self.angle
            if error > 0.10:
                w = min(turn, 2.4 * error)
            else:
                w = min(w, 2.2 * (error + 0.24))
        self.trace.update(guard=self.angle is not None)
        return v, w
