"""Decode STOP from the side margins of one rectilinear RGB image."""

from dataclasses import replace
from perception.sim_stop import calibrated


class SideStop:
    width = 1440
    margin = (width - 480) // 2

    def __init__(self):
        # The vertical FOV and pixel pitch of the policy crop remain unchanged.
        self.detector = calibrated(75, top=64)
        self.detector.cx = self.width / 2
        self.reset()

    def reset(self):
        self.previous = {}

    def supplement(self, frame, native, step):
        self.raw = []
        self.accepted = None
        if step % 3 or any(d.label == "stop" for d in native):
            return native
        for d in self.detector.detect(frame[64:320]):
            if d.label != "stop" or d.dist_m > 0.95:
                continue
            corners = d.corners.copy()
            corners[:, 1] += 64
            d = replace(d, corners=corners, center=(d.center[0], d.center[1] + 64))
            self.raw.append(d)
            key = (d.tag_id, d.center[0] < self.width / 2)
            prior = self.previous.get(key)
            self.previous[key] = (step, d)
            if prior:
                t, last = prior
                if (
                    0 < step - t <= 6
                    and abs(d.dist_m - last.dist_m) < 0.20
                    and abs(d.center[0] - last.center[0]) < 170
                ):
                    self.accepted = d
                    return sorted([*native, d], key=lambda item: item.dist_m)
        return native
