"""Per-approach STOP attribution and a visual slowdown before a red stripe."""

import math
import numpy as np


def road_pose(d):
    """Directed lane center at the sign, expressed as (right, forward, right turn)."""
    x, y, z = d.tvec
    pitch = math.radians(19.15)
    forward = 0.066 + z * math.cos(pitch) - y * math.sin(pitch)
    yaw = math.radians(d.yaw_deg)
    theta = math.atan2(-math.sin(yaw), -math.cos(yaw) / math.cos(pitch)) + math.radians(
        8
    )
    theta = math.atan2(math.sin(theta), math.cos(theta))
    return x - 0.175 * math.cos(theta), forward + 0.175 * math.sin(theta), theta


def compatible(pose, pred):
    x, z, t = pose
    # Chord of a circular lane lies halfway between incident and outgoing headings.
    cross = x * math.cos(t / 2) - z * math.sin(t / 2)
    if z < 0.03 or abs(t) > 2.25 or not -0.32 < cross < 0.44:
        return False
    # The geometry head uses positive-left offsets. Reject a conflicting branch.
    path_turn = float(pred[2] - pred[4])
    if abs(t) > 0.93 and (
        path_turn * t < -0.045 or (abs(x) > 0.34 and path_turn * t < 0.018)
    ):
        return False
    return True


def stop_range(x, turn):
    # The peripheral detector samples every third frame. A tilted board
    # can leave the image before another observation within half a metre.
    if abs(x) > 0.37 and abs(turn) > 0.8:
        return 0.74
    if abs(x) > 0.10 and abs(turn) > 0.70:
        return 0.65
    return 0.50


def red_ahead(rgb):
    # Inspect the strip just beyond the existing near-field red detector.
    r, g, b = rgb[261:461:2, 86:394:2].astype(np.float32).transpose(2, 0, 1)
    mask = (r > 145) & (r > 1.65 * g) & (r > 1.65 * b)
    return bool(mask.any(axis=0).mean() > 0.25 and mask.mean() > 0.024)


def clipped_stripe(rgb):
    # At the end of a bend a stripe may enter only the right edge.
    # Start braking before the full central field sees it.
    r, g, b = rgb[274:440:2, 200:480:2].astype(np.float32).transpose(2, 0, 1)
    mask = (r > 145) & (r > 1.65 * g) & (r > 1.65 * b)
    return bool(
        mask[:, -6:].mean() > 0.065
        and mask[:, 45:].mean() > 0.045
        and not mask[:, :40].any()
    )


def stripe_heading(rgb):
    """Angle normal to a long red stripe on the calibrated ground plane."""
    r, g, b = rgb[246:480:2, ::2].astype(np.float32).transpose(2, 0, 1)
    y, x = np.nonzero((r > 145) & (r > 1.65 * g) & (r > 1.65 * b))
    if len(x) < 400:
        return None
    depth = 0.108 / (math.sin(0.33423) + math.cos(0.33423) * (2 * y + 6) / 312.77)
    z = (depth - 0.108 * math.sin(0.33423)) / math.cos(0.33423)
    x = depth * (2 * x - 240) / 312.77
    xx = x - x.mean()
    zz = z - z.mean()
    var_x = xx @ xx
    if var_x / len(x) < 0.001:
        return None
    slope = (xx @ zz) / var_x
    if np.std(zz - slope * xx) > 0.022:
        return None
    return math.atan(slope)


class RouteStop:
    def __init__(self):
        self.distance = 0.0
        self.last = {}
        self.align = None
        self.last_done = False
        self.confirmed_stripe = False
        self.x = self.z = self.turn = 0.0

    def odometry(self, vec):
        ds = 0.02325 * float(vec[0])
        self.distance += ds
        self.turn -= 0.148 * float(vec[1])
        self.x += ds * math.sin(self.turn)
        self.z += ds * math.cos(self.turn)

    def approach(self, pose):
        x, z, t = pose
        c, s = math.cos(self.turn), math.sin(self.turn)
        return self.x + c * x + s * z, self.z - s * x + c * z, self.turn + t

    def served(self, key, place):
        if key not in self.last:
            return False
        previous, dist = self.last[key]
        return (
            self.distance - dist < 1.6
            and math.hypot(place[0] - previous[0], place[1] - previous[1]) < 0.52
            and math.cos(place[2] - previous[2]) > 0.25
        )

    def update(self, arbiter, dets, pred, vec, rgb):
        self.odometry(vec)
        decision = "clear"
        filtered = [d for d in dets if d.label != "stop"]
        stop = next((d for d in dets if d.label == "stop"), None)
        slow = False
        pose = None
        if stop:
            pose = road_pose(stop)
            x, z, t = pose
            key = stop.tag_id
            place = self.approach(pose)
            if arbiter.stop_hold_counter or self.served(key, place):
                decision = "served"
            elif not compatible(pose, pred):
                decision = "other"
            else:
                # A peripheral view can disappear at the apex of a tight bend.
                trigger = stop_range(x, t)
                if stop.dist_m <= trigger:
                    filtered.insert(0, stop)
                    decision = "stop"
                else:
                    decision = "approach"
                    slow = stop.dist_m < 1.2
        # Only a current verified observation can initiate a hold.
        if not arbiter.stop_hold_counter and arbiter.last_sign == "stop":
            arbiter.last_sign = "none"
            arbiter.last_tag_id = -1
            arbiter.memory_steps_left = 0
        dec = arbiter.update(filtered, red_line_visible=False)
        if arbiter.stop_hold_counter == 1:
            self.last[dec.active_tag_id] = (place, self.distance)
        if slow:
            dec.speed_cap = min(dec.speed_cap, 0.55)
        self.min_v = max(0.275, float(vec[0]) - 0.22)
        # From a cold start there is no incoming curvature to preserve.
        self.launch = (
            float(vec[0]) + 0.22 if vec[3] > 0.5 and self.distance > 0.05 else 1.0
        )
        self.red = bool(vec[3] < 0.5 and red_ahead(rgb))
        # A partial peripheral patch alone is weak evidence. Only trust it
        # after a complete stripe stop has established the marking context.
        self.confirmed_stripe |= bool(vec[3] > 0.5)
        self.clipped = bool(
            self.confirmed_stripe and vec[3] < 0.5 and clipped_stripe(rgb)
        )
        self.red = self.red or self.clipped
        self.info = dict(
            clipped=self.clipped,
            choice=decision,
            travel=round(self.distance, 4),
            braking=self.red,
            pose=[round(float(v), 4) for v in pose] if pose else None,
        )
        done = vec[3] > 0.5
        if done and not self.last_done:
            a = stripe_heading(rgb)
            if a is not None and abs(a) > 0.42:
                self.align = a
                self.dist = 0
        self.last_done = done
        if self.align is not None:
            self.dist += float(vec[0]) * 0.02325
            self.align -= float(vec[1]) * 0.148
            if not done or self.dist > 0.20 or abs(self.align) < 0.09:
                self.align = None
        self.info["align"] = self.align
        return dec

    def speed(self, v, w):
        if self.clipped and v > 0:
            w = min(w, -0.5 * v)
        if self.red and v > self.min_v:
            return self.min_v, w * self.min_v / v
        # On release the actuator can only add 0.22 per step. Keep w/v
        # constant so the vehicle does not pivot into the wrong branch.
        if v > self.launch:
            v, w = self.launch, w * self.launch / v
        # A highly oblique approach can send the car between two branches.
        # Apply bounded heading correction only during initial rollout.
        if self.align is not None and v > 0:
            v = min(0.48, v)
            w = v * max(-1.25, min(1.25, 1.9 * self.align))
        return v, w
