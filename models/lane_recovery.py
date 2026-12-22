"""Camera-only road preview and two-lane obstacle cues."""

import torch
from torch import nn


class LanePreview(nn.Module):
    # d, phi, three lateral lookahead offsets, three tangent projections,
    # two obstacle logits and two proximity estimates (ego, opposite)
    def __init__(self):
        super().__init__()
        layers = []
        c = 3
        for width in (24, 40, 64, 96):
            layers.extend(
                [
                    nn.Conv2d(c, width, 3, 2, 1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            c = width
        self.net = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(96 * 4 * 4, 192),
            nn.SiLU(),
            nn.Linear(192, 12)
        )
        self.register_buffer(
            "scale",
            torch.tensor(
                [0.15, 0.36, 0.15, 0.2, 0.24, 0.55, 0.55, 0.55, 1.0, 1.0, 1.0, 1.0]
            ),
        )
        self.register_buffer(
            "offset",
            torch.tensor(
                [-0.08, 0.0, -0.08, -0.08, -0.08, 0.7, 0.7, 0.7, 0.0, 0.0, 0.0, 0.0]
            ),
        )

    def forward(self, rgb):
        return self.net(rgb.float() / 255.0 - 0.5) * self.scale + self.offset


class RedBrake:
    """The same camera brake for the preview and no-preview arms."""

    def __init__(self):
        self.frames = 0

    def stop(self, rgb, vec):
        from envs.duckietown_risk_wrapper import _detect_red_stop_line_ratio

        self.ratio = _detect_red_stop_line_ratio(rgb)
        # A nearby cone can also trigger the visual red strip. Once stopped,
        # only continue the hold when the observation timer is actually running.
        self.frames = self.frames + 1 if self.ratio > 0.075 else 0
        return vec[3] < 0.5 and (0 < self.frames <= 6 or vec[2] > 0)


class LaneRecovery:
    """Hybrid controller for daffy static obstacles and fixed camera intrinsics."""

    def __init__(self, path=None):
        if path is None:
            self.model = None
            self.reset()
            return
        self.model = LanePreview()
        self.model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["net"]
        )
        self.model.eval()
        self.reset()

    def reset(self):
        self.gap = None
        self.trace = {}
        self.votes = 0
        self.brake = RedBrake()

    def shift(self, probability, gap, prev_v, other=0.0):
        # Integrate the previous speed command through the near-field camera blind spot.
        if self.gap is not None:
            self.gap -= 0.02325 * prev_v
            if self.gap < -0.18:
                self.gap = None
        if probability > 0.65 and probability > other and 0.10 < gap < 0.86:
            self.votes = min(4, self.votes + 1)
        else:
            self.votes = max(0, self.votes - 1)
        if (
            other > 0.8
            and probability < 0.2
            and self.gap is not None
            and self.gap > 0.28
        ):
            self.gap = None
        if self.votes >= 2 and probability > 0.5 and 0.10 < gap < 0.86:
            if self.gap is None:
                self.gap = gap
            elif self.gap > 0.30 and abs(self.gap - gap) < 0.24:
                self.gap += 0.17 * (gap - self.gap)
        if self.gap is None:
            return 0.025
        blend = max(0.0, min(1.0, (0.87 - self.gap) / 0.51, (self.gap + 0.16) / 0.34))
        return 0.025 + 0.19 * blend

    @torch.no_grad()
    def correct(self, rgb, vec, action, speed_cap, failsafe=False):
        import cv2

        image = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
        pred = self.model(torch.from_numpy(image).permute(2, 0, 1)[None])[0]
        return self.follow(pred, rgb, vec, action, speed_cap, failsafe)

    def follow(self, pred, rgb, vec, action, speed_cap, failsafe=False):
        """Use a shared head prediction instead of running a second visual encoder."""
        d, phi, y1, y2, _, cos1, cos2, _, _, _, prox, _ = pred.tolist()
        prob, other = pred[8:10].sigmoid().tolist()
        shift = self.shift(prob, 1 - prox, float(vec[0]), other)
        # Blend two pure pursuit curvatures; transform the shift using the
        # predicted lane tangent. Normalized daffy w/v gives ~6.38 rad/m.
        k = 2 * (
            0.4 * (y1 + shift * cos1) / 0.19**2 + 0.6 * (y2 + shift * cos2) / 0.31**2
        )
        # Suppress large heading deviations when changing lanes on a straight.
        # Entering an intersection at an angle can switch the nearest branch.
        if self.gap is not None and abs(y2 - d - 0.31 * phi) < 0.045:
            k += 12 * (phi - max(-0.26, min(0.26, phi)))
        if k < -2.0 and shift < 0.06:
            k += 0.32 * (k + 2)
        v0, w0 = (0.65, None) if action is None else map(float, action)
        v = min(
            speed_cap, max(0.52, 0.56 + 0.24 * v0), max(0.47, 0.77 - 0.045 * abs(k))
        )
        if failsafe:
            v = min(v, v0)
        w = v * k / 6.38
        residual = 0.0 if w0 is None else 0.16 * max(-0.45, min(0.45, w0 - w))
        w += 0.15 * (w - float(vec[1])) + residual
        if self.brake.stop(rgb, vec):
            v, w = 0.0, 0.0
        self.trace = {
            key: round(val, 3)
            for key, val in dict(
                dhat=d,
                phat=phi,
                p=prob,
                opposite=other,
                gap=self.gap if self.gap is not None else 2.0,
                shift=shift,
                k=k,
                red=self.brake.ratio,
            ).items()
        }
        return v, max(-1.0, min(1.0, w))


def turn_speed(v, requested_w, allowed_w):
    """Preserve curvature when a turn restriction clips steering, without
    overriding the sign or increasing a lower (including emergency) speed.
    """
    if abs(requested_w) <= 0.13 or requested_w * allowed_w <= 0:
        return v
    return min(v, max(0.08, v * abs(allowed_w / requested_w)))
