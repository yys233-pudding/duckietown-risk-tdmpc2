"""Simulated daffy STOP detector variants. Fixed optics, RGB-only decisions."""

from dataclasses import replace
import math
import cv2
from perception.apriltag_signs import AprilTagSignDetector

WIDE = 120
MODES = ("baseline", "calibrated", "recover", "wide")


def calibrated(fov, scale=1, top=0):
    # 184 px coded square on the 256 px wide, 88 mm billboard.
    f = scale * 240 / math.tan(math.radians(fov / 2))
    return AprilTagSignDetector(
        db_path="configs/apriltagsDB.yaml",
        tag_size_m=0.088 * 184 / 256,
        camera_intrinsics=(f, f, 240.0 * scale, (240.0 - top) * scale),
        min_area_px=100.0 * scale**2,
        max_dist_m=2.6,
    )


class StopRecovery:
    """Retry a high-resolution crop, optionally supplement with wide-angle RGB."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.crop = calibrated(75, 2, 64) if mode in ("recover", "wide") else None
        self.peripheral = calibrated(WIDE) if mode == "wide" else None
        self.reset()

    def reset(self):
        self.last = {}

    def supplement(self, frame, native, wide_frame, step):
        self.retry = []
        self.extra = []
        self.source = "native" if any(d.label == "stop" for d in native) else "none"
        if not self.crop or step % 3 or self.source == "native":
            return native
        crop = cv2.resize(
            frame[64:272], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
        )
        for d in self.crop.detect(crop):
            if d.label == "stop":
                corners = d.corners / 2
                corners[:, 1] += 64
                self.retry.append(
                    replace(
                        d,
                        corners=corners,
                        center=(d.center[0] / 2, d.center[1] / 2 + 64),
                        area_px=d.area_px / 4,
                    )
                )
        if wide_frame is not None and self.peripheral:
            self.extra = [
                d for d in self.peripheral.detect(wide_frame) if d.label == "stop"
            ]
        for source, dets in (("retry", self.retry), ("wide", self.extra)):
            if not dets:
                continue
            d = dets[0]
            key = (source, d.tag_id)
            last = self.last.get(key)
            self.last[key] = (step, d.dist_m)
            if (
                last
                and 0 < step - last[0] <= 6
                and abs(d.dist_m - last[1]) < 0.25
                and d.dist_m <= 0.95
            ):
                self.source = source
                return sorted([*native, d], key=lambda item: item.dist_m)
        return native
