#!/usr/bin/env python3
"""Duckietown tag36h11 AprilTag Traffic Sign Detector, 3D Pose Estimator, LED & Driving Arbiter.

Supports the full official Duckietown `daffy` apriltagsDB.yaml (552 tag36h11 entries):
  - Traffic Signs (IDs 1-199): stop, yield, duck-crossing, pedestrian, 4-way-intersect,
    T-intersection, right-T-intersect, left-T-intersect, oneway-right, oneway-left,
    no-right-turn, no-left-turn, do-not-enter, t-light-ahead, parking
  - Localization (IDs 300-399), Vehicle (IDs 400-439), StreetName (IDs 440-587)

Detector backend priority:
  1. `dt_apriltags` (official Duckietown daffy Python binding for AprilTag 3)
  2. `pupil_apriltags` (compatible AprilTag 3 binding)
  3. `cv2.aruco` with `DICT_APRILTAG_36h11` (OpenCV >= 4.7 built-in, zero extra deps)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    from dt_apriltags import Detector as _DtAprilTagDetector  # type: ignore
except ImportError:
    _DtAprilTagDetector = None

try:
    from pupil_apriltags import Detector as _PupilAprilTagDetector  # type: ignore
except ImportError:
    _PupilAprilTagDetector = None


# Official Duckietown physical tag size: 6.5 cm x 6.5 cm
DEFAULT_TAG_SIZE_M = 0.065

# Default Duckiebot DB21M / gym-duckietown 640x480 pinhole intrinsics (overridden by ROS CameraInfo when available)
DEFAULT_CAMERA_INTRINSICS = (315.0, 315.0, 320.0, 240.0)


@dataclass
class AprilTagDetection:
    tag_id: int
    tag_type: str                 # TrafficSign | Localization | Vehicle | StreetName | Unknown
    traffic_sign_type: str        # e.g., stop, duck-crossing, 4-way-intersect, oneway-right, ...
    street_name: str
    vehicle_name: str
    corners: np.ndarray           # (4, 2) float32 pixel coordinates
    center: Tuple[float, float]   # (cx, cy) pixel coordinates
    tvec: Tuple[float, float, float]  # (x_right, y_down, z_forward) in meters (camera optical frame)
    dist_m: float                 # Euclidean 3D distance in meters
    yaw_deg: float                # Tag yaw relative to camera optical axis (degrees)
    area_px: float                # Quad pixel area
    confidence: float             # Detection margin / quality score

    @property
    def label(self) -> str:
        if self.traffic_sign_type:
            return self.traffic_sign_type
        if self.street_name:
            return f"street:{self.street_name}"
        if self.vehicle_name:
            return f"veh:{self.vehicle_name}"
        return self.tag_type or "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag_id": int(self.tag_id),
            "tag_type": self.tag_type,
            "traffic_sign_type": self.traffic_sign_type,
            "label": self.label,
            "center_px": [round(float(self.center[0]), 1), round(float(self.center[1]), 1)],
            "tvec_m": [round(float(v), 3) for v in self.tvec],
            "dist_m": round(float(self.dist_m), 3),
            "yaw_deg": round(float(self.yaw_deg), 1),
            "area_px": round(float(self.area_px), 1),
        }


@dataclass
class SignDecision:
    active_sign: str = "none"
    active_tag_id: int = -1
    active_dist_m: float = 9.99
    action_mode: str = "CRUISE"            # CRUISE | STOP_2S | SLOW_CAUTION | TURN_RIGHT | TURN_LEFT | HALT_RESTRICTED
    led_name: str = "WHITE"                # WHITE | RED | YELLOW | BLUE | GREEN_RIGHT | GREEN_LEFT | MAGENTA | CYAN
    led_rgba: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    speed_cap: float = 1.0                 # Multiplier / upper bound on normalized speed v in [0, 1]
    force_stop: bool = False
    stop_progress: float = 0.0             # [0, 1] progress through 2.0s Stop Sign hold
    omega_bias: float = 0.0                # Soft steering bias for one-way / no-turn signs
    forbid_left: bool = False
    forbid_right: bool = False
    detections: List[AprilTagDetection] = field(default_factory=list)


def load_apriltags_db(db_path: Optional[str] = None) -> Dict[int, Dict[str, str]]:
    """Load official Duckietown apriltagsDB.yaml into an integer-keyed dictionary."""
    candidates: List[Path] = []
    if db_path:
        candidates.append(Path(db_path))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here.parent / "configs" / "apriltagsDB.yaml",
            here.parent / "deploy_ros1_daffy" / "packages" / "risk_tdmpc2_driver" / "config" / "apriltagsDB.yaml",
            Path("/catkin_ws/src/risk_tdmpc2_driver/config/apriltagsDB.yaml"),
        ]
    )
    resolved: Optional[Path] = None
    for p in candidates:
        if p.is_file():
            resolved = p
            break

    mapping: Dict[int, Dict[str, str]] = {}
    if resolved is None:
        return mapping

    with open(resolved, "r", encoding="utf-8") as f:
        entries = yaml.safe_load(f) or []

    for item in entries:
        if not isinstance(item, dict) or "tag_id" not in item:
            continue
        tid = int(item["tag_id"])
        mapping[tid] = {
            "tag_type": str(item.get("tag_type") or ""),
            "traffic_sign_type": str(item.get("traffic_sign_type") or ""),
            "street_name": str(item.get("street_name") or ""),
            "vehicle_name": str(item.get("vehicle_name") or ""),
        }
    return mapping


class AprilTagSignDetector:
    """High-resolution tag36h11 AprilTag detector + official Duckietown DB lookup + 3D PnP pose."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        tag_size_m: float = DEFAULT_TAG_SIZE_M,
        camera_intrinsics: Tuple[float, float, float, float] = DEFAULT_CAMERA_INTRINSICS,
        min_area_px: float = 100.0,
        max_dist_m: float = 2.8,
        prefer_backend: str = "auto",
    ) -> None:
        self.db = load_apriltags_db(db_path)
        self.tag_size_m = float(tag_size_m)
        self.fx, self.fy, self.cx, self.cy = [float(x) for x in camera_intrinsics]
        self.min_area_px = float(min_area_px)
        self.max_dist_m = float(max_dist_m)
        self.backend = "none"
        self._det: Any = None

        if prefer_backend in ("auto", "dt_apriltags") and _DtAprilTagDetector is not None:
            self._det = _DtAprilTagDetector(
                families="tag36h11",
                nthreads=2,
                quad_decimate=1.0,
                quad_sigma=0.0,
                refine_edges=1,
                decode_sharpening=0.25,
            )
            self.backend = "dt_apriltags"
        elif prefer_backend in ("auto", "pupil_apriltags") and _PupilAprilTagDetector is not None:
            self._det = _PupilAprilTagDetector(
                families="tag36h11",
                nthreads=2,
                quad_decimate=1.0,
                quad_sigma=0.0,
                refine_edges=1,
                decode_sharpening=0.25,
            )
            self.backend = "pupil_apriltags"
        elif cv2 is not None and hasattr(cv2, "aruco") and hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
            params = cv2.aruco.DetectorParameters()
            params.minMarkerPerimeterRate = 0.015
            params.adaptiveThreshWinSizeMin = 3
            params.adaptiveThreshWinSizeMax = 35
            params.adaptiveThreshWinSizeStep = 8
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._det = cv2.aruco.ArucoDetector(aruco_dict, params)
            self.backend = "cv2_aruco_36h11"

    def set_camera_intrinsics(self, fx: float, fy: float, cx: float, cy: float) -> None:
        if fx > 10.0 and fy > 10.0:
            self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)

    def _estimate_pose_pnp(self, corners: np.ndarray) -> Tuple[Tuple[float, float, float], float, float]:
        """Compute 3D position (x, y, z) and yaw using OpenCV IPPE-Square PnP on ArUco TL,TR,BR,BL corners."""
        half = self.tag_size_m * 0.5
        # Official OpenCV SOLVEPNP_IPPE_SQUARE vertex order: (-h,+h,0), (+h,+h,0), (+h,-h,0), (-h,-h,0)
        obj_pts = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )
        img_pts = corners.astype(np.float64).reshape(4, 2)
        cam_mat = np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, cam_mat, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or float(tvec.reshape(3)[2]) <= 0.04:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, cam_mat, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or float(tvec.reshape(3)[2]) <= 0.04:
            # Pinhole fallback from apparent tag side length in pixels
            side_px = float(np.mean([np.linalg.norm(img_pts[(i + 1) % 4] - img_pts[i]) for i in range(4)]))
            z = (self.fx * self.tag_size_m) / max(1.0, side_px)
            cxy = img_pts.mean(axis=0)
            x = (cxy[0] - self.cx) * z / self.fx
            y = (cxy[1] - self.cy) * z / self.fy
            return (float(x), float(y), float(z)), float(math.sqrt(x * x + y * y + z * z)), 0.0

        tx, ty, tz = [float(v) for v in tvec.reshape(3)]
        rmat, _ = cv2.Rodrigues(rvec)
        yaw_deg = float(math.degrees(math.atan2(rmat[0, 2], rmat[2, 2])))
        dist_m = float(math.sqrt(tx * tx + ty * ty + tz * tz))
        return (tx, ty, tz), dist_m, yaw_deg

    @staticmethod
    def _quad_area(corners: np.ndarray) -> float:
        x = corners[:, 0]
        y = corners[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def detect(self, rgb_or_gray: np.ndarray) -> List[AprilTagDetection]:
        """Detect all tag36h11 AprilTags in a high-res RGB or grayscale frame, sorted nearest-first."""
        if self._det is None or cv2 is None:
            return []

        if rgb_or_gray.ndim == 3:
            gray = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2GRAY)
        else:
            gray = rgb_or_gray

        results: List[AprilTagDetection] = []

        if self.backend in ("dt_apriltags", "pupil_apriltags"):
            raw = self._det.detect(
                gray,
                estimate_tag_pose=True,
                camera_params=(self.fx, self.fy, self.cx, self.cy),
                tag_size=self.tag_size_m,
            )
            for r in raw:
                if getattr(r, "decision_margin", 100.0) < 18.0:
                    continue
                corners = np.asarray(r.corners, dtype=np.float32).reshape(4, 2)
                area = self._quad_area(corners)
                if area < self.min_area_px:
                    continue
                tvec_arr = np.asarray(r.pose_t, dtype=np.float64).reshape(3)
                tvec = (float(tvec_arr[0]), float(tvec_arr[1]), float(tvec_arr[2]))
                dist_m = float(np.linalg.norm(tvec_arr))
                if dist_m > self.max_dist_m or dist_m < 0.05:
                    continue
                rmat = np.asarray(r.pose_R, dtype=np.float64).reshape(3, 3)
                yaw_deg = float(math.degrees(math.atan2(rmat[0, 2], rmat[2, 2])))
                tid = int(r.tag_id)
                meta = self.db.get(tid, {})
                results.append(
                    AprilTagDetection(
                        tag_id=tid,
                        tag_type=meta.get("tag_type", "Unknown"),
                        traffic_sign_type=meta.get("traffic_sign_type", ""),
                        street_name=meta.get("street_name", ""),
                        vehicle_name=meta.get("vehicle_name", ""),
                        corners=corners,
                        center=(float(r.center[0]), float(r.center[1])),
                        tvec=tvec,
                        dist_m=dist_m,
                        yaw_deg=yaw_deg,
                        area_px=area,
                        confidence=float(getattr(r, "decision_margin", 50.0)),
                    )
                )
        elif self.backend == "cv2_aruco_36h11":
            corners_list, ids, _ = self._det.detectMarkers(gray)
            if ids is not None:
                for c_raw, tid_arr in zip(corners_list, ids):
                    corners = np.asarray(c_raw, dtype=np.float32).reshape(4, 2)
                    area = self._quad_area(corners)
                    if area < self.min_area_px:
                        continue
                    tvec, dist_m, yaw_deg = self._estimate_pose_pnp(corners)
                    if dist_m > self.max_dist_m or dist_m < 0.05:
                        continue
                    tid = int(tid_arr[0])
                    meta = self.db.get(tid, {})
                    center = (float(corners[:, 0].mean()), float(corners[:, 1].mean()))
                    results.append(
                        AprilTagDetection(
                            tag_id=tid,
                            tag_type=meta.get("tag_type", "Unknown"),
                            traffic_sign_type=meta.get("traffic_sign_type", ""),
                            street_name=meta.get("street_name", ""),
                            vehicle_name=meta.get("vehicle_name", ""),
                            corners=corners,
                            center=center,
                            tvec=tvec,
                            dist_m=dist_m,
                            yaw_deg=yaw_deg,
                            area_px=area,
                            confidence=100.0,
                        )
                    )

        results.sort(key=lambda d: d.dist_m)
        return results


class SignBehaviorArbiter:
    """Converts tag36h11 detections into Duckiebot LED feedback + safe driving decisions."""

    def __init__(
        self,
        control_hz: float = 15.0,
        stop_hold_sec: float = 2.0,
        stop_trigger_dist_m: float = 0.85,
        caution_trigger_dist_m: float = 1.45,
        turn_trigger_dist_m: float = 1.25,
        sign_memory_sec: float = 0.8,
        stop_cooldown_sec: float = 6.0,
    ) -> None:
        self.hz = float(control_hz)
        self.stop_hold_steps = max(1, int(round(stop_hold_sec * self.hz)))
        self.stop_trigger_dist_m = float(stop_trigger_dist_m)
        self.caution_trigger_dist_m = float(caution_trigger_dist_m)
        self.turn_trigger_dist_m = float(turn_trigger_dist_m)
        self.sign_memory_steps = max(1, int(round(sign_memory_sec * self.hz)))
        self.stop_cooldown_steps = max(1, int(round(stop_cooldown_sec * self.hz)))
        self.reset()

    def reset(self) -> None:
        self.stop_hold_counter = 0
        self.stop_cooldown_counter = 0
        self.stop_completed_count = 0
        self.memory_steps_left = 0
        self.last_sign = "none"
        self.last_tag_id = -1
        self.last_dist_m = 9.99

    def update(self, detections: List[AprilTagDetection], red_line_visible: bool = False) -> SignDecision:
        if self.stop_cooldown_counter > 0:
            self.stop_cooldown_counter -= 1

        # Select closest actionable TrafficSign (or fallback to closest Localization/StreetName tag)
        traffic_dets = [d for d in detections if d.traffic_sign_type]
        primary = traffic_dets[0] if traffic_dets else (detections[0] if detections else None)

        if primary is not None:
            self.last_sign = primary.label
            self.last_tag_id = primary.tag_id
            self.last_dist_m = primary.dist_m
            self.memory_steps_left = self.sign_memory_steps
        elif self.memory_steps_left > 0:
            self.memory_steps_left -= 1
            if self.memory_steps_left == 0 and self.stop_hold_counter == 0:
                self.last_sign = "none"
                self.last_tag_id = -1
                self.last_dist_m = 9.99

        sign = self.last_sign
        dist = self.last_dist_m
        dec = SignDecision(
            active_sign=sign,
            active_tag_id=self.last_tag_id,
            active_dist_m=dist,
            detections=detections,
        )

        # 1. Ongoing 2.0s Stop Sign hold takes top priority
        if self.stop_hold_counter > 0:
            self.stop_hold_counter += 1
            dec.active_sign = "stop"
            dec.action_mode = "STOP_2S"
            dec.led_name = "RED"
            dec.led_rgba = (1.0, 0.0, 0.0, 1.0)
            dec.force_stop = True
            dec.speed_cap = 0.0
            dec.stop_progress = min(1.0, self.stop_hold_counter / float(self.stop_hold_steps))
            if self.stop_hold_counter >= self.stop_hold_steps:
                self.stop_hold_counter = 0
                self.stop_cooldown_counter = self.stop_cooldown_steps
                self.stop_completed_count += 1
            return dec

        # 2. Evaluate active sign semantics
        if sign == "stop":
            dec.led_name = "RED"
            dec.led_rgba = (1.0, 0.0, 0.0, 1.0)
            if self.stop_cooldown_counter == 0 and (dist <= self.stop_trigger_dist_m or red_line_visible):
                self.stop_hold_counter = 1
                dec.action_mode = "STOP_2S"
                dec.force_stop = True
                dec.speed_cap = 0.0
                dec.stop_progress = 1.0 / float(self.stop_hold_steps)
            elif self.stop_cooldown_counter == 0 and dist <= self.caution_trigger_dist_m:
                dec.action_mode = "APPROACH_STOP"
                dec.speed_cap = 0.55
        elif sign in ("duck-crossing", "pedestrian", "yield"):
            dec.led_name = "YELLOW"
            dec.led_rgba = (1.0, 0.85, 0.0, 1.0)
            if dist <= self.caution_trigger_dist_m:
                dec.action_mode = "SLOW_CAUTION"
                dec.speed_cap = 0.45
        elif sign in ("4-way-intersect", "T-intersection", "t-light-ahead"):
            dec.led_name = "BLUE"
            dec.led_rgba = (0.0, 0.45, 1.0, 1.0)
            if dist <= self.caution_trigger_dist_m:
                dec.action_mode = "INTERSECTION"
                dec.speed_cap = 0.62
        elif sign in ("oneway-right", "right-T-intersect", "no-left-turn"):
            dec.led_name = "GREEN_RIGHT"
            dec.led_rgba = (0.0, 0.90, 0.20, 1.0)
            if dist <= self.turn_trigger_dist_m:
                dec.action_mode = "TURN_RIGHT"
                dec.speed_cap = 0.55
                dec.forbid_left = True
                dec.omega_bias = -0.05
        elif sign in ("oneway-left", "left-T-intersect", "no-right-turn"):
            dec.led_name = "GREEN_LEFT"
            dec.led_rgba = (0.0, 0.90, 0.20, 1.0)
            if dist <= self.turn_trigger_dist_m:
                dec.action_mode = "TURN_LEFT"
                dec.speed_cap = 0.55
                dec.forbid_right = True
                dec.omega_bias = +0.05
        elif sign == "do-not-enter":
            dec.led_name = "MAGENTA"
            dec.led_rgba = (0.90, 0.0, 0.90, 1.0)
            if dist <= 0.75:
                dec.action_mode = "HALT_RESTRICTED"
                dec.force_stop = True
                dec.speed_cap = 0.0
            else:
                dec.action_mode = "SLOW_CAUTION"
                dec.speed_cap = 0.40
        elif sign == "parking":
            dec.led_name = "MAGENTA"
            dec.led_rgba = (0.80, 0.20, 0.90, 1.0)
            if dist <= self.caution_trigger_dist_m:
                dec.action_mode = "PARKING_ZONE"
                dec.speed_cap = 0.45
        elif sign != "none":
            # Localization / StreetName / Vehicle tag
            dec.led_name = "CYAN"
            dec.led_rgba = (0.0, 0.85, 0.85, 1.0)
            dec.action_mode = "LOCALIZE"

        return dec

    @staticmethod
    def apply_to_action(v_norm: float, omega_norm: float, dec: SignDecision) -> Tuple[float, float]:
        """Safely modulate TD-MPC2 normalized action (v in [0,1], omega in [-1,1]) with AprilTag rule."""
        if dec.force_stop:
            return 0.0, 0.0
        v_out = min(float(v_norm), float(dec.speed_cap))
        w_out = float(omega_norm)
        if dec.forbid_left:
            w_out = min(w_out + dec.omega_bias, 0.08)
        elif dec.forbid_right:
            w_out = max(w_out + dec.omega_bias, -0.08)
        return float(np.clip(v_out, 0.0, 1.0)), float(np.clip(w_out, -1.0, 1.0))


def generate_apriltag_36h11_image(tag_id: int, side_px: int = 240, border_px: int = 32) -> np.ndarray:
    """Generate a crisp RGB tag36h11 AprilTag image with white quiet-zone border."""
    assert cv2 is not None and hasattr(cv2, "aruco"), "OpenCV aruco module required for tag36h11 generation."
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(aruco_dict, int(tag_id), int(side_px))
    canvas = np.full((side_px + 2 * border_px, side_px + 2 * border_px), 255, dtype=np.uint8)
    canvas[border_px : border_px + side_px, border_px : border_px + side_px] = marker
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)


def render_duckietown_sign_texture(tag_id: int, sign_type: str, width: int = 256, height: int = 512) -> np.ndarray:
    """Render an authentic Duckietown vertical sign texture (top: traffic symbol, bottom: tag36h11)."""
    assert cv2 is not None
    tex = np.full((height, width, 3), 245, dtype=np.uint8)
    cx = width // 2

    # Top half: Iconic traffic sign graphic
    if sign_type == "stop":
        pts = np.array(
            [[cx - 48, 28], [cx + 48, 28], [cx + 96, 76], [cx + 96, 172],
             [cx + 48, 220], [cx - 48, 220], [cx - 96, 172], [cx - 96, 76]],
            dtype=np.int32,
        )
        cv2.fillPoly(tex, [pts], (210, 22, 22))
        cv2.polylines(tex, [pts], True, (255, 255, 255), 5)
        cv2.putText(tex, "STOP", (cx - 64, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.55, (255, 255, 255), 5, cv2.LINE_AA)
    elif sign_type in ("duck-crossing", "pedestrian", "yield"):
        pts = np.array([[cx, 24], [cx + 98, 124], [cx, 224], [cx - 98, 124]], dtype=np.int32)
        cv2.fillPoly(tex, [pts], (245, 200, 20))
        cv2.polylines(tex, [pts], True, (20, 20, 20), 5)
        lbl = "DUCK" if sign_type == "duck-crossing" else sign_type[:5].upper()
        cv2.putText(tex, lbl, (cx - 56, 134), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 4, cv2.LINE_AA)
    elif sign_type in ("4-way-intersect", "T-intersection", "t-light-ahead"):
        pts = np.array([[cx, 24], [cx + 98, 124], [cx, 224], [cx - 98, 124]], dtype=np.int32)
        cv2.fillPoly(tex, [pts], (35, 115, 225))
        cv2.polylines(tex, [pts], True, (255, 255, 255), 5)
        cv2.line(tex, (cx, 60), (cx, 188), (255, 255, 255), 14)
        cv2.line(tex, (cx - 60, 124), (cx + 60, 124), (255, 255, 255), 14)
    elif sign_type in ("oneway-right", "right-T-intersect", "no-left-turn"):
        cv2.rectangle(tex, (28, 42), (width - 28, 206), (25, 160, 65), -1)
        cv2.arrowedLine(tex, (58, 124), (width - 52, 124), (255, 255, 255), 14, tipLength=0.38)
    else:
        cv2.rectangle(tex, (28, 42), (width - 28, 206), (140, 40, 175), -1)
        cv2.putText(tex, sign_type[:7].upper(), (42, 136), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)

    # Bottom half: Exact tag36h11 marker with generous white quiet-zone border (matches physical 6.5cm sign)
    tag_rgb = generate_apriltag_36h11_image(tag_id=tag_id, side_px=184, border_px=28)  # 240x240
    y0 = height - 248
    x0 = (width - 240) // 2
    tex[y0 : y0 + 240, x0 : x0 + 240] = tag_rgb
    return tex


def draw_apriltag_overlay(
    rgb_img: np.ndarray,
    detections: List[AprilTagDetection],
    decision: Optional[SignDecision] = None,
) -> np.ndarray:
    """Draw AprilTag corners, ID/sign/distance labels, and LED status badge on an RGB image."""
    if cv2 is None:
        return rgb_img
    out = rgb_img.copy()

    # Color map (RGB) matching Duckiebot LED conventions
    led_rgb_map = {
        "RED": (235, 40, 40),
        "YELLOW": (245, 200, 20),
        "BLUE": (45, 135, 255),
        "GREEN_RIGHT": (30, 210, 80),
        "GREEN_LEFT": (30, 210, 80),
        "MAGENTA": (220, 45, 220),
        "CYAN": (30, 215, 215),
        "WHITE": (230, 230, 230),
    }

    for det in detections:
        pts = det.corners.astype(np.int32).reshape((-1, 1, 2))
        col = (35, 235, 95) if det.traffic_sign_type else (45, 210, 235)
        cv2.polylines(out, [pts], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)
        c_pt = (int(round(det.center[0])), int(round(det.center[1])))
        cv2.circle(out, c_pt, 4, (255, 60, 60), -1)

        tag_txt = f"ID:{det.tag_id} {det.label.upper()} ({det.dist_m:.2f}m)"
        tx = max(4, int(det.corners[:, 0].min()) - 6)
        ty = max(20, int(det.corners[:, 1].min()) - 8)
        (tw, th), _ = cv2.getTextSize(tag_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(out, (tx - 3, ty - th - 4), (tx + tw + 4, ty + 4), (15, 15, 15), -1)
        cv2.putText(out, tag_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    if decision is not None:
        badge_col = led_rgb_map.get(decision.led_name, (230, 230, 230))
        h, w = out.shape[:2]
        # Top-right compact LED + Sign Rule indicator badge
        box_w = 248
        x1 = max(4, w - box_w - 8)
        cv2.rectangle(out, (x1, 8), (w - 8, 52), (18, 18, 22), -1)
        cv2.rectangle(out, (x1, 8), (w - 8, 52), badge_col, 2)
        cv2.circle(out, (x1 + 18, 30), 9, badge_col, -1)
        line1 = f"LED:{decision.led_name} | {decision.action_mode}"
        line2 = (
            f"SIGN:ID{decision.active_tag_id} {decision.active_sign} {decision.active_dist_m:.2f}m"
            if decision.active_tag_id >= 0
            else "SIGN: NONE (tag36h11 scan)"
        )
        cv2.putText(out, line1, (x1 + 34, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(out, line2, (x1 + 34, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, badge_col, 1, cv2.LINE_AA)

    return out
