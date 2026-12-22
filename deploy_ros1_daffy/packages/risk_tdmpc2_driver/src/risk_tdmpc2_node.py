#!/usr/bin/env python3
"""Duckietown (daffy / ROS1 Noetic) Real-Robot Inference Node for Risk-Aware TD-MPC2 + AprilTag (tag36h11).

Subscribes:
  /<veh>/camera_node/image/compressed          (sensor_msgs/CompressedImage)
  /<veh>/camera_node/camera_info               (sensor_msgs/CameraInfo)  [for accurate 3D AprilTag pose]

Publishes:
  /<veh>/lane_controller_node/car_cmd          (duckietown_msgs/Twist2DStamped) [default]
    -- keeps Duckietown fsm_node + car_cmd_switch_node joystick E-stop active!
    -- override via ~cmd_topic (e.g. /<veh>/car_cmd_switch_node/cmd) if running standalone.
  /<veh>/led_emitter_node/led_pattern          (duckietown_msgs/LEDPattern) [RGB sign feedback]
  ~apriltag_detections                         (std_msgs/String, JSON list of tag36h11 detections & 3D poses)
  ~debug_image/compressed                      (sensor_msgs/CompressedImage, annotated boxes + LED badge)
  ~debug_state                                 (std_msgs/String, JSON telemetry)

Supports two inference modes:
  - mppi   : Full Constrained Risk-Aware MPPI planner (GPU / Jetson Orin / Laptop offload)
  - policy : Distilled Safe Policy Prior pi(z) (~3.8 ms on CPU / Raspberry Pi / Jetson Nano)
"""

from __future__ import annotations

from collections import deque
import io
import json
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]
from PIL import Image
import numpy as np
import torch
import yaml

# Allow importing models.risk_tdmpc2 and perception.apriltag_signs whether run inside Docker or directly from repo
_REPO_CANDIDATES = [
    "/code/risk_tdmpc2",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")),
]
for _p in _REPO_CANDIDATES:
    if os.path.isdir(os.path.join(_p, "models")) and _p not in sys.path:
        sys.path.insert(0, _p)

from models.risk_tdmpc2 import RiskAwareTDMPC2Agent
from perception.apriltag_signs import (
    AprilTagSignDetector,
    SignBehaviorArbiter,
    SignDecision,
    draw_apriltag_overlay,
)

import rospy
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import ColorRGBA, String
from duckietown_msgs.msg import Twist2DStamped

try:
    from duckietown_msgs.msg import LEDPattern

    _HAS_LED_MSG = True
except Exception:
    LEDPattern = None  # type: ignore[misc, assignment]
    _HAS_LED_MSG = False

try:
    from duckietown.dtros import DTROS, NodeType

    _HAS_DTROS = True
except Exception:
    DTROS = object  # type: ignore[misc, assignment]
    NodeType = None
    _HAS_DTROS = False


def detect_red_stop_line_ratio(rgb_img: np.ndarray, r_min: float = 145.0, rg_ratio: float = 1.65) -> float:
    """Detect horizontal red stop-line strip in bottom-center ROI (rejects narrow red Duckiebot blobs)."""
    h, w, _ = rgb_img.shape
    roi = rgb_img[int(h * 0.66) : int(h * 0.96), int(w * 0.18) : int(w * 0.82)]
    r = roi[:, :, 0].astype(np.float32)
    g = roi[:, :, 1].astype(np.float32)
    b = roi[:, :, 2].astype(np.float32)
    red_mask = (r > r_min) & (r > rg_ratio * g) & (r > rg_ratio * b)
    if float(np.mean(np.any(red_mask, axis=0))) < 0.40:
        return 0.0
    return float(np.mean(red_mask))


class RiskTDMPC2DriverNode(DTROS):
    """Production Duckietown daffy ROS1 node wrapping Risk-Aware TD-MPC2 + tag36h11 AprilTag perception."""

    def __init__(self, node_name: str = "risk_tdmpc2_driver_node") -> None:
        if _HAS_DTROS:
            super().__init__(node_name=node_name, node_type=NodeType.CONTROL)
        else:
            rospy.init_node(node_name, anonymous=False)

        # --- 1. Read ROS parameters ---
        self.veh = str(rospy.get_param("~veh", os.environ.get("VEHICLE_NAME", "duckiebot")))
        self.ckpt_path = str(rospy.get_param("~ckpt_path", "/weights/model.pt"))
        self.config_path = str(rospy.get_param("~config_path", "/code/risk_tdmpc2/configs/default.yaml"))
        self.inference_mode = str(rospy.get_param("~inference_mode", "mppi")).strip().lower()
        self.device_req = str(rospy.get_param("~device", "auto")).strip().lower()
        self.cmd_topic_override = str(rospy.get_param("~cmd_topic", "")).strip()

        self.max_v_phys = float(rospy.get_param("~max_v_phys", 0.30))
        self.max_omega_phys = float(rospy.get_param("~max_omega_phys", 4.5))
        self.control_hz = float(rospy.get_param("~control_hz", 15.0))
        self.mppi_samples = int(rospy.get_param("~mppi_samples", 64))
        self.mppi_iters = int(rospy.get_param("~mppi_iters", 2))
        self.mppi_horizon = int(rospy.get_param("~mppi_horizon", 5))

        self.enable_stop_rule = bool(rospy.get_param("~enable_stop_rule", True))
        self.force_stop_at_red_line = bool(rospy.get_param("~force_stop_at_red_line", False))
        self.red_ratio_thresh = float(rospy.get_param("~red_ratio_thresh", 0.09))
        self.red_r_min = float(rospy.get_param("~red_r_min", 150.0))
        self.red_rg_ratio = float(rospy.get_param("~red_rg_ratio", 1.7))
        self.crop_top_ratio = float(np.clip(float(rospy.get_param("~crop_top_ratio", 0.0)), 0.0, 0.35))
        self.preserve_square_aspect = bool(rospy.get_param("~preserve_square_aspect", True))
        self.watchdog_timeout_sec = float(rospy.get_param("~watchdog_timeout_sec", 0.5))

        # AprilTag (tag36h11) perception & LED feedback parameters
        self.enable_apriltag = bool(rospy.get_param("~enable_apriltag", True))
        self.enable_led_feedback = bool(rospy.get_param("~enable_led_feedback", True))
        self.publish_debug_image = bool(rospy.get_param("~publish_debug_image", True))
        self.apriltag_size_m = float(rospy.get_param("~apriltag_size_m", 0.065))
        self.apriltag_db_path = str(rospy.get_param("~apriltag_db_path", ""))

        # --- 2. Load config & Risk-Aware TD-MPC2 checkpoint ---
        self.device = self._resolve_device(self.device_req)
        self.cfg = self._load_config_and_weights()

        ecfg = self.cfg["env"]
        self.img_h = int(ecfg.get("camera_height", 84))
        self.img_w = int(ecfg.get("camera_width", 84))
        self.frame_stack = int(ecfg.get("frame_stack", 4))
        self.max_delta_v = float(ecfg.get("max_delta_v", 0.35))
        self.max_delta_omega = float(ecfg.get("max_delta_omega", 0.35))
        self.stop_speed_thresh = float(ecfg.get("stop_speed_thresh", 0.08))
        self.stop_hold_steps = max(1, int(round(float(ecfg.get("stop_hold_seconds", 2.0)) * self.control_hz)))
        self.stop_cooldown_steps = int(ecfg.get("stop_cooldown_steps", 70))

        # --- 2b. Initialize high-res tag36h11 AprilTag detector + sign behavior arbiter ---
        self.tag_detector = (
            AprilTagSignDetector(
                db_path=self.apriltag_db_path or None,
                tag_size_m=self.apriltag_size_m,
            )
            if self.enable_apriltag
            else None
        )
        self.sign_arbiter = SignBehaviorArbiter(
            control_hz=self.control_hz,
            stop_hold_sec=float(ecfg.get("stop_hold_seconds", 2.0)),
        )
        self._last_led_name: str = ""

        # --- 3. Internal frame ring buffer & stop-line state machine ---
        self._lock = threading.Lock()
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_rgb_full: Optional[np.ndarray] = None
        self._last_img_time: float = 0.0

        self.prev_action = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self.stop_timer = 0
        self.stop_cooldown = 0
        self.stop_completed_flag = 0.0
        self._was_in_stop_zone = False

        # --- 4. ROS publishers & subscribers ---
        cam_topic = f"/{self.veh}/camera_node/image/compressed"
        cam_info_topic = f"/{self.veh}/camera_node/camera_info"
        # Default: lane_controller_node/car_cmd so Duckiebot joystick / fsm_node E-stop stays active!
        cmd_topic = self.cmd_topic_override if self.cmd_topic_override else f"/{self.veh}/lane_controller_node/car_cmd"
        led_topic = f"/{self.veh}/led_emitter_node/led_pattern"

        self.pub_cmd = rospy.Publisher(cmd_topic, Twist2DStamped, queue_size=1)
        self.pub_debug = rospy.Publisher("~debug_state", String, queue_size=1)
        self.pub_tags = rospy.Publisher("~apriltag_detections", String, queue_size=1)
        self.pub_debug_img = rospy.Publisher("~debug_image/compressed", CompressedImage, queue_size=1)
        self.pub_led = rospy.Publisher(led_topic, LEDPattern, queue_size=1) if (_HAS_LED_MSG and self.enable_led_feedback) else None

        self.sub_img = rospy.Subscriber(
            cam_topic,
            CompressedImage,
            self._cb_image,
            queue_size=1,
            buff_size=2**22,
        )
        self.sub_cam_info = rospy.Subscriber(cam_info_topic, CameraInfo, self._cb_camera_info, queue_size=1)

        rospy.on_shutdown(self._publish_zero_cmd)
        self._timer = rospy.Timer(rospy.Duration(1.0 / max(1.0, self.control_hz)), self._cb_control)

        at_backend = self.tag_detector.backend if self.tag_detector is not None else "disabled"
        at_db_cnt = len(self.tag_detector.db) if self.tag_detector is not None else 0
        rospy.loginfo(
            f"[RiskTDMPC2] Ready | veh={self.veh} | mode={self.inference_mode} | device={self.device} | "
            f"res={self.img_w}x{self.img_h} | apriltag={at_backend}({at_db_cnt} tags) | "
            f"sub={cam_topic} | pub={cmd_topic} | max_v={self.max_v_phys:.2f} m/s | max_w={self.max_omega_phys:.2f} rad/s"
        )

    @staticmethod
    def _resolve_device(req: str) -> torch.device:
        if req == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if req == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
        return torch.device("cpu")

    def _load_config_and_weights(self) -> Dict[str, Any]:
        if not os.path.isfile(self.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint not found at '{self.ckpt_path}'. "
                f"Mount your trained .pt file via `-v /path/to/best.pt:/weights/model.pt`."
            )

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
            cfg = ckpt["cfg"]
        else:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

        # Apply real-time edge MPPI budget overrides
        cfg.setdefault("mppi", {})
        cfg["mppi"]["num_samples"] = self.mppi_samples
        cfg["mppi"]["iterations"] = self.mppi_iters
        cfg["mppi"]["horizon"] = self.mppi_horizon

        self.agent = RiskAwareTDMPC2Agent(cfg, self.device)
        self.agent.model.load_state_dict(ckpt["model"])
        if "target_model" in ckpt:
            self.agent.target_model.load_state_dict(ckpt["target_model"])
        self.agent.model.eval()
        self.agent.target_model.eval()
        self.agent.reset_planner()

        step_loaded = int(ckpt.get("step", 0))
        rospy.loginfo(f"[RiskTDMPC2] Loaded checkpoint '{self.ckpt_path}' (trained step={step_loaded})")
        return cfg

    def _cb_camera_info(self, msg: CameraInfo) -> None:
        if self.tag_detector is not None and len(msg.K) >= 9:
            fx, fy, cx, cy = float(msg.K[0]), float(msg.K[4]), float(msg.K[2]), float(msg.K[5])
            self.tag_detector.set_camera_intrinsics(fx, fy, cx, cy)

    def _preprocess_rgb(self, rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Optional top crop + 1:1 center-crop (prevents 4:3->1:1 FOV squash!) + resize -> (HxW RGB, 3xHxW CHW)."""
        if self.crop_top_ratio > 0.0:
            cut = int(rgb.shape[0] * self.crop_top_ratio)
            rgb = rgb[cut:, :, :]
        if self.preserve_square_aspect and self.img_w == self.img_h:
            h, w = rgb.shape[:2]
            if w > h:
                x0 = (w - h) // 2
                rgb = rgb[:, x0 : x0 + h, :]
        if cv2 is not None:
            rgb_small = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
        else:
            rgb_small = np.asarray(
                Image.fromarray(rgb).resize((self.img_w, self.img_h), resample=Image.BILINEAR),
                dtype=np.uint8,
            )
        chw = np.transpose(rgb_small, (2, 0, 1)).astype(np.uint8)
        return rgb_small, chw

    def _cb_image(self, msg: CompressedImage) -> None:
        """Decode incoming JPEG CompressedImage (OpenCV preferred, PIL fallback; avoids cv_bridge ABI issues)."""
        if cv2 is not None:
            np_arr = np.frombuffer(msg.data, dtype=np.uint8)
            bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = np.asarray(Image.open(io.BytesIO(msg.data)).convert("RGB"), dtype=np.uint8)
        rgb_small, chw = self._preprocess_rgb(rgb)
        now = time.monotonic()
        with self._lock:
            if len(self._frames) == 0:
                for _ in range(self.frame_stack):
                    self._frames.append(chw)
            else:
                self._frames.append(chw)
            self._latest_rgb = rgb_small
            self._latest_rgb_full = rgb
            self._last_img_time = now

    @torch.no_grad()
    def _infer_action(self, stacked_img: np.ndarray, vec: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        if self.inference_mode == "policy":
            img_t = torch.from_numpy(stacked_img).unsqueeze(0).to(device=self.device, dtype=torch.float32) / 255.0
            vec_t = torch.from_numpy(vec).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            z0 = self.agent.model.encode(img_t, vec_t, augment=False)
            act_t, _ = self.agent.model.pi(z0, deterministic=True)
            risk_t = self.agent.model.cost_prob(z0, act_t)
            return act_t.squeeze(0).cpu().numpy(), {
                "min_pred_risk": float(risk_t.item()),
                "safe_traj_frac": 1.0,
                "failsafe": 0.0,
            }
        # Default: full Constrained Risk-Aware MPPI
        return self.agent.act(stacked_img, vec, eval_mode=True)

    def _publish_led_pattern(self, dec: SignDecision) -> None:
        if self.pub_led is None or LEDPattern is None:
            return
        if dec.led_name == self._last_led_name:
            return
        self._last_led_name = dec.led_name
        msg = LEDPattern()
        if hasattr(msg, "header"):
            msg.header.stamp = rospy.Time.now()
        r, g, b, a = dec.led_rgba
        # Duckiebot DB21M has 5 RGB LEDs: [front_left, back_left, top, back_right, front_right]
        colors: List[ColorRGBA] = []
        for idx in range(5):
            if dec.led_name == "GREEN_RIGHT" and idx in (3, 4):
                colors.append(ColorRGBA(r=0.0, g=1.0, b=0.1, a=1.0))
            elif dec.led_name == "GREEN_LEFT" and idx in (0, 1):
                colors.append(ColorRGBA(r=0.0, g=1.0, b=0.1, a=1.0))
            elif dec.led_name in ("GREEN_RIGHT", "GREEN_LEFT"):
                colors.append(ColorRGBA(r=0.8, g=0.8, b=0.8, a=1.0))
            else:
                colors.append(ColorRGBA(r=r, g=g, b=b, a=a))
        msg.rgb_vals = colors
        self.pub_led.publish(msg)

    def _publish_debug_image(self, rgb_full: np.ndarray, dec: SignDecision) -> None:
        if not self.publish_debug_image or cv2 is None:
            return
        annotated = draw_apriltag_overlay(rgb_full, dec.detections, dec)
        bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            img_msg = CompressedImage()
            if hasattr(img_msg, "format"):
                img_msg.format = "jpeg"
            img_msg.data = buf.tobytes()
            self.pub_debug_img.publish(img_msg)

    def _brake_and_reset(self) -> None:
        self._publish_cmd(0.0, 0.0)
        self.prev_action.fill(0.0)
        self.agent.reset_planner()
        self.stop_timer = 0

    def _step_control_once(self) -> Optional[Dict[str, Any]]:
        """Execute one deterministic 15 Hz perception -> AprilTag -> planning -> safety-filter -> publish tick."""
        now = time.monotonic()
        with self._lock:
            if self._latest_rgb is None or self._latest_rgb_full is None or len(self._frames) < self.frame_stack:
                return None
            frame_time = self._last_img_time
            img_age = now - frame_time
            if img_age > self.watchdog_timeout_sec:
                self._brake_and_reset()
                return {"watchdog_brake": True, "img_age_sec": round(img_age, 3)}
            stacked_img = np.concatenate(list(self._frames), axis=0)
            rgb_latest = self._latest_rgb.copy()
            rgb_full = self._latest_rgb_full.copy()

        # 1. Build 4D proprio/rule vector matching training exactly
        stop_timer_norm = min(1.0, self.stop_timer / float(self.stop_hold_steps))
        vec = np.array(
            [
                self.prev_action[0],
                self.prev_action[1],
                stop_timer_norm,
                self.stop_completed_flag,
            ],
            dtype=np.float32,
        )

        # 2. Run World Model + Risk-Aware MPPI (or fast Policy Prior)
        t0 = time.perf_counter()
        raw_act, plan_info = self._infer_action(stacked_img, vec)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        v = float(np.clip(raw_act[0], 0.0, 1.0))
        omega = float(np.clip(raw_act[1], -1.0, 1.0))

        # 3. Slew-rate limiter (identical to training wrapper for smooth real-robot motion)
        if self.step_count > 0:
            v = float(np.clip(v, float(self.prev_action[0]) - self.max_delta_v, float(self.prev_action[0]) + self.max_delta_v))
            omega = float(
                np.clip(omega, float(self.prev_action[1]) - self.max_delta_omega, float(self.prev_action[1]) + self.max_delta_omega)
            )

        # 4. Red stop-line 2.0s hold state machine (when enabled)
        red_ratio = detect_red_stop_line_ratio(rgb_latest, r_min=self.red_r_min, rg_ratio=self.red_rg_ratio)
        in_stop_zone = self.enable_stop_rule and (red_ratio > self.red_ratio_thresh)

        if self.stop_cooldown > 0:
            self.stop_cooldown -= 1
            if self.stop_cooldown == 0:
                self.stop_completed_flag = 0.0

        active_stop_zone = in_stop_zone and (self.stop_cooldown == 0)
        if active_stop_zone:
            if self.force_stop_at_red_line or v <= self.stop_speed_thresh or self.stop_timer > 0:
                v = 0.0
                omega = 0.0
                self.stop_timer += 1
                if self.stop_timer >= self.stop_hold_steps:
                    self.stop_completed_flag = 1.0
                    self.stop_cooldown = self.stop_cooldown_steps
                    self.stop_timer = 0
        else:
            self.stop_timer = 0

        # 4b. High-res tag36h11 AprilTag detection + LED feedback + sign-rule modulation
        t_at = time.perf_counter()
        if self.tag_detector is not None:
            dets = self.tag_detector.detect(rgb_full)
            sign_dec = self.sign_arbiter.update(dets, red_line_visible=active_stop_zone)
            v, omega = self.sign_arbiter.apply_to_action(v, omega, sign_dec)
            self._publish_led_pattern(sign_dec)
            self.pub_tags.publish(String(data=json.dumps([d.to_dict() for d in dets])))
            self._publish_debug_image(rgb_full, sign_dec)
        else:
            sign_dec = SignDecision()
        apriltag_ms = (time.perf_counter() - t_at) * 1000.0

        # A newer callback cannot make the frame used by this plan fresh.
        img_age = time.monotonic() - frame_time
        if img_age > self.watchdog_timeout_sec or not np.isfinite([v, omega]).all():
            self._brake_and_reset()
            return {"watchdog_brake": True, "img_age_sec": round(img_age, 3)}
        self._was_in_stop_zone = active_stop_zone
        self.prev_action = np.array([v, omega], dtype=np.float32)
        self.step_count += 1

        # 5. Map normalized actions to physical Duckiebot units (m/s, rad/s) & publish
        v_phys = v * self.max_v_phys
        omega_phys = omega * self.max_omega_phys
        self._publish_cmd(v_phys, omega_phys)

        telemetry = {
            "step": self.step_count,
            "mode": self.inference_mode,
            "v_norm": round(v, 3),
            "omega_norm": round(omega, 3),
            "v_phys": round(v_phys, 3),
            "omega_phys": round(omega_phys, 3),
            "risk": round(float(plan_info["min_pred_risk"]), 4),
            "safe_frac": round(float(plan_info["safe_traj_frac"]), 3),
            "red_ratio": round(red_ratio, 4),
            "stop_timer": self.stop_timer,
            "stop_done": bool(self.stop_completed_flag > 0.5),
            "apriltag_id": int(sign_dec.active_tag_id),
            "apriltag_sign": sign_dec.active_sign,
            "apriltag_dist_m": round(float(sign_dec.active_dist_m), 3) if sign_dec.active_tag_id >= 0 else None,
            "apriltag_mode": sign_dec.action_mode,
            "led": sign_dec.led_name,
            "infer_ms": round(infer_ms, 2),
            "apriltag_ms": round(apriltag_ms, 2),
        }
        self.pub_debug.publish(String(data=json.dumps(telemetry)))
        return telemetry

    def _cb_control(self, _event: Any) -> None:
        try:
            self._step_control_once()
        except Exception as exc:
            rospy.logerr_throttle(2.0, f"[RiskTDMPC2] Control tick error: {exc}")
            self._brake_and_reset()

    def _publish_cmd(self, v: float, omega: float) -> None:
        msg = Twist2DStamped()
        msg.header.stamp = rospy.Time.now()
        msg.v = float(v)
        msg.omega = float(omega)
        self.pub_cmd.publish(msg)

    def _publish_zero_cmd(self) -> None:
        rospy.loginfo("[RiskTDMPC2] Shutdown requested -> sending emergency zero velocity (v=0, omega=0).")
        for _ in range(3):
            self._publish_cmd(0.0, 0.0)
            time.sleep(0.02)

    def on_shutdown(self) -> None:
        self._publish_zero_cmd()
        if _HAS_DTROS:
            super().on_shutdown()


if __name__ == "__main__":
    node = RiskTDMPC2DriverNode(node_name="risk_tdmpc2_driver_node")
    rospy.spin()
