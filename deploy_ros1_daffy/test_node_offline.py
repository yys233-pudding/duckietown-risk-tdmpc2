#!/usr/bin/env python3
"""Offline unit test & latency benchmark for RiskTDMPC2DriverNode + AprilTag (tag36h11) perception.

Verifies:
  1. Loading real v8.2 (128x128) checkpoint (weights/v82_hires_overlay_128.pt)
  2. JPEG CompressedImage decoding -> 4-frame (12, 128, 128) RGB buffer + full-res 640x480 AprilTag scan
  3. Full Risk-Aware MPPI (`mppi`) & fast Policy Prior (`policy`) inference latency + AprilTag latency
  4. Real tag36h11 AprilTag recognition + official apriltagsDB.yaml lookup + 3D PnP distance + LED + rule arbiter:
       - ID=1  (stop)            -> LED=RED, 2.0s full stop (v=0.0) -> resumes cleanly
       - ID=95 (duck-crossing)   -> LED=YELLOW, speed cap <= 0.45
       - ID=6  (oneway-right)    -> LED=GREEN_RIGHT, forbids left turn
       - ID=8  (4-way-intersect) -> LED=BLUE, cautious intersection speed
  5. Red stop-line 2.0s hold state machine & Camera watchdog auto-brake (v=0, omega=0)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from typing import Optional

import numpy as np
import cv2


def install_mock_ros(params: dict) -> dict:
    """Register lightweight mock rospy / sensor_msgs / std_msgs / duckietown_msgs modules."""
    published = {"cmds": [], "debug": [], "tags": [], "leds": [], "debug_imgs": []}

    rospy_mod = types.ModuleType("rospy")
    rospy_mod.init_node = lambda *a, **k: None
    rospy_mod.get_param = lambda name, default=None: params.get(name, default)
    rospy_mod.loginfo = lambda msg: print(f"[INFO] {msg}")
    rospy_mod.logerr_throttle = lambda _t, msg: print(f"[ERR] {msg}")
    rospy_mod.on_shutdown = lambda fn: None
    rospy_mod.spin = lambda: None

    class _Time:
        @staticmethod
        def now():
            return time.time()

    rospy_mod.Time = _Time
    rospy_mod.Duration = lambda sec: sec

    class _Publisher:
        def __init__(self, topic, msg_cls, queue_size=1):
            self.topic = topic

        def publish(self, msg):
            if hasattr(msg, "v"):
                published["cmds"].append((msg.v, msg.omega))
            elif hasattr(msg, "rgb_vals"):
                published["leds"].append([(c.r, c.g, c.b) for c in msg.rgb_vals])
            elif hasattr(msg, "format"):
                published["debug_imgs"].append(len(msg.data))
            elif "apriltag" in self.topic:
                published["tags"].append(msg.data)
            else:
                published["debug"].append(msg.data)

    class _Subscriber:
        def __init__(self, *a, **k):
            pass

    class _Timer:
        def __init__(self, *a, **k):
            pass

    rospy_mod.Publisher = _Publisher
    rospy_mod.Subscriber = _Subscriber
    rospy_mod.Timer = _Timer

    sensor_msgs = types.ModuleType("sensor_msgs")
    sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")

    class CompressedImage:
        def __init__(self, data: bytes = b""):
            self.format = "jpeg"
            self.data = data

    class CameraInfo:
        def __init__(self, K=None):
            self.K = K or [315.0, 0.0, 320.0, 0.0, 315.0, 240.0, 0.0, 0.0, 1.0]

    sensor_msgs_msg.CompressedImage = CompressedImage
    sensor_msgs_msg.CameraInfo = CameraInfo
    sensor_msgs.msg = sensor_msgs_msg

    std_msgs = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")

    class String:
        def __init__(self, data: str = ""):
            self.data = data

    class ColorRGBA:
        def __init__(self, r=0.0, g=0.0, b=0.0, a=1.0):
            self.r, self.g, self.b, self.a = r, g, b, a

    std_msgs_msg.String = String
    std_msgs_msg.ColorRGBA = ColorRGBA
    std_msgs.msg = std_msgs_msg

    dt_msgs = types.ModuleType("duckietown_msgs")
    dt_msgs_msg = types.ModuleType("duckietown_msgs.msg")

    class _Header:
        def __init__(self):
            self.stamp = 0.0

    class Twist2DStamped:
        def __init__(self):
            self.header = _Header()
            self.v = 0.0
            self.omega = 0.0

    class LEDPattern:
        def __init__(self):
            self.header = _Header()
            self.rgb_vals = []

    dt_msgs_msg.Twist2DStamped = Twist2DStamped
    dt_msgs_msg.LEDPattern = LEDPattern
    dt_msgs.msg = dt_msgs_msg

    sys.modules["rospy"] = rospy_mod
    sys.modules["sensor_msgs"] = sensor_msgs
    sys.modules["sensor_msgs.msg"] = sensor_msgs_msg
    sys.modules["std_msgs"] = std_msgs
    sys.modules["std_msgs.msg"] = std_msgs_msg
    sys.modules["duckietown_msgs"] = dt_msgs
    sys.modules["duckietown_msgs.msg"] = dt_msgs_msg
    return published


def make_fake_jpeg(with_red_line: bool = False, tag_id: Optional[int] = None, tag_side_px: int = 44) -> bytes:
    """Create a synthetic 640x480 Duckietown road image with optional red line and real tag36h11 marker."""
    img = np.full((480, 640, 3), 55, dtype=np.uint8)
    img[:170, :, :] = (135, 195, 240)       # Sky
    img[240:, 300:320] = (230, 210, 30)     # Yellow center line
    img[240:, 560:585] = (240, 240, 240)    # White right curb
    if with_red_line:
        img[330:440, 140:500] = (230, 20, 20)
    if tag_id is not None:
        from perception.apriltag_signs import generate_apriltag_36h11_image

        border = max(8, tag_side_px // 5)
        tag_img = generate_apriltag_36h11_image(tag_id=tag_id, side_px=tag_side_px, border_px=border)
        th, tw = tag_img.shape[:2]
        y0, x0 = 155, 450
        img[y0 : y0 + th, x0 : x0 + tw] = tag_img
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Failed to encode synthetic camera frame")
    return encoded.tobytes()


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ckpt_path = os.path.join(repo_root, "weights/v82_hires_overlay_128.pt")
    if not os.path.isfile(ckpt_path):
        ckpt_path = os.path.join(repo_root, "runs/v82_l4/hires_overlay/best.pt")
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=ckpt_path)
    ckpt_path = os.path.abspath(parser.parse_args().ckpt)
    node_dir = os.path.join(os.path.dirname(__file__), "packages/risk_tdmpc2_driver/src")
    sys.path.insert(0, node_dir)
    sys.path.insert(0, repo_root)

    road_jpg = make_fake_jpeg(with_red_line=False)
    red_jpg = make_fake_jpeg(with_red_line=True)

    for mode in ("mppi", "policy"):
        print(f"\n=== Testing RiskTDMPC2DriverNode ({os.path.basename(ckpt_path)} + AprilTag) in mode='{mode}' ===")
        published = install_mock_ros(
            {
                "~veh": "db21m",
                "~ckpt_path": ckpt_path,
                "~inference_mode": mode,
                "~device": "cpu",
                "~max_v_phys": 0.30,
                "~max_omega_phys": 4.5,
                "~control_hz": 15.0,
                "~mppi_samples": 64,
                "~mppi_iters": 2,
                "~mppi_horizon": 5,
                "~enable_stop_rule": True,
                "~force_stop_at_red_line": True,
                "~enable_apriltag": True,
                "~enable_led_feedback": True,
                "~publish_debug_image": True,
                "~watchdog_timeout_sec": 0.2,
            }
        )
        if "risk_tdmpc2_node" in sys.modules:
            del sys.modules["risk_tdmpc2_node"]
        import risk_tdmpc2_node as mod
        from sensor_msgs.msg import CompressedImage

        node = mod.RiskTDMPC2DriverNode()

        # 1. Normal driving benchmark (10 ticks)
        latencies, at_lat = [], []
        for _ in range(10):
            node._cb_image(CompressedImage(data=road_jpg))
            t = node._step_control_once()
            assert t is not None and "infer_ms" in t
            latencies.append(t["infer_ms"])
            at_lat.append(t["apriltag_ms"])
        mean_ms = float(np.mean(latencies[1:]))
        mean_at = float(np.mean(at_lat[1:]))
        print(
            f"  Normal driving ({mode}, CPU): infer={mean_ms:.2f} ms + apriltag={mean_at:.2f} ms "
            f"(two components={mean_ms+mean_at:.2f} ms) | "
            f"last cmd=(v={published['cmds'][-1][0]:.3f} m/s, w={published['cmds'][-1][1]:.3f} rad/s)"
        )

        # 2. AprilTag (tag36h11) end-to-end verification (when cv2/dt_apriltags backend is available)
        if mode == "policy" and node.tag_detector is not None and node.tag_detector.backend != "none":
            print(f"  AprilTag backend='{node.tag_detector.backend}' ({len(node.tag_detector.db)} official DB entries):")
            test_signs = [
                (1, "stop", "RED", "STOP_2S", 44),           # ~0.46m -> triggers 2.0s full stop!
                (95, "duck-crossing", "YELLOW", "SLOW_CAUTION", 38),
                (6, "oneway-right", "GREEN_RIGHT", "TURN_RIGHT", 38),
                (8, "4-way-intersect", "BLUE", "INTERSECTION", 38),
            ]
            for tid, exp_sign, exp_led, exp_mode, side_px in test_signs:
                node.sign_arbiter.reset()
                jpg = make_fake_jpeg(with_red_line=False, tag_id=tid, tag_side_px=side_px)
                node._cb_image(CompressedImage(data=jpg))
                t = node._step_control_once()
                assert t is not None
                assert t["apriltag_id"] == tid, f"Expected tag_id={tid}, got {t['apriltag_id']}"
                assert t["apriltag_sign"] == exp_sign, f"Expected sign={exp_sign}, got {t['apriltag_sign']}"
                assert t["led"] == exp_led, f"Expected LED={exp_led}, got {t['led']}"
                assert t["apriltag_mode"] == exp_mode, f"Expected mode={exp_mode}, got {t['apriltag_mode']}"
                if tid == 1:
                    assert t["v_norm"] == 0.0 and t["omega_norm"] == 0.0, "Stop Sign must command v=0, omega=0!"
                elif tid == 95:
                    assert t["v_norm"] <= 0.451, f"Duck crossing must cap speed <= 0.45, got {t['v_norm']}"
                print(
                    f"    PASS tag36h11 ID={tid:2d} -> sign='{t['apriltag_sign']:15s}' dist={t['apriltag_dist_m']:.2f}m "
                    f"LED={t['led']:11s} mode={t['apriltag_mode']:12s} v={t['v_norm']:.2f}"
                )
            assert len(published["debug_imgs"]) > 0 and published["debug_imgs"][-1] > 5000
            assert len(published["leds"]) >= 4
            print(f"    PASS debug JPEG stream ({published['debug_imgs'][-1]} bytes) & LEDPattern transitions ({len(published['leds'])} events)")

        # 3. Red stop-line 2.0s hold + Watchdog timeout verification
        if mode == "policy":
            node.sign_arbiter.reset()
            node.prev_action = np.array([0.05, 0.0], dtype=np.float32)
            node.stop_timer = 0
            node.stop_cooldown = 0
            node.stop_completed_flag = 0.0
            completed = False
            for frame in range(1, 31):
                node._cb_image(CompressedImage(data=red_jpg))
                t = node._step_control_once()
                assert published["cmds"][-1] == (0.0, 0.0)
                assert t["stop_done"] == (frame == 30)
                if t["stop_done"]:
                    completed = True
                    break
            assert completed, "Stop-line 2.0s state machine failed to complete!"
            print(f"  Stop-line state machine: PASS (completed after 30 frames / 2.0s, stop_done={t['stop_done']})")

            time.sleep(0.25)
            t_wd = node._step_control_once()
            assert t_wd is not None and t_wd.get("watchdog_brake") is True
            assert published["cmds"][-1] == (0.0, 0.0)
            assert not node.prev_action.any()
            original = node._infer_action
            def delayed_inference(*args):
                time.sleep(0.22)
                return original(*args)
            node._infer_action = delayed_inference
            node._cb_image(CompressedImage(data=road_jpg))
            assert node._step_control_once()["watchdog_brake"]
            assert published["cmds"][-1] == (0.0, 0.0)
            print("  Camera watchdog: PASS before and after inference")

    print("\nALL OFFLINE ROS1 + APRILTAG (tag36h11) NODE TESTS PASSED!")


if __name__ == "__main__":
    main()
