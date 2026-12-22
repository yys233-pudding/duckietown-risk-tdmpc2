import unittest
from unittest.mock import patch
from pathlib import Path
import cv2
import numpy as np
import torch

from models.junction import cross_curb, JunctionRecovery
from perception.apriltag_signs import SignBehaviorArbiter, SignDecision
from perception.side_stop import SideStop
from perception.sim_stop import calibrated


def read(name):
    return cv2.imread(str(Path("results/bplus") / name))[:, :, ::-1]


class BPlusTests(unittest.TestCase):
    def test_same_camera_and_real_code(self):
        full, center = read("side.png"), read("center.png")
        np.testing.assert_array_equal(
            full[:, SideStop.margin : -SideStop.margin], center
        )
        self.assertFalse(any(d.label == "stop" for d in calibrated(75).detect(center)))
        detector = SideStop()
        self.assertEqual(detector.supplement(full, [], 0), [])
        self.assertEqual(detector.supplement(full, [], 1), [])
        d = detector.supplement(full, [], 3)[0]
        self.assertEqual(d.label, "stop")
        self.assertAlmostEqual(d.dist_m, 0.702, delta=0.04)
        self.assertGreater(d.center[0], SideStop.margin + 480)
        self.assertAlmostEqual(d.center[1], 149, delta=3)
        with patch.object(detector.detector, "detect", side_effect=AssertionError):
            self.assertEqual(detector.supplement(full, [d], 6), [d])
        detector.reset()
        self.assertEqual(detector.supplement(full, [], 9), [])
        self.assertEqual(detector.supplement(full, [], 18), [])

    def test_turn_entry_and_brake(self):
        frame = read("curb.png")
        angle, distance = cross_curb(frame)
        self.assertAlmostEqual(distance, 0.417, delta=0.01)
        self.assertAlmostEqual(angle, 0.27, delta=0.02)
        self.assertIsNone(cross_curb(np.zeros_like(frame)))
        recovery = JunctionRecovery()
        y = torch.tensor(
            [
                -0.077,
                -0.167,
                -0.025,
                0.03,
                0.102,
                0.94,
                0.89,
                0.73,
                -5.0,
                -10.0,
                0.38,
                0.4,
            ]
        )
        vec = np.zeros(4, dtype=np.float32)
        for expected in [0, 1]:
            recovery.follow(y, frame, vec, [0.7, 0.1], 1.0)
            self.assertEqual(recovery.events, expected)
        stop = SignDecision(force_stop=True, speed_cap=0.0)
        cmd = recovery.follow(y, frame, vec, [0.7, 0.1], stop.speed_cap)
        self.assertEqual(cmd[0], 0.0)
        self.assertEqual(SignBehaviorArbiter.apply_to_action(*cmd, stop), (0.0, 0.0))
        vec[2] = 0.5
        self.assertEqual(recovery.follow(y, frame, vec, [0.7, 0.1], 1.0), (0.0, 0.0))
        recovery.reset()
        self.assertIsNone(recovery.angle)
        self.assertEqual(recovery.events, 0)
        self.assertIsNone(recovery.gap)

    def test_follow_remembers_a_cone_through_the_turn(self):
        controller = JunctionRecovery()
        controller.angle = 1.6
        controller.remaining = 0.2
        controller.radius = 0.3
        y = torch.zeros(12)
        for k in (8, 9):
            y[k] = -10
        controller.follow(y, read("cone.png"), np.zeros(4), [0.6, 0.1], 0.45)
        self.assertTrue(0.35 < controller.gap < 0.7)

    def test_audit_requires_recent_evidence_and_full_hold(self):
        from scripts.report_probes import audit_frames
        import copy

        frames = []
        for i in range(32):
            frames.append(
                dict(
                    step=i,
                    primary="stop",
                    hold=max(0, (i - 1) % 30) if i >= 2 else 0,
                    zero=i >= 2,
                    mode="STOP_2S" if i >= 2 else "CRUISE",
                    stop=[[1220, 140, 0.7, 50]] if i == 0 else [],
                    projected=[],
                    wide_vis=[[1220, 140, 50, 40, 0.69]] if i == 0 else [],
                    source="side" if i == 0 else "none",
                    native=False,
                    wide=i == 0,
                    retry=False,
                )
            )
        r = dict(
            frames=frames,
            map="fixture",
            seed=0,
            steps=len(frames),
            arm="both",
            tag_stops2s=1,
            pending=False,
            stop_seen_frames=1,
            audit=dict(triggers=1, held=30, seen=1, inside=0, closest=0.7),
        )
        event = audit_frames(copy.deepcopy(r), memory_steps=12)[0]
        self.assertEqual(
            (event["step"], event["evidence_step"], event["projected_dist_m"]),
            (2, 0, 0.69),
        )
        with self.assertRaises(ValueError):
            audit_frames(copy.deepcopy(r), memory_steps=2)
        frames[-1]["zero"] = False
        with self.assertRaises(ValueError):
            audit_frames(r, memory_steps=12)
