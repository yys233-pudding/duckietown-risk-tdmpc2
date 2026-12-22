import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from envs import make_duckietown_env
from models.lane_recovery import LaneRecovery, LanePreview


class LaneTest(unittest.TestCase):
    def test_outward_motion_increases_risk(self):
        cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
        cfg["env"]["stage"] = 1
        env = make_duckietown_env(cfg, mock=True)

        def risk(d, phi):
            _, _, info = env.reset()
            gt = dict(
                info["gt"],
                d=d,
                phi=phi,
                collision=False,
                off_road=False,
                wrong_way=False,
            )
            with patch.object(env, "_extract_gt_state", return_value=gt):
                return env.step(np.array([0.6, 0.0]))[3]

        self.assertGreater(risk(0.04, 0.4), risk(0.04, -0.4))
        self.assertGreater(risk(-0.22, -0.4), risk(-0.22, 0.4))

    def setUp(self):
        with patch("torch.load", return_value={"net": LanePreview().state_dict()}):
            self.controller = LaneRecovery("test")

    def test_blind_zone_and_reset(self):
        c = self.controller
        normal = c.shift(0, 0.3, 0)
        self.assertEqual(c.shift(0.99, 0.28, 0.5), normal)
        passing = c.shift(0.99, 0.28, 0.5)
        self.assertGreater(passing, 0.18)
        for _ in range(45):
            self.assertEqual(c.shift(0, 0, 0), passing)
        for _ in range(45):
            c.shift(0, 0, 0.6)
        self.assertEqual(c.shift(0, 0, 0), normal)
        c.shift(1.0, 0.36, 0)
        c.reset()
        self.assertIsNone(c.gap)

    def test_opposite_lane_does_not_trigger_a_pass(self):
        c = self.controller
        for _ in range(8):
            c.shift(0.71, 0.55, 0.4, other=0.91)
        self.assertIsNone(c.gap)
        c.shift(1.0, 0.51, 0.3)
        c.shift(1.0, 0.51, 0.3)
        self.assertIsNotNone(c.gap)
        c.shift(0.0, 0.49, 0.4, other=0.96)
        self.assertIsNone(c.gap)

    def test_steering_brake_and_caps(self):
        c = self.controller
        img = np.zeros((480, 480, 3), np.uint8)
        vec = np.zeros(4)

        def drive():
            return c.correct(img, vec, [0.2, 0.0], 0.4, True)

        pred = torch.tensor(
            [[0.0, 0.0, 0.05, 0.05, 0.05, 1.0, 1.0, 1.0, -10.0, -10.0, 0.0, 0.0]]
        )
        with patch.object(c.model, "forward", return_value=pred):
            v, w = drive()
            self.assertGreater(w, 0)
            self.assertLessEqual(v, 0.2)
            pred[:, 2:5] = -0.1
            self.assertLess(drive()[1], 0)
            img[370:410, :, 0] = 255
            self.assertEqual(drive(), (0.0, 0.0))
            for _ in range(6):
                drive()
            self.assertGreater(drive()[0], 0)  # visual false alarm, no active timer
            vec[2] = 0.5
            self.assertEqual(drive(), (0.0, 0.0))
            vec[3] = 1
            self.assertGreater(drive()[0], 0)

    def test_turn_speed_respects_emergency_and_sign(self):
        from models.lane_recovery import turn_speed

        self.assertAlmostEqual(turn_speed(0.5, 0.4, 0.08), 0.1)
        self.assertAlmostEqual(turn_speed(0.5, -0.4, -0.08), 0.1)
        self.assertEqual(turn_speed(0.04, 0.4, 0.08), 0.04)
        self.assertEqual(turn_speed(0.0, 0.4, 0.08), 0.0)
        self.assertEqual(turn_speed(0.5, 0.0, 0.0), 0.5)
