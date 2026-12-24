"""Regression checks for the deployment. Run from repository root with PYTHONPATH=."""

import unittest
import cv2
import numpy as np
import torch

from driver import DriveGate
from controller import Controller, View, forward_normal


class DeploymentChecks(unittest.TestCase):
    def test_gate_requires_manual_then_lane_and_hold(self):
        g = DriveGate()
        g.update_mode("LANE_FOLLOWING")
        g.button([0] * 7 + [1], 15)
        g.command = (0.08, 0.1, 15)
        self.assertEqual(g.output(15), (0.0, 0.0))
        g.update_mode("NORMAL_JOYSTICK_CONTROL")
        g.update_mode("LANE_FOLLOWING")
        g.command = (0.08, 0.1, 16.0)
        self.assertEqual(g.output(16.0), (0.0, 0.0))
        g.button([0] * 7 + [1], 16.0)
        self.assertEqual(g.output(16.1), (0.08, 0.1))
        self.assertEqual(g.output(16.37), (0.0, 0.0))
        g.command = (0.08, 0.1, 16.3)
        self.assertEqual(g.output(16.42), (0.0, 0.0))
        g.button([0] * 6 + [1, 1], 16.5)
        self.assertEqual(g.output(16.51), (0.0, 0.0))

    def test_real_camera_profile(self):
        v = View(
            640,
            480,
            [307.738, 0, 329.692, 0, 314.983, 244.461, 0, 0, 1],
            [-0.256589, 0.044812, -0.005053, 0.001309, 0],
            "plumb_bob",
        )
        self.assertAlmostEqual(v.coverage["horizontal_deg"], 117, delta=0.5)
        self.assertAlmostEqual(v.coverage["vertical_deg"], 87, delta=0.6)
        bgr = np.random.default_rng(42).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        wide = v.apply(bgr, True)
        full = cv2.cvtColor(
            cv2.remap(bgr, *v.maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
        )
        np.testing.assert_array_equal(wide[64:320], full[64:320])
        np.testing.assert_array_equal(wide[:, 480:960], full[:, 480:960])
        self.assertRaises(ValueError, v.apply, bgr[:320], False)

    def test_real_weights_detector_and_red_hold(self):
        torch.set_num_threads(1)
        ctrl = Controller("weights/joint/B_31.pt")
        self.assertEqual(ctrl.key, "B_31")
        img = cv2.imread("results/bplus/side.png")[:, :, ::-1].copy()
        self.assertEqual(ctrl.side.supplement(img, [], 0), [])
        hit = ctrl.side.supplement(img, [], 3)[0]
        self.assertEqual(hit.label, "stop")
        self.assertAlmostEqual(
            forward_normal(hit, ctrl.center.backend).yaw_deg, -86, delta=6
        )
        ctrl.reset()
        wide = np.zeros((480, 1440, 3), np.uint8)
        wide[330:440, 570:871, 0] = 255
        for i in range(30):
            self.assertEqual(ctrl.control(wide)[:2], (0.0, 0.0))
        self.assertTrue(ctrl.vec[3])
        self.assertGreater(ctrl.control(wide)[0], 0)
        ctrl.worker.shutdown()


if __name__ == "__main__":
    unittest.main()
