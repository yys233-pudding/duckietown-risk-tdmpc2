import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from perception.route_stop import (
    RouteStop,
    compatible,
    road_pose,
    red_ahead,
    stop_range,
)
from perception.apriltag_signs import SignBehaviorArbiter
from scripts.stop_audit import crossings, audit_route


class RouteStopTests(unittest.TestCase):
    def setUp(self):
        self.control = RouteStop()
        self.arbiter = SignBehaviorArbiter()
        self.pred = np.zeros(12)
        self.rgb = np.zeros((480, 480, 3), dtype=np.uint8)
        self.sign = SimpleNamespace(
            tag_id=1,
            label="stop",
            traffic_sign_type="stop",
            tvec=(0.175, -0.12, 0.39),
            yaw_deg=172,
            dist_m=0.45,
        )

    def sense(self, seen=True, v=0, done=False):
        vec = [v, 0.0, 0.0, float(done)]
        return self.control.update(
            self.arbiter, [self.sign] if seen else [], self.pred, vec, self.rgb
        )

    def test_stationary_does_not_repeat_and_distance_rearms(self):
        for i in range(165):
            self.assertEqual(self.sense().force_stop, i < 30)
        self.assertEqual(self.arbiter.stop_completed_count, 1)
        self.assertEqual(self.arbiter.stop_cooldown_counter, 0)
        self.assertFalse(self.control.served(1, (0.0, 0.5, 3.14)))
        self.assertFalse(self.control.served(1, (1.0, 0.5, 0.0)))
        for _ in range(80):
            self.sense(False, 1.0)
        self.assertTrue(self.sense().force_stop)

    def test_stale_observation_does_not_initiate_hold(self):
        self.arbiter.stop_cooldown_counter = 2
        self.assertFalse(self.sense().force_stop)
        self.assertFalse(self.sense(False).force_stop)
        self.assertTrue(self.sense().force_stop)
        for _ in range(29):
            self.assertTrue(self.sense(False).force_stop)
        self.assertFalse(self.sense(False).force_stop)

    def test_turning_out_of_view(self):
        self.assertEqual(stop_range(0.0, 0.0), 0.5)
        self.assertEqual(stop_range(0.296, 1.103), 0.65)
        self.assertEqual(stop_range(-0.43, -1.2), 0.74)
        self.assertEqual(stop_range(0.15, 0.16), 0.5)
        self.assertEqual(stop_range(0.03, 1.1), 0.5)

    def test_gate_and_turn_direction(self):
        self.assertTrue(compatible(road_pose(self.sign), self.pred))
        self.sign.yaw_deg = 0
        self.assertFalse(self.sense().force_stop)
        self.assertFalse(compatible((0.70, 0.40, 0), self.pred))
        self.pred[2] = 0.12
        self.assertTrue(compatible((0.38, 0.50, 1.3), self.pred))
        self.assertFalse(compatible((-0.38, 0.50, -1.3), self.pred))

    def test_red_deceleration_and_release(self):
        self.rgb[275:304, 165:315, 0] = 255
        self.assertTrue(red_ahead(self.rgb))
        self.sense(False, 0.64)
        v, w = self.control.speed(0.7, 0.35)
        self.assertAlmostEqual(v, 0.42)
        self.assertAlmostEqual(w, 0.21)
        self.assertEqual(self.control.speed(0.1, 0.05), (0.1, 0.05))
        for _ in range(5):
            self.sense(False, 0.6)
        self.sense(False, 0, True)
        np.testing.assert_allclose(self.control.speed(0.6, -0.3), (0.22, -0.11))
        self.assertEqual(self.control.speed(0.0, 0.0), (0.0, 0.0))
        self.rgb[:, :, 1] = 255
        self.assertFalse(red_ahead(self.rgb))

    def test_peripheral_patch_needs_confirmed_markings(self):
        self.rgb[295:329, 355:, 0] = 240
        self.sense(False, 0.55)
        self.assertFalse(self.control.clipped)
        self.sense(False, 0, True)
        self.sense(False, 0.55)
        self.assertTrue(self.control.clipped)
        v, w = self.control.speed(0.7, 0.1)
        self.assertLess(v, 0.55)
        self.assertLess(w, 0)
        self.assertEqual(self.control.speed(0.0, 0.0), (0.0, 0.0))

    def test_oblique_stripe_aligns_only_on_release(self):
        # Project a physical stripe tilted by 35 degrees into the center view.
        v, u = np.indices(self.rgb.shape[:2])
        pitch = np.deg2rad(19.15)
        depth = 0.108 / (np.sin(pitch) + np.cos(pitch) * (v - 240) / 312.77)
        z = (depth - 0.108 * np.sin(pitch)) / np.cos(pitch)
        x = depth * (u - 240) / 312.77
        stripe = (abs(x) < 0.096) & (abs(z - 0.158 - x * 0.70) < 0.017) & (v > 245)
        self.rgb[stripe, 0] = 235
        for _ in range(5):
            self.sense(False, 0.6)
        self.sense(False, 0)
        self.assertIsNone(self.control.align)
        self.sense(False, 0, True)
        self.assertAlmostEqual(self.control.align, np.arctan(0.7), delta=0.1)
        v, w = self.control.speed(0.68, 0)
        self.assertGreater(w, 0)
        self.assertLessEqual(v, 0.22)
        self.assertEqual(self.control.speed(0, 0), (0, 0))
        for _ in range(25):
            self.sense(False, 0.48, True)
        self.assertIsNone(self.control.align)

    @patch("scripts.stop_audit.locate", return_value=0)
    def test_duplicates_censoring_and_direction(self, locate):
        frames = [
            dict(
                step=i,
                ego=[i * 0.01, 0.0, 0.0],
                mode="CRUISE",
                red_violation=False,
                red_done=False,
                red_zone=False,
                hold=0,
            )
            for i in range(260)
        ]
        frames[0]["boards"] = [[1.0, 0.175, -np.pi / 2]]
        ep = dict(frames=frames, red_stops2s=0, pending=False, violation_steps=[])
        events = [
            dict(step=i, frames=30, evidence_step=i, projected_dist_m=0.4)
            for i in (0, 40, 120, 240)
        ]
        stats = audit_route(ep, events)
        self.assertEqual(stats["crossings"], 1)
        self.assertEqual(stats["covered"], 1)
        self.assertEqual(
            [e["status"] for e in events], ["aligned", "repeat", "censored", "censored"]
        )
        frames[-1]["red_zone"] = True
        with self.assertRaisesRegex(ValueError, "Unfinished stop"):
            audit_route(ep, events)

    def test_directional_board_crossings(self):
        poses = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.0, 0.0]])
        boards = np.array(
            [[0.2, 0.175, -np.pi / 2], [0.4, -0.175, np.pi / 2], [0.4, 1.2, -np.pi / 2]]
        )
        self.assertEqual(crossings(poses, boards), [(1, 0)])
