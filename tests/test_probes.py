import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from perception.sim_stop import StopRecovery, calibrated
from scripts.frozen_forecast import windows
from scripts.train_frozen import indices, ridge
from scripts.report_probes import audit_frames


class ProbeTest(unittest.TestCase):
    def test_windows(self):
        data = SimpleNamespace(
            data=dict(
                episode=np.array([0] * 5 + [1] * 4),
                val=np.array([False] * 5 + [True] * 4),
                actions=np.arange(18).reshape(9, 2),
                aux_gts=np.arange(27).reshape(9, 3),
            )
        )
        np.testing.assert_array_equal(indices(data, True), [0, 1, 2, 3])
        ids, a, y = windows(data, True)
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(a[1], np.arange(2, 8))
        np.testing.assert_array_equal(y[1], [12, 13, 14])
        np.testing.assert_array_equal(windows(data, False)[0], [0, 1, 5])

    def test_ridge_never_centers_on_test(self):
        x = np.array([[-1.0], [1.0]])
        pred = ridge(x, 2 * x + 3, np.array([[0.0], [3.0]]))
        np.testing.assert_allclose(pred, [[3.0], [7.0]])

    def test_optics(self):
        detector = calibrated(75)
        self.assertAlmostEqual(detector.fx, 312.774, places=2)
        self.assertAlmostEqual(detector.tag_size_m, 0.06325)
        det = calibrated(75, 2, 64)
        self.assertAlmostEqual(det.fy, 2 * detector.fy)
        self.assertEqual(det.cy, 352)

    def test_confirmation_and_reset(self):
        with patch("perception.sim_stop.calibrated", side_effect=lambda *a: Mock()):
            detector = StopRecovery("wide")
        detector.crop.detect.return_value = []
        stop = SimpleNamespace(label="stop", tag_id=1, dist_m=0.65)
        detector.peripheral.detect.return_value = [stop]
        rgb = np.zeros((480, 480, 3), np.uint8)

        def detect(step):
            return detector.supplement(rgb, [], rgb, step)

        self.assertEqual(detect(0), [])
        self.assertEqual(detect(1), [])
        self.assertEqual(detect(3), [stop])
        detector.reset()
        self.assertEqual(detect(6), [])
        stop.dist_m = 1.1
        self.assertEqual(detect(9), [])
        self.assertEqual(detect(12), [])
        self.assertEqual(detector.supplement(rgb, [stop], rgb, 15), [stop])
        self.assertEqual(detector.source, "native")

    def test_audit_demands_zero_commands(self):
        frames = [
            dict(
                step=i,
                primary="stop",
                mode="STOP_2S",
                hold=(i + 1) % 30,
                source="native",
                native=True,
                wide=False,
                retry=False,
                zero=True,
                stop=[[1, 2, 0.8, 100]],
                projected=[],
                wide_vis=[],
            )
            for i in range(30)
        ]
        row = dict(
            frames=frames,
            audit=dict(seen=30, held=30, triggers=1, inside=0, closest=0.8),
            arm="baseline",
            map="m",
            seed=1,
            steps=30,
            stop_seen_frames=30,
            tag_stops2s=1,
            pending=False,
        )
        self.assertEqual(audit_frames(dict(row))[0]["frames"], 30)
        frames[15]["zero"] = False
        with self.assertRaises(ValueError):
            audit_frames(dict(row))
