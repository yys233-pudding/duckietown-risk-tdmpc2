import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import yaml

from models import RiskAwareTDMPC2Agent
from models.lane_recovery import LanePreview, LaneRecovery
from scripts.ablation_eval import settings
from scripts.train_ablation import FixedReplay, H, B, Baseline


class AblationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = yaml.safe_load(Path("configs/v82_overlay.yaml").read_text())
        self.cfg["env"]["camera_height"] = 32
        self.cfg["model"].update(mlp_dim=32, latent_dim=32)
        self.agent = RiskAwareTDMPC2Agent(self.cfg, torch.device("cpu"))
        self.b = {
            key: torch.rand(t, B, *shape)
            for key, t, shape in [
                ("imgs", H + 1, (12, 32, 32)),
                ("vecs", H + 1, (4,)),
                ("actions", H, (2,)),
                ("expert_actions", H, (2,)),
                ("aux_gts", H + 1, (6,)),
                ("dones", H, (1,)),
                ("rewards", H, (1,)),
                ("costs", H, (1,)),
            ]
        }

    def test_free_uses_no_predictions(self):
        net = self.agent.model
        before = next(net.policy.parameters()).detach().clone()
        with patch.object(net, "next_latent", side_effect=AssertionError), patch.object(
            net, "reward_logits", side_effect=AssertionError
        ), patch.object(net, "cost_logits", side_effect=AssertionError):
            stats = self.agent.update(self.b, 10.0, world_model=False)
        self.assertEqual(stats["loss_cons"] + stats["loss_rew"] + stats["loss_cost"], 0)
        self.assertFalse(torch.equal(before, next(net.policy.parameters())))
        self.assertIsNone(next(net.dynamics_ensemble.parameters()).grad)
        stats = self.agent.update(self.b, 10.0, world_model=True)
        for key in ("loss_cons", "loss_rew", "loss_cost"):
            self.assertGreater(stats[key], 0)

    def test_baselines_do_not_use_world_model(self):
        for kind in ("bc", "sac"):
            baseline = Baseline(self.agent, kind)
            data = self.b.copy()
            if kind == "sac":
                del data["expert_actions"]
            with patch.object(
                self.agent.model, "next_latent", side_effect=AssertionError
            ):
                losses = baseline.update(data)
            self.assertTrue(all(np.isfinite(list(losses.values()))))

    def test_windows_and_frame_stacks_do_not_cross_resets(self):
        replay = FixedReplay.__new__(FixedReplay)
        frames = np.broadcast_to(
            np.arange(14, dtype="uint8")[:, None, None, None], (14, 3, 128, 128)
        )
        replay.init(
            dict(
                episode=np.asarray([0] * 5 + [1] * 5 + [2] * 4),
                val=np.arange(14) >= 10,
                frames=frames,
            )
        )
        np.testing.assert_array_equal(replay.starts, [0, 1, 5, 6])
        np.testing.assert_array_equal(replay.val, [10, 11, 12])
        x = replay.imgs(np.array([5, 6, 8]), "cpu")[:, ::3, 0, 0] * 255.0
        np.testing.assert_allclose(x, [[5] * 4, [5, 5, 5, 6], [5, 6, 7, 8]])

    def test_common_controls_and_pursuit(self):
        for name in ("bc_31", "sac_31", "free_31", "wm_31", "policy", "mppi"):
            plain = settings(name, Path("."))
            augmented = settings(name + "+", Path("."))
            self.assertTrue(plain["turn_brake"] and plain["shared_red"])
            self.assertIsNone(plain.pop("preview"))
            self.assertTrue(augmented.pop("preview"))
            self.assertEqual(plain, augmented)
        self.assertFalse(settings("pursuit", Path("."))["ckpt_path"])
        with patch("torch.load", return_value={"net": LanePreview().state_dict()}):
            c = LaneRecovery("dummy")
        pred = torch.tensor(
            [[0.0, 0.0, -0.025, -0.025, 0.0, 1.0, 1.0, 1.0, -10.0, -10.0, 0.0, 0.0]]
        )
        with patch.object(c.model, "forward", return_value=pred):
            v, w = c.correct(np.zeros((480, 480, 3), np.uint8), np.zeros(4), None, 1.0)
        self.assertAlmostEqual(v, 0.716)
        self.assertAlmostEqual(w, 0.0)


class PairedReportTest(unittest.TestCase):
    def test_paired_replicas_stay_together(self):
        from scripts.report_ablation import contrast, STARTS, expand

        rows = {}
        for group in ("free", "wm"):
            for i, arm in enumerate(expand(group)):
                for name, seed in STARTS:
                    gain = 1 if i == 0 else -1 if i == 1 else 0
                    passed = int(gain == (1 if group == "wm" else -1))
                    rows[arm, name, seed] = dict(
                        ok=passed, dist_m=passed, coll=1 - passed, off=0
                    )
        pair = contrast(rows, "free", "wm")
        self.assertEqual((pair["n"], pair["wins"], pair["losses"]), (162, 54, 54))
        for key in ("delta_pp", "lo", "hi", "coll_lo", "coll_hi", "m_lo", "m_hi"):
            self.assertEqual(pair[key], 0)
        with self.assertRaises(ValueError):
            contrast(rows, "policy", "wm")

    def test_reject_incomplete_report(self):
        from scripts.report_ablation import check

        with self.assertRaisesRegex(ValueError, "Missing"):
            check({})
