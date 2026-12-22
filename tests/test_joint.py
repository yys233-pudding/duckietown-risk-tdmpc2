import unittest
from unittest.mock import patch
import numpy as np
import torch

from models import RiskAwareTDMPC2Agent
from models.lane_recovery import LanePreview, LaneRecovery
from scripts.eval_joint import ARMS, Controller, source
from scripts.train_joint import config, preview, train_step


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        cfg = config()
        cfg["model"].update(latent_dim=32, mlp_dim=32)
        cfg["mppi"].update(horizon=3, iterations=2, num_samples=8, num_pi_trajs=2)
        self.cfg = cfg
        self.img = np.zeros((12, 64, 64), np.uint8)
        self.vec = np.zeros(4, np.float32)

    def test_loss_matrix_and_gradients(self):
        b = {
            k: torch.rand(t, 3, *dims)
            for k, t, dims in [
                ("imgs", 4, (12, 64, 64)),
                ("vecs", 4, (4,)),
                ("actions", 3, (2,)),
                ("expert_actions", 3, (2,)),
                ("rewards", 3, (1,)),
                ("costs", 3, (1,)),
                ("dones", 3, (1,)),
            ]
        }
        for g in "ABCD":
            torch.manual_seed(101)
            agent = RiskAwareTDMPC2Agent(self.cfg, torch.device("cpu"))
            data = b.copy()
            if g in "BD":
                data["aux_gts"] = torch.rand(4, 3, 10)
            stats = train_step(agent, data, g)
            for key, active in [
                ("transition", "CD"),
                ("reward", "CD"),
                ("hazard", "CD"),
                ("geometry", "BD"),
                ("future", "D"),
            ]:
                self.assertEqual(stats[key].item() > 0, g in active)
            for name, active in [
                ("policy", "ABCD"),
                ("encoder", "ABCD"),
                ("aux_head", "BD"),
                ("dynamics_ensemble", "CD"),
                ("cost_head", "CD"),
                ("reward_head", "CD"),
            ]:
                grad = next(getattr(agent.model, name).parameters()).grad
                self.assertEqual(
                    grad is not None and grad.abs().sum().item() > 0, g in active
                )

    def test_shared_inference(self):
        for arm in ARMS:
            c = Controller.__new__(Controller)
            c.agent = RiskAwareTDMPC2Agent(self.cfg, torch.device("cpu"))
            c.mode = "mppi" if arm.startswith("E") else "policy"
            c.recovery = LaneRecovery() if arm.endswith("+") else None
            net = c.agent.model.eval()
            with patch.object(net, "encode", wraps=net.encode) as enc, patch.object(
                net, "aux_predict", wraps=net.aux_predict
            ) as aux, patch.object(net, "next_latent", wraps=net.next_latent) as dyn:
                torch.manual_seed(103)
                a, _, p = c.infer(self.img, self.vec)
                self.assertEqual(enc.call_count, 1)
                self.assertEqual(aux.called, arm.endswith("+"))
                self.assertEqual(dyn.called, arm.startswith("E"))
                self.assertEqual(p is not None, arm.endswith("+"))
            if arm.startswith("E"):
                self.assertEqual(source(arm, 31), "D_31")
                torch.manual_seed(103)
                c.agent.reset_planner()
                np.testing.assert_array_equal(
                    a, c.agent.act(self.img, self.vec, eval_mode=True)[0]
                )

    def test_paired_contrasts_keep_training_seeds_together(self):
        from scripts.report_joint import paired, SEEDS, STARTS

        # A gain at every start for only one training seed must have zero
        # bootstrap spread when all three replicas are resampled together.
        data = {
            (arm, seed, m, i): dict(
                ok=int(arm == "B" and seed == SEEDS[0]), coll=0, off=0, dist_m=0.0
            )
            for arm in "ABCD"
            for seed in SEEDS
            for m, i in STARTS
        }
        pair = paired(data, {"B": 1, "A": -1})
        self.assertEqual((pair["wins"], pair["losses"]), (len(STARTS), 0))
        effect = paired(data, {"D": 1, "B": -1, "C": -1, "A": 1})
        for column in ("success_pp", "success_pp_lo", "success_pp_hi"):
            self.assertEqual(effect[column], -33.333)

    def test_preview_scales(self):
        old = LanePreview()
        y = torch.randn(3, 12)
        torch.testing.assert_close(preview(y), y * old.scale + old.offset)

    def test_invalid_fusion(self):
        for bad in ["A+", "C+", "F"]:
            with self.assertRaises(ValueError):
                source(bad, 31)
