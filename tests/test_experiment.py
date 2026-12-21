import unittest

import numpy as np
import torch

from buffers import SequenceReplayBuffer


class ReplayTest(unittest.TestCase):
    def make(self, length):
        buf = SequenceReplayBuffer(43, (1, 1, 1), 1, 1, 6)
        for ep in range(10):
            for i in range(length):
                end = i == length - 1
                img = np.array([[[ep]]])
                vec = np.array([i])
                aux = np.zeros(6)
                buf.add(img, vec, np.zeros(1), 0, float(end), aux, end,
                        final_obs=(img, vec + 1, aux) if end else None)
        return buf

    def test_terminal_cost_and_successor_after_wrap(self):
        batch = self.make(8).sample(128, 5, torch.device('cpu'), 1.)
        self.assertTrue(batch['dones'][-1].all())
        self.assertTrue(batch['costs'][-1].all())
        self.assertTrue((batch['vecs'][-1] == 8).all())
        self.assertTrue((batch['imgs'][0] == batch['imgs'][-1]).all())
        self.assertFalse(batch['dones'][:-1].any())

    def test_no_mixed_episodes(self):
        buf = self.make(3)
        with self.assertRaises(ValueError):
            buf.sample(64, 5, torch.device('cpu'))


class MetricsTest(unittest.TestCase):
    def test_requirements(self):
        from scripts.benchmark_metrics import passes
        good = dict(stage=3, laps=1, collision=False, off=False, violation=False,
                    red=1, tag=1, overtakes=1, pending=False)
        self.assertTrue(passes(**good))
        for field in ('collision', 'off', 'violation', 'pending', 'red', 'tag', 'overtakes', 'laps'):
            self.assertFalse(passes(**{**good, field: not good[field]}), field)
        self.assertTrue(passes(**{**good, "stage": 2, "red": 0}))

    def test_pass_requires_crossing(self):
        from types import SimpleNamespace
        from scripts.benchmark_metrics import PassCounter
        obj = SimpleNamespace(pos=np.zeros(3), _fwd_unit_2d=np.array([1., 0.]))
        c = PassCounter([obj])
        for x, z, count in [(-.4, 0, 0), (-.2, .6, 0), (.3, 0, 0),
                            (-.3, 0, 0), (.2, .2, 1), (.4, 0, 1)]:
            self.assertEqual(c.update(np.array([x, 0, z]), 0, False), count)

    def test_red_hold_must_be_continuous(self):
        import yaml
        from envs import make_duckietown_env
        from pathlib import Path
        cfg = yaml.safe_load(Path('configs/v82_overlay.yaml').read_text())
        env = make_duckietown_env(cfg, mock=True)
        _, _, info = env.reset()
        env._extract_gt_state = lambda *a: dict(info['gt'], in_stop_zone=True)
        for v in [0.] * 16 + [.2] + [0.] * 29:
            self.assertFalse(env.step(np.array([v, 0.]))[-1]['stop_completed'])
        self.assertTrue(env.step(np.zeros(2))[-1]['stop_completed'])

    def test_expired_stop_sign_does_not_repeat(self):
        from perception.apriltag_signs import SignBehaviorArbiter
        from types import SimpleNamespace
        a = SignBehaviorArbiter()
        tag = SimpleNamespace(traffic_sign_type='stop', label='stop', tag_id=1, dist_m=.4)
        self.assertTrue(a.update([tag]).force_stop)
        self.assertEqual(sum(a.update([]).force_stop for _ in range(250)), 29)
        self.assertEqual(a.stop_completed_count, 1)

    def test_latent_terminal(self):
        from scripts.train_v81_qcost import LatentSequenceBuffer
        b = LatentSequenceBuffer(12, 1, 1, 6)
        for i in range(5):
            b.add(np.array([i]), np.zeros(1), 0, float(i == 4), np.zeros(6),
                  i == 4, False, (np.array([5]), np.zeros(6)))
        batch = b.sample(4, 5, torch.device('cpu'))
        self.assertTrue((batch['zs'][-1] == 5).all())
        self.assertTrue(batch['dones'][-1].all())


class PlannerTest(unittest.TestCase):
    def test_emergency_cannot_accelerate_stationary_command(self):
        from pathlib import Path
        import yaml
        from models import RiskAwareTDMPC2Agent
        from unittest.mock import patch
        cfg = yaml.safe_load(Path('configs/v82_overlay.yaml').read_text())
        cfg['mppi'].update(num_samples=4, num_pi_trajs=2, iterations=1, horizon=1, max_std=0., min_std=0.)
        torch.set_num_threads(1)
        agent = RiskAwareTDMPC2Agent(cfg, torch.device('cpu'))
        img = np.zeros((12, 128, 128), dtype=np.uint8)
        with patch.object(agent.model, 'pi', return_value=(torch.zeros(2, 2), None)), \
                patch.object(agent, '_rollout_value_and_risk', return_value=(torch.zeros(4), torch.ones(4))):
            command, info = agent.act(img, np.zeros(4, dtype=np.float32), eval_mode=True)
        self.assertEqual(info['failsafe'], 1)
        self.assertEqual(command[0], 0.)

    def test_explicit_randomization_config(self):
        from pathlib import Path
        import yaml
        from envs import make_duckietown_env
        cfg = yaml.safe_load(Path('configs/v82_overlay.yaml').read_text())
        for flag in (False, True):
            cfg['env']['domain_rand'] = flag
            env = make_duckietown_env(cfg, mock=True)
            self.assertEqual(env.domain_rand, flag)
