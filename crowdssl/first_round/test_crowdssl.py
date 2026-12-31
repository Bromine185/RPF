"""python -m unittest crowdssl.first_round.test_crowdssl   (needs PyTorch)"""
import unittest
import numpy as np
import torch
from crowdsim.engine import make_config, random_settings, layout_of
from crowdsim.graph import to_graph
from crowdsim.sim import Simulation
from dataclasses import asdict
from .data import arrivals, grids, patch_counts
from .model import CONTEXT, ROLLOUT, Model, sigreg, ssl_loss


class T(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_grid_keeps_everyone(self):
        f = np.zeros((50, 8)); r = np.random.default_rng(0)
        f[:, 1], f[:, 2], f[:, 3], f[:, 5] = r.uniform(0, 100, 50), r.uniform(0, 12, 50), 1.5, 1
        n = to_graph(f)[0]
        g = grids(dict(nodes=np.concatenate([n, n[:20]]), node_ptr=np.array([0, 50, 70]), times=np.arange(2)))
        self.assertEqual(g[:, 0].sum((1, 2)).tolist(), [50, 20])
        self.assertAlmostEqual(float(g[0, 1].sum()), 75, places=3)
        self.assertEqual(patch_counts(g[:, 0]).sum((1, 2)).tolist(), [50, 20])

    def test_redrawn_arrivals_match_the_run(self):
        cfg = make_config(random_settings(3), 3)
        meta = dict(config=asdict(cfg), layout="corridor", gap=3.0, minutes=0.4)
        s = Simulation(layout_of(meta), cfg); _, frames, waiting = s.run(24)
        a = arrivals(meta, 24).sum(1).cumsum()
        ids = np.maximum.accumulate([f[:, 0].max(initial=-1) + 1 for f in frames])
        for k in (10, 23):                                # entered + still waiting = scheduled so far
            self.assertAlmostEqual(ids[k] + waiting[k], a[k - 1], delta=3)

    def test_sigreg_tells_good_from_collapsed(self):
        good, x = sigreg(torch.randn(512, 32)), torch.randn(512, 32)
        for bad in (torch.zeros(512, 32), x[:1].expand(512, 32), x * 0.1, x * 5, x[:, :1].expand(-1, 32)):
            self.assertGreater(sigreg(bad), 5 * good)

    def test_sigreg_ignores_masked_samples(self):
        x = torch.randn(512, 32); y = torch.cat([x, torch.full((300, 32), 9.0)])
        w = torch.cat([torch.ones(512), torch.zeros(300)])
        torch.manual_seed(1); a = sigreg(x)
        torch.manual_seed(1); b = sigreg(y, w)
        self.assertAlmostEqual(float(a), float(b), places=3)

    def test_gradients_reach_everything_through_both_sides(self):
        m = Model(); torch.nn.init.normal_(m.predictor.out.weight, std=.01)
        g = torch.rand(3, CONTEXT + ROLLOUT, 4, 100, 12)
        ssl_loss(m, g, torch.rand(3, CONTEXT + ROLLOUT, 2), directions=64)[0].backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name); self.assertTrue(p.grad.abs().sum() > 0, name)

    def test_arrivals_change_the_forecast_at_the_right_end(self):
        m = Model().eval(); torch.nn.init.normal_(m.predictor.out.weight)
        z = torch.randn(1, CONTEXT, 32, 25, 3)
        with torch.no_grad():
            m.predictor.blocks = torch.nn.ModuleList()    # local only, to see where arrivals enter
            d = (m.rollout(z, torch.tensor([[[0., 40.]]]), 1) - m.rollout(z, torch.zeros(1, 1, 2), 1)).abs().sum((0, 1, 2, 4))
        self.assertGreater(d[-1], 0); self.assertEqual(d[:-1].sum(), 0)


if __name__ == "__main__":
    unittest.main()
