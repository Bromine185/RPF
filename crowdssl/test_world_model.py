"""python -m unittest crowdssl.test_world_model   (needs PyTorch)"""
import unittest
import numpy as np
import torch
from crowdsim.geometry import corridor, narrowing
from .data import floor_map
from .model import CONTEXT, Model
from .world_model import NUDGES, THROUGH, WorldModel, openings


def crowd(floor, seed=0):
    """(1, CONTEXT, 4, 100, 12) grids of people standing on the floor, some facing each way."""
    r = torch.Generator().manual_seed(seed)
    right, left = (torch.poisson(torch.full((1, CONTEXT, 100, 12), 1.0) * floor, generator=r) for _ in range(2))
    return torch.stack([right + left, 1.3 * (right - left), 0 * right, right - left], 2)


class T(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0); self.m = WorldModel().eval()
        for p in (self.m.nudge[4], self.m.crowding, self.m.jepa.predictor.out):
            torch.nn.init.normal_(p.weight, std=0.3)            # as after training: corrections are at work

    def test_nobody_appears_or_vanishes(self):
        for g in (corridor(), narrowing(gap=1.5)):
            place = openings(torch.tensor(floor_map(g))[None]); r = torch.Generator().manual_seed(1)
            n = torch.rand(1, 2, 50, 6, generator=r) * 25 * place[0][:, None] / 4; q = torch.tensor([[30., 0.]]); gone = 0
            before = n.sum() + q.sum()
            for _ in range(60):
                n, q, out = self.m.move(n, q, torch.tensor([[2., 1.]]), 3 * torch.randn(1, NUDGES, 50, 6, generator=r), place); gone += out.sum()
                self.assertGreaterEqual(float(n.min()), -1e-4); self.assertGreaterEqual(float(q.min()), -1e-4)
            self.assertAlmostEqual(float(n.sum() + q.sum() + gone), float(before) + 180, delta=0.05)

    def test_a_gap_limits_the_flow(self):
        for gap in (1.5, 4.0):
            place = openings(torch.tensor(floor_map(narrowing(gap=gap)))[None]); n = torch.zeros(1, 2, 50, 6); n[:, 0, 15:25] = 12
            past, q, none = n[:, 0, 25:].sum(), torch.zeros(1, 2), torch.zeros(1, NUDGES, 50, 6)
            for _ in range(20):
                n, q, _ = self.m.move(n, q, q * 0, none, place)
            through = float(n[:, 0, 25:].sum() - past) / 20 / gap
            self.assertLessEqual(through, THROUGH + 1e-3); self.assertGreater(through, 0.4 * THROUGH)

    def test_mirrored_crowds_have_mirrored_forecasts(self):
        m = WorldModel(); place = openings(torch.tensor(floor_map(narrowing(gap=3.0)))[None])
        flipped = openings(torch.tensor(floor_map(narrowing(gap=3.0)).copy())[None].flip(1))
        n, q, none = torch.rand(1, 2, 50, 6) * 10, torch.tensor([[20., 5.]]), torch.zeros(1, NUDGES, 50, 6)
        a, b, qa, qb = n, n.flip(1, 2), q, q.flip(1)
        for _ in range(30):
            a, qa, _ = m.move(a, qa, q * 0, none, place); b, qb, _ = m.move(b, qb, q * 0, none, flipped)
        self.assertLess(float((a - b.flip(1, 2)).abs().max()), 1e-3); self.assertLess(float((qa - qb.flip(1)).abs().max()), 1e-3)

    def test_summary_keeps_the_head_count_of_every_patch(self):
        f = torch.tensor(floor_map(narrowing(gap=3.0)))[None]; g = crowd(f)
        with torch.no_grad():
            z = self.m.encode(g, f)
        want = g[:, :, 0].unflatten(3, (3, 4)).sum(-1).unflatten(2, (25, 4)).sum(3)
        self.assertLess(float((self.m.count(z.movedim(2, -1)) - want).abs().max()), 1e-3)

    def test_starts_as_the_jepa_and_gradients_reach_everything(self):
        m = WorldModel(); j = Model(); torch.nn.init.normal_(j.predictor.out.weight, std=.01); m.jepa.load_state_dict(j.state_dict()); m.eval(); j.eval()
        f = torch.tensor(floor_map(narrowing(gap=3.0)))[None]; g, a = crowd(f), torch.full((1, 2, 2), 5.0)
        with torch.no_grad():
            self.assertLess(float((m(g, a, f)[1][:, :, :32] - j.rollout(j.encode(g, f), a, f, 2)).abs().max()), 1e-4)
        self.m.train(); z = self.m(torch.cat([g, crowd(f, 1)]), a.expand(2, -1, -1), f.expand(2, -1, -1))[1]; z.pow(2).sum().backward()
        for name, p in self.m.named_parameters():
            self.assertTrue(p.grad is not None and p.grad.abs().sum() > 0, name)


if __name__ == "__main__":
    unittest.main()
