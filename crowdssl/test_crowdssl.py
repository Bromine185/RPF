"""python -m unittest crowdssl.test_crowdssl   (needs PyTorch)"""
import unittest
import numpy as np
import torch
from crowdsim.engine import make_config, random_settings, layout_of
from crowdsim.graph import to_graph
from crowdsim.sim import Simulation
from dataclasses import asdict
from crowdsim.geometry import corridor, narrowing
from .data import NEVER, arrivals, build, floor_map, grids, patch_counts
from .evaluate import average_precision, crush_truth, score_crush
from .model import CONTEXT, ROLLOUT, CrushHead, Model, sigreg, ssl_loss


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
        ssl_loss(m, g, torch.rand(3, CONTEXT + ROLLOUT, 2), torch.rand(3, 100, 12), directions=64)[0].backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name); self.assertTrue(p.grad.abs().sum() > 0, name)

    def test_arrivals_change_the_forecast_at_the_right_end(self):
        m = Model().eval(); torch.nn.init.normal_(m.predictor.out.weight)
        z = torch.randn(1, CONTEXT, 32, 25, 3)
        with torch.no_grad():
            m.predictor.blocks = torch.nn.ModuleList()    # local only, to see where arrivals enter
            f = torch.ones(1, 100, 12)
            d = (m.rollout(z, torch.tensor([[[0., 40.]]]), f, 1) - m.rollout(z, torch.zeros(1, 1, 2), f, 1)).abs().sum((0, 1, 2, 4))
        self.assertGreater(d[-1], 0); self.assertEqual(d[:-1].sum(), 0)

    def test_floor_map_shows_the_gap(self):
        self.assertEqual(floor_map(corridor()).sum(), 1200)
        f = floor_map(narrowing(gap=2.5))
        self.assertAlmostEqual(float(f[50].sum()), 2.5, places=5); self.assertEqual(f[[49, 51]].min(), 1)

    def test_gap_width_changes_the_forecast(self):
        m = Model().eval(); torch.nn.init.normal_(m.predictor.out.weight); z = torch.randn(1, CONTEXT, 32, 25, 3)
        a, b = (torch.tensor(floor_map(narrowing(gap=g)))[None] for g in (2.0, 6.0))
        with torch.no_grad():
            self.assertGreater((m.rollout(z, torch.zeros(1, 2, 2), a, 2) - m.rollout(z, torch.zeros(1, 2, 2), b, 2)).abs().max(), 1e-4)

    def test_crush_questions_are_only_asked_when_they_have_an_answer(self):
        y, ok = crush_truth(np.array([200, NEVER]), np.arange(72), 72)      # frames are 5 s apart, runs 360 s long
        yes = np.flatnonzero(y[0, :, 1]) * 5
        self.assertEqual((yes[0], yes[-1]), (140, 195))
        self.assertFalse(ok[0, 40:].any())                                  # the crush has already started
        self.assertEqual(np.flatnonzero(ok[1, :, 1])[-1] * 5, 270)          # 270 + 60 + 30 = 360
        self.assertFalse(y[1].any())

    def test_scores_reward_only_real_warnings(self):
        t = np.array([True, False, False, False])
        self.assertEqual(average_precision(np.zeros(4), t), 0.25); self.assertEqual(average_precision(t * 1.0, t), 1)
        onset, fr = np.array([200, NEVER]), np.arange(6, 60)
        p = np.zeros((2, 54)); p[0, (160 // 5) - 6] = 1                     # one alarm, 40 s ahead
        s = score_crush(p, onset, fr, 72, 0.5)
        self.assertEqual((s["crushes"], s["caught"], s["false_alarms"], s["quiet_runs_alarmed"]), (1, 1, 0, 0))
        p[:] = 0; p[0, (185 // 5) - 6] = 1; p[1, 3] = 1                     # too late, and a false alarm
        s = score_crush(p, onset, fr, 72, 0.5)
        self.assertEqual((s["caught"], s["quiet_runs_alarmed"]), (0, 1))

    def test_crush_head_listens_to_the_worst_patch(self):
        h = CrushHead().eval(); z = torch.zeros(1, 3, 32, 25, 3); f = torch.ones(1, 100, 12)
        with torch.no_grad():
            one = z.clone(); one[..., 12, 1] = 3 * torch.randn(1, 3, 32)
            self.assertGreater((h(one, f) - h(z, f)).abs().max(), 1e-4)

    def test_packed_runs_match_the_saved_ones(self):
        import json, os, tempfile
        from unittest import mock
        from crowdsim.dataset import generate
        with tempfile.TemporaryDirectory() as d, mock.patch("crowdsim.dataset.low_battery", return_value=False):
            rows = generate(d, 2, 0.5, 2); g, info = build(d, os.path.join(d, "packed"), 2)
            self.assertEqual(list(info["name"]), [r["name"] for r in rows]); self.assertEqual(g.shape, (2, 6, 4, 100, 12))
            for k, r in enumerate(rows):
                q = np.load(os.path.join(d, r["name"] + ".npz"))
                self.assertEqual(g[k, 2, 0].sum(), np.diff(q["node_ptr"])[10])
                self.assertEqual(info["arrive"][k].sum(), arrivals(json.loads(str(q["meta"])), 30).sum())
                self.assertTrue(info["split"][k] == r["split"] and info["onset"][k] == NEVER)
                q.close()
            del g                                             # Windows cannot rewrite a file that is still open
            generate(d, 3, 0.5, 2); self.assertEqual(len(build(d, os.path.join(d, "packed"), 2)[0]), 3)


if __name__ == "__main__":
    unittest.main()
