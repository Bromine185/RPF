"""python3 -m unittest crowdsim.test_crowdsim"""
import unittest
import numpy as np
from .config import Config, Labels
from .geometry import corridor, narrowing
from .graph import to_graph
from .labels import label, local_density
from .release import schedule
from .sim import Simulation


def crowd(density, x0, x1, width=12.0, start=0):
    s = 1 / np.sqrt(density)
    x, y = np.meshgrid(np.arange(x0 + s / 2, x1, s), np.arange(s / 2, width, s), indexing="ij")
    n = x.size; f = np.zeros((n, 8)); f[:, 0] = start + np.arange(n)
    f[:, 1], f[:, 2], f[:, 5], f[:, 7] = x.ravel(), y.ravel(), 1, 1
    return f


class T(unittest.TestCase):
    def test_density_and_wall_correction(self):
        f = crowd(6, 40, 60)
        r = local_density(f[:, 1:3], corridor())
        inner = (f[:, 1] > 43) & (f[:, 1] < 57)
        self.assertLess(np.abs(r[inner] / 6 - 1).mean(), 0.05)

    def test_stuck_dense_crowd_is_a_crush(self):
        fr = [crowd(6.8, 40, 50)] * 120
        lev, _ = label(np.arange(120.0), fr, corridor(), Labels())
        self.assertEqual(lev.max(), 3)

    def test_flowing_dense_crowd_is_not(self):
        base, fr = crowd(6.8, 0, 100), []
        for k in range(120):
            f = base.copy(); f[:, 1] = base[:, 1] + k * 0.4
            m = np.floor(f[:, 1] / 100); f[:, 0] += m * 1e6; f[:, 1] %= 100; fr.append(f)
        lev, _ = label(np.arange(120.0), fr, corridor(), Labels())
        self.assertLess(lev.max(), 3)

    def test_brief_crowding_is_not(self):
        fr = [crowd(1, 0, 100)] * 80 + [crowd(6.8, 40, 50)] * 20 + [crowd(1, 0, 100)] * 80
        lev, _ = label(np.arange(180.0), fr, corridor(), Labels())
        self.assertLess(lev.max(), 3)

    def test_lone_walker_keeps_speed(self):
        c = Config(); c.forces.noise = 0
        s = Simulation(corridor(), c)
        s.add(np.array([[1.0, 6]]), np.array([[1.3, 0]]), [1.0], [1.3], [0], [1])
        for _ in range(round(10 / c.dt)): s.step()
        self.assertAlmostEqual(s.pos[0, 0], 14.0, delta=0.05)

    def test_group_sizes(self):
        q = schedule(Config(), corridor(), 3600, np.random.default_rng(0))
        size = np.array([v for v in {g: n for g, n in q[:, 4:6]}.values()])
        self.assertEqual((size.min(), size.max() <= 14), (1, True))
        self.assertAlmostEqual(size.mean(), 2.0, delta=0.1)

    def test_nobody_leaves_the_floor(self):
        c = Config(); c.left.trickle_groups_per_min = c.right.trickle_groups_per_min = 100
        g = narrowing(30, 6, 1.5)
        s = Simulation(g, c); _, fr, _ = s.run(40)
        p = np.concatenate(fr)[:, 1:3]
        inside = np.zeros(len(p), bool)
        for x0, y0, x1, y1 in g.floor:
            inside |= (p[:, 0] >= x0 - .3) & (p[:, 0] <= x1 + .3) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
        self.assertTrue(inside.all())

    def test_two_way_crowds_do_not_lock_up(self):
        from .validate import two_way_gap
        flow, pause, share = two_way_gap(Config(), 3.0, start=5, stop=15)
        self.assertLess(pause, 5); self.assertGreater(share, 0.2); self.assertGreater(flow, 0.3)

    def test_graph(self):
        f = crowd(1, 0, 10); n, e, a = to_graph(f, 1.01)
        self.assertEqual(n.shape, (len(f), 6)); self.assertEqual(e.shape[1], len(a))
        self.assertLessEqual(a[:, 0].max(), 1.01)


if __name__ == "__main__":
    unittest.main()
