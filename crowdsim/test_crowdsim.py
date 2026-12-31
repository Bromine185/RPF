"""python3 -m unittest crowdsim.test_crowdsim"""
import unittest
import numpy as np
from .config import Config, Labels
from .geometry import corridor, narrowing
from .graph import to_graph
from .labels import label, local_density
from .release import schedule
from .labels import part_flow, part_window
from .sim import Simulation
from .station import StationSimulation, to_latlon, trichy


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

    def test_station_parts_join_up(self):
        g = trichy(); n = len(g.parts)
        self.assertEqual((g.next_part >= 0).sum(), n * n - n)       # every part reaches every other
        r = g.floor
        for i in range(n):                                          # no two parts overlap
            for j in range(i):
                w = np.minimum(r[i, 2:], r[j, 2:]) - np.maximum(r[i, :2], r[j, :2])
                self.assertFalse((w > 1e-6).all(), (g.parts[i]["name"], g.parts[j]["name"]))
        lat, lon = to_latlon(436.7, 80.0)
        self.assertAlmostEqual(lat, 10.7943, delta=0.0005); self.assertAlmostEqual(lon, 78.6864, delta=0.0005)

    def test_station_walker_crosses_the_bridge(self):
        c = Config(); c.forces.noise = 0
        g = trichy(); s = StationSimulation(g, c); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        s.add(np.array([[470.0, 70]]), np.zeros((1, 2)), [1.0], [1.3], [0], [1])
        s.goal, s.goal_part, s.part = np.array([[388.0, 164.4]]), np.array([ix["P8 west"]]), np.array([ix["P2/3 east"]])
        seen = []
        for _ in range(30000):
            s.step()
            if not len(s.pos): break
            if not seen or seen[-1] != s.part[0]: seen.append(int(s.part[0]))
        self.assertEqual([g.parts[i]["name"] for i in seen],
                         ["P2/3 east", "P2/3 east stairs", "Bridge", "P8 landing", "P8 west stairs", "P8 west"])
        self.assertEqual(len(s.exits), 1)

    def test_station_people_stay_on_the_floor(self):
        c = Config(); c.left.trickle_groups_per_min = c.right.trickle_groups_per_min = 150; c.left.bursts_per_min = 0
        g = trichy(); s = StationSimulation(g, c, seed=3); _, fr, _ = s.run(60)
        p = np.concatenate(fr)[:, 1:3]; r = g.floor
        d = np.maximum(np.maximum(r[:, :2] - p[:, None], p[:, None] - r[:, 2:]), 0)
        self.assertLess(np.linalg.norm(d, axis=2).min(1).max(), 0.3)

    def test_part_flow_matches_corridor_flow(self):
        from .labels import gross_flow
        c = Config(); s = Simulation(corridor(), c); _, fr, _ = s.run(90)
        part = dict(axis=0, rect=(0.0, 0.0, 100.0, 12.0))
        self.assertAlmostEqual(part_flow(part_window(fr, 89, 60), part, 30.0, 60), gross_flow(fr, 89, 60, 30.0, 12.0, 60))

    def test_station_jam_on_stairs_is_a_crush(self):
        g = trichy(); f = crowd(6.8, 440, 448, width=5.5); f[:, 2] += 65.85
        lev, _ = label(np.arange(120.0), [f] * 120, g, Labels())
        self.assertEqual(lev.max(), 3)

    def test_graph(self):
        f = crowd(1, 0, 10); n, e, a = to_graph(f, 1.01)
        self.assertEqual(n.shape, (len(f), 6)); self.assertEqual(e.shape[1], len(a))
        self.assertLessEqual(a[:, 0].max(), 1.01)


if __name__ == "__main__":
    unittest.main()
