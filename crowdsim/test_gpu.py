"""python -m unittest crowdsim.test_gpu   (skipped without an NVIDIA graphics card)"""
import copy, tempfile, unittest
import numpy as np
from . import gpu
from .config import Config
from .engine import PRESETS, make_config, new_run, random_settings, run_many
from .geometry import corridor, narrowing
from .sim import Simulation
from .station import StationSimulation, trichy
from .validate import packed


def new(seed, layout="narrowing"):
    return new_run(make_config(random_settings(seed), seed), layout, 2.0)


@unittest.skipUnless(gpu.available(), "no NVIDIA graphics card")
class T(unittest.TestCase):
    def test_moves_people_exactly_as_the_cpu_does(self):
        for geom, density, region in ((narrowing(40, 12, 3.0, .4, at=20), 4, (4, 36)), (corridor(30, 12), 7, (5, 25)), (corridor(16, 4, periodic=True), 5, None)):
            c = Config(); c.forces.noise = 0.0
            s = packed(geom, c, density, 0.5, 1, region)
            twin = copy.deepcopy(s)
            last = gpu.simulate([s], 0.22, scheduled=False, every=0.2)[0].frames[-1]
            for _ in range(20):
                twin.step()
            here = twin.frame(); d = here[np.argsort(here[:, 0])][:, 1:3] - last[:, 1:3]
            if geom.periodic:
                d[:, 0] -= geom.length * np.round(d[:, 0] / geom.length)
            self.assertLess(np.abs(d).max(), 1e-3)

    def test_moves_people_in_the_station_exactly_as_the_cpu_does(self):
        c = make_config(PRESETS["rush"], 0); c.forces.noise = 0.0
        a, s = StationSimulation(trichy(), c), StationSimulation(trichy(), c)
        a.queue = a._schedule(240)
        while a.t < 45:
            a.step()
        a._keep(np.argsort(a.gid, kind="stable"))
        s.place(a.pos, a.vel, a.dir, a.v0, a.gid, a.gsize, a.part, a.goal, a.goal_part, a.way, a.off); s.r = a.r.copy()
        self.assertTrue({"stair", "escalator", "platform"} <= set(s.g.kind[s.part]))
        twin = copy.deepcopy(s)
        last = gpu.simulate([s], 1.31, scheduled=False, every=0.1)[0].frames[-1]       # long enough to choose new ways
        for _ in range(130):
            twin.step()
        here = twin.frame(); here = here[np.argsort(here[:, 0])]
        self.assertEqual(here[:, [0, 5, 6, 7, 8]].tolist(), last[:, [0, 5, 6, 7, 8]].tolist())
        self.assertLess(np.abs(here[:, 1:3] - last[:, 1:3]).max(), 1e-3)

    def test_station_escalators_and_lifts_work_as_on_the_cpu(self):
        c = Config(); c.forces.noise = 0.0
        g, goal = trichy(), (480, 158)
        for start, spot, way in (("escalator", (403.5, 91), 2), ("lift", (427.8, 95), 1)):
            pos = np.array([(spot[0] + .42 * i, spot[1] + .42 * j) for i in range(6) for j in range(5)]); n = len(pos)
            s = StationSimulation(g, c); goals = np.tile(np.array(goal, float), (n, 1))
            s.place(pos, np.zeros((n, 2)), np.ones(n), np.full(n, 1.3), np.arange(n), 1, g.locate(pos), goals, g.locate(goals), way)
            twin = copy.deepcopy(s)
            frames = gpu.simulate([s], 45, scheduled=False)[0].frames
            up = [[(f[:, 8] == v).sum() for v in (1, 2, 3)] for f in frames]
            for k in range(4401):
                if k % 400 == 0:                # the crowd is chaotic, so compare how many are where, not who
                    there = [(twin.frame()[:, 8] == v).sum() for v in (1, 2, 3)]
                    self.assertLessEqual(np.abs(np.subtract(there, up[k // 100])).max(), 2, (start, k, there, up[k // 100]))
                twin.step()
            self.assertGreater(max(u[2] for u in up), 3)

    def test_same_arrivals_as_the_cpu(self):
        c = make_config(random_settings(13), 13); c.forces.noise = c.people.diameter_sd = 0.0
        a, b = Simulation(corridor(), c), gpu.simulate([Simulation(corridor(), c)], 25)[0]
        _, frames, waiting = a.run(25)
        self.assertEqual(([len(f) for f in frames], waiting.tolist()), ([len(f) for f in b.frames], b.waiting.tolist()))
        self.assertEqual(sorted(map(tuple, frames[-1][:, 5:])), sorted(map(tuple, b.frames[-1][:, 5:])))

    def test_a_run_does_not_depend_on_its_batch(self):
        alone, together = gpu.simulate([new(9)], 40)[0], gpu.simulate([new(2), new(9), new(4, "corridor")], 40)[1]
        self.assertTrue(np.array_equal(alone.person, together.person) and np.array_equal(alone.state, together.state))
        alone, together = gpu.simulate([new(9, "trichy")], 60)[0], gpu.simulate([new(k, "trichy") for k in (2, 9, 4)], 60)[1]
        self.assertTrue(np.array_equal(alone.person, together.person) and np.array_equal(alone.state, together.state))

    def test_nobody_is_lost_or_doubled(self):
        for layout, wait in (("narrowing", True), ("trichy", False)):
            r = gpu.simulate([new(9, layout)], 100.1)[0]
            last = r.frames[-1]
            self.assertGreater(r.left, 0); self.assertTrue(r.waiting[-1] > 0 or not wait)
            self.assertEqual(len(np.unique(last[:, 0])), len(last))
            self.assertLessEqual(abs(r.entered - r.left - len(last)), 15)      # the last picture is 0.1 s old

    def test_saves_the_same_kind_of_file(self):
        for layout in ("corridor", "trichy"):
            jobs = [(f"r{k}", make_config(random_settings(k), k), layout, 3.0, 0.5) for k in range(3)]
            with tempfile.TemporaryDirectory() as d:
                for name, cpu in (("gpu", False), ("cpu", True)):
                    self.assertEqual({r["name"] for r in run_many(jobs, f"{d}/{name}", 2, cpu=cpu)}, {"r0", "r1", "r2"})
                a, b = np.load(f"{d}/gpu/r1.npz"), np.load(f"{d}/cpu/r1.npz")
                self.assertEqual({k: (a[k].dtype, a[k].ndim) for k in a.files}, {k: (b[k].dtype, b[k].ndim) for k in b.files})
                self.assertEqual(a["times"].tolist(), np.round(b["times"], 6).tolist()); a.close(); b.close()


if __name__ == "__main__":
    unittest.main()
