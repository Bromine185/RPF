"""python -m unittest crowdsim.test_gpu   (skipped without an NVIDIA graphics card)"""
import copy, tempfile, unittest
import numpy as np
from . import gpu
from .config import Config
from .engine import make_config, make_layout, random_settings, run_many
from .geometry import corridor, narrowing
from .sim import Simulation
from .validate import packed


def new(seed, layout="narrowing"):
    return Simulation(make_layout(layout, 2.0), make_config(random_settings(seed), seed))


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

    def test_same_arrivals_as_the_cpu(self):
        c = make_config(random_settings(13), 13); c.forces.noise = c.people.diameter_sd = 0.0
        a, b = Simulation(corridor(), c), gpu.simulate([Simulation(corridor(), c)], 25)[0]
        _, frames, waiting = a.run(25)
        self.assertEqual(([len(f) for f in frames], waiting.tolist()), ([len(f) for f in b.frames], b.waiting.tolist()))
        self.assertEqual(sorted(map(tuple, frames[-1][:, 5:])), sorted(map(tuple, b.frames[-1][:, 5:])))

    def test_a_run_does_not_depend_on_its_batch(self):
        alone, together = gpu.simulate([new(9)], 40)[0], gpu.simulate([new(2), new(9), new(4, "corridor")], 40)[1]
        self.assertTrue(np.array_equal(alone.person, together.person) and np.array_equal(alone.state, together.state))

    def test_nobody_is_lost_or_doubled(self):
        r = gpu.simulate([new(9)], 100.1)[0]
        last = r.frames[-1]
        self.assertGreater(r.left, 0); self.assertGreater(r.waiting[-1], 0)
        self.assertEqual(len(np.unique(last[:, 0])), len(last))
        self.assertLessEqual(abs(r.entered - r.left - len(last)), 15)      # the last picture is 0.1 s old

    def test_saves_the_same_kind_of_file(self):
        jobs = [(f"r{k}", make_config(random_settings(k), k), "corridor", 3.0, 0.5) for k in range(3)]
        with tempfile.TemporaryDirectory() as d:
            for name, cpu in (("gpu", False), ("cpu", True)):
                self.assertEqual({r["name"] for r in run_many(jobs, f"{d}/{name}", 2, cpu=cpu)}, {"r0", "r1", "r2"})
            a, b = np.load(f"{d}/gpu/r1.npz"), np.load(f"{d}/cpu/r1.npz")
            self.assertEqual({k: (a[k].dtype, a[k].ndim) for k in a.files}, {k: (b[k].dtype, b[k].ndim) for k in b.files})
            self.assertEqual(a["times"].tolist(), np.round(b["times"], 6).tolist()); a.close(); b.close()


if __name__ == "__main__":
    unittest.main()
