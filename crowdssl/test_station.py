"""python -m unittest crowdssl.test_station   (needs PyTorch)"""
import contextlib, io, json, os, tempfile, unittest
from dataclasses import asdict
from unittest import mock
import numpy as np
import torch
from crowdsim.engine import make_config, make_layout, random_settings
from crowdsim.graph import save
from crowdsim.station import StationSimulation
from . import station_train
from .data import NEVER
from .model import CONTEXT, ROLLOUT, ssl_loss
from .station_data import BACK, CELL, FIELDS, LEAVE, LINK, coarsen, floor, from_bytes, pack, split_of, to_bytes, ways
from .station_model import StationCrush, StationModel, StationWorldModel


def made_up(seed, T=26, people=300, onset=NEVER):
    """A packed run of people standing at random places."""
    r, f = np.random.default_rng(seed), floor(1); cells = [np.sort(r.choice(len(f.at), people, replace=False)) for _ in range(T)]
    door = np.flatnonzero(ways().door); up = np.flatnonzero(f.area >= 1)
    fine = up[np.isin(floor(CELL).number[np.ravel_multi_index((f.place[up] // [1, CELL, CELL]).T, floor(CELL).shape)], door)]
    due = np.column_stack([np.arange(T), r.choice(fine, T), r.integers(0, 2, T), r.integers(1, 9, T)])
    net = r.choice([-1, 1], people * T)
    return dict(ptr=np.arange(T + 1, dtype=np.int32) * people, cell=np.concatenate(cells).astype(np.uint16), people=np.ones(people * T, np.uint8), net=net.astype(np.int8),
                mx=net.astype(np.float16), my=np.zeros(people * T, np.float16), due=due.astype(np.uint16), onset=np.int64(onset), seed=np.int64(seed))


class Floors(unittest.TestCase):
    def test_every_way_has_a_way_back_except_on_escalators(self):
        w, n = ways(), len(floor(CELL).at); i, way = np.nonzero(w.to < n); j = w.to[i, way]
        self.assertTrue((w.to[j, BACK[way]] == i).all()); np.testing.assert_allclose(w.fits[j, BACK[way]], w.fits[i, way])
        one_way = w.open[i, way] != w.open[j, BACK[way]]
        self.assertTrue(one_way.any()); self.assertTrue(w.belt[i, way][one_way].all())
        np.testing.assert_allclose(w.usual.sum(2), 1); self.assertEqual(w.usual[:, ~np.pad(w.open, ((0, 0), (0, 1)), constant_values=True)].max(), 0)

    def test_every_stair_escalator_and_lift_joins_two_layers(self):
        g, w, f = make_layout("trichy"), ways(), floor(CELL); seen = f.place[w.to[:, LINK] < len(f.at)]
        for p, r in zip(g.parts, g.floor):
            if p["kind"] in ("stair", "escalator", "lift"):
                near = (seen[:, 1] * CELL + 164 > r[0] - 4) & (seen[:, 1] * CELL + 164 < r[2] + 4) & (seen[:, 2] * CELL > r[1] - 4) & (seen[:, 2] * CELL < r[3] + 4)
                self.assertTrue(near.any(), p["name"])

    def test_walls_stay_shut(self):
        """Platforms 1 and 2/3 are apart on the ground: the way between them is over the bridge or under the tracks."""
        w, f = ways(), floor(CELL); i, way = np.nonzero(w.to < len(f.at)); flat = way != LINK
        self.assertTrue((f.place[i[flat], 0] == f.place[w.to[i, way][flat], 0]).all())
        y = f.place[:, 2] * CELL; across = (f.place[i, 0] == 0) & flat & (y[i] < 56) & (y[w.to[i, way]] >= 56)
        self.assertFalse(across.any())


class Packing(unittest.TestCase):
    def test_a_simulated_run_keeps_everyone_and_its_arrivals(self):
        cfg = make_config(random_settings(3), 3); s = StationSimulation(make_layout("trichy"), cfg); times, frames, waiting = s.run(20)
        raw = io.BytesIO(); level = np.zeros(len(times), int); level[12:] = 3
        save(raw, times, frames, level, waiting, 1.0, json.dumps(dict(config=asdict(cfg), layout="trichy", gap=3.0, minutes=1 / 3)), edges=False); raw.seek(0)
        a = pack(raw); b = coarsen(a); seen = [len(x) for x in frames[:len(times) // 5 * 5:5]]
        for r in (a, b):
            self.assertEqual(np.diff(np.append(0, r["people"].astype(int).cumsum())[r["ptr"]]).tolist(), seen)
            self.assertEqual(r["due"][:, 3].sum(), s.next_id + len(s.queue)); self.assertEqual(r["onset"], 12)
        self.assertAlmostEqual(float(a["mx"].astype(float).sum()), float(sum(x[:, 3].sum() for x in frames[::5])), delta=0.2)
        self.assertEqual(int(b["net"].sum()), int(sum(x[:, 5].sum() for x in frames[::5])))
        self.assertTrue(all(np.array_equal(x[k], y[k]) for x, y in zip(from_bytes(to_bytes([a, made_up(4)])), [a, made_up(4)]) for k in FIELDS))

    def test_windows_hold_what_was_packed(self):
        D = station_train.Runs([made_up(k) for k in range(3)], "cpu"); g, a = D.windows([2, 0], [3, 10], 5)
        self.assertEqual(g.shape, (2, 5, 12, 272, 84)); self.assertEqual(float(g[:, :, :3].sum()), 3000)
        r = D.list[0]; self.assertEqual(a[1].sum().item(), r["due"][10:15, 3].sum()); self.assertEqual(a[1, 2, int(r["due"][12, 2]), int(r["due"][12, 1])].item(), r["due"][12, 3])


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0); cls.D = station_train.Runs([made_up(k, people=6000) for k in range(2)], "cpu"); cls.m = StationWorldModel().eval()
        for p in (cls.m.nudge[4], cls.m.crowding, cls.m.jepa.predictor.out):
            torch.nn.init.normal_(p.weight, std=0.02)           # as after training: corrections are at work
        cls.g, cls.a = cls.D.windows([0], [0], CONTEXT + 2)

    def test_nobody_appears_or_vanishes(self):
        with torch.no_grad():
            z = self.m.encode(self.g[:, :CONTEXT]); _, n, q = self.m.unpack(z[:, -1]); plans = self.m.decide(z[:, -1]); gone, came = 0, 0
            before = float(n.sum() + q.sum())
            for k in range(20):
                due = self.a[:, k % CONTEXT]; n, q, out = self.m.move(n, q, due, *plans); gone += float(out.sum()); came += float(due.sum())
                self.assertGreaterEqual(float(n.min()), -1e-4); self.assertGreaterEqual(float(q.min()), -1e-4)
        self.assertGreater(gone, 0); self.assertAlmostEqual(float(n.sum() + q.sum()) + gone, before + came, delta=0.5)

    def test_openings_limit_the_flow_and_escalators_only_go_up(self):
        m, w, W = self.m, ways(), len(floor(CELL).at); none = torch.ones(1, W); n = torch.zeros(1, 2, W)
        door = int(np.flatnonzero((floor(CELL).kind == "escalator") & (w.to[:, LINK] < W) & w.open[:, LINK])[0])      # the head of the subway one
        foot = int(np.flatnonzero((floor(CELL).kind == "escalator") & (w.to[:, LINK] < W) & ~w.open[:, LINK])[0]); below = int(w.to[foot, LINK])
        ways_out = torch.zeros(1, 2, W, 6); ways_out[..., LEAVE] = 0; ways_out[..., LINK] = 1
        n[0, 0, below] = 30; n[0, 1, door] = 20; q = torch.zeros(1, 2, W)
        with torch.no_grad():
            after, _, _ = m.move(n, q, q, ways_out, torch.ones(1, 2, W), none, none)
            self.assertLessEqual(float(after[0, 0, foot]), float(w.fits[below, LINK]) + 1e-4); self.assertGreater(float(after[0, 0, foot]), 0)
            odds = m.decide(m.encode(self.g[:, :1])[:, 0])[0]
        self.assertEqual(float(odds[:, :, foot, LINK].max()), 0)

    def test_summary_keeps_the_head_count(self):
        with torch.no_grad():
            z = self.m.encode(self.g); _, n, _ = self.m.unpack(z[:, 0])
        self.assertLess(float((self.m.count(z) - station_train.people_in(self.g)).abs().max()), 1e-3)
        self.assertAlmostEqual(float(n.sum()), 6000, delta=0.1)

    def test_starts_as_the_jepa_and_gradients_reach_everything(self):
        m = StationWorldModel(); c = StationCrush(m.out_dim); torch.nn.init.normal_(m.jepa.predictor.out.weight, std=.01); m.eval()
        with torch.no_grad():
            d = self.a[:, CONTEXT - 1:-1]; h = m.jepa.encode(self.g[:, :CONTEXT])
            self.assertLess(float((m.rollout(m.encode(self.g[:, :CONTEXT]), d)[:, :, :32] - m.jepa.rollout(h, d)).abs().max()), 1e-4)
        for p in (m.nudge[4], m.crowding):
            torch.nn.init.normal_(p.weight, std=0.02)
        m.train(); z = m.encode(self.g[:, :CONTEXT]); p = m.rollout(z, d); (p.pow(2).sum() + c(torch.stack([z[:, -1], p[:, 0], p[:, 1]], 1)).pow(2).sum()).backward()
        for name, q in [*m.named_parameters(), *c.named_parameters()]:
            self.assertTrue(not q.requires_grad or q.grad is not None and q.grad.abs().sum() > 0, name)

    def test_jepa_learns_from_unlabelled_runs(self):
        m = StationModel(); torch.nn.init.normal_(m.predictor.out.weight, std=.01); g, a = self.D.windows([1], [0], CONTEXT + ROLLOUT)
        ssl_loss(m, g, a, None, per_window=32, directions=16)[0].backward()
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in [*m.encoder.parameters(), *m.predictor.parameters()]))


class Training(unittest.TestCase):
    def test_stopping_and_starting_again_gives_the_same_models_and_scores(self):
        seeds = {k: [s for s in range(100) if split_of(s) == k][:2] for k in ("train", "val", "test")}
        runs = lambda: [made_up(s, onset=90 if i else NEVER) for v in seeds.values() for i, s in enumerate(v)]
        real, calls = station_train.save, []
        def stop(what, path):
            real(what, path); calls.append(path)
            if len(calls) == 1:
                raise KeyboardInterrupt
        with tempfile.TemporaryDirectory() as d, mock.patch.object(station_train, "CHECK", 1), contextlib.redirect_stdout(io.StringIO()) as said:
            a, b = (os.path.join(d, k) for k in "ab"); args = lambda out: ["--steps", "2", "--batch", "1", "--checks", "1", "--out", out]
            station_train.main(args(a), runs())
            with mock.patch.object(station_train, "save", stop), self.assertRaises(KeyboardInterrupt):
                station_train.main(args(b), runs())
            with self.assertRaises(SystemExit):
                station_train.main([*args(os.path.join(d, "c")), "--stages", "world"], runs())      # nothing to start from
            station_train.main([*args(b), "--stages", "sup"], runs())                               # labels alone need no pre-training
            self.assertFalse(os.path.exists(os.path.join(b, "ssl-s0.pt")))
            station_train.main([*args(b), "--stages", "ssl", "tune"], runs())
            self.assertFalse(os.path.exists(os.path.join(b, "world-s0.pt")))
            station_train.main([*args(b), "--stages", "world"], runs())                             # the world model can come later
            self.assertEqual(sorted(os.listdir(a)), sorted(os.listdir(b)))
            for s in station_train.STAGES:
                p, q = (torch.load(os.path.join(k, f"{s}-s0.pt"), map_location="cpu", weights_only=True) for k in (a, b))
                self.assertTrue(all(torch.allclose(p["model"][k].float(), q["model"][k].float(), atol=1e-5) for k in p["model"]), s)
            with open(os.path.join(a, "world-s0-test.json")) as f:
                people = json.load(f)["scores"]["test"]["people"]
            self.assertTrue(all(np.isfinite(v["r2"]) for v in people.values()))
        for a, b in (("world", "tune"), ("tune", "sup"), ("world", "sup")):
            self.assertIn(f"{station_train.STAGES[a]} - {station_train.STAGES[b]}: ", said.getvalue())


if __name__ == "__main__":
    unittest.main()
