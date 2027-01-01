"""python -m unittest crowdssl.test_station   (needs PyTorch)"""
import argparse, contextlib, io, json, os, tempfile, unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock
import numpy as np
import torch
from crowdsim.engine import make_config, make_layout, random_settings
from crowdsim.graph import save
from crowdsim.station import StationSimulation
from . import cuda, station_train
from .data import NEVER
from .model import Block, CONTEXT, Norm, Predictor, ROLLOUT, ssl_loss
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

    def test_people_due_at_neighbouring_doors_are_added_up(self):
        run = made_up(0); up, n = np.flatnonzero(floor(1).area >= 1), floor(CELL).number
        big = n[np.ravel_multi_index((floor(1).place[up] // [1, CELL, CELL]).T, floor(CELL).shape)]; pair = up[big == np.bincount(big).argmax()][:2]
        run["due"] = np.array([[3, pair[0], 0, 5], [3, pair[1], 0, 7], [3, pair[1], 1, 2]], np.uint16)
        a = station_train.Runs([run], "cpu").arrivals([0], [2], 4)
        self.assertEqual(a.sum((0, 3)).tolist(), [[0, 0], [12, 2], [0, 0], [0, 0]]); self.assertEqual(float(a.max()), 12)

    def test_windows_hold_what_was_packed(self):
        D = station_train.Runs([made_up(k) for k in range(3)], "cpu"); g, a = D.grids([2, 0], [3, 10], 5), D.arrivals([2, 0], [3, 10], 5)
        self.assertEqual(g.shape, (2, 5, 12, 272, 84)); self.assertEqual(float(g[:, :, :3].sum()), 3000)
        r = D.list[0]; self.assertEqual(a[1].sum().item(), r["due"][10:15, 3].sum()); self.assertEqual(a[1, 2, int(r["due"][12, 2]), int(r["due"][12, 1])].item(), r["due"][12, 3])


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0); cls.D = station_train.Runs([made_up(k, people=6000) for k in range(2)], "cpu"); cls.m = StationWorldModel().eval()
        for p in (cls.m.nudge[4], cls.m.crowding, cls.m.jepa.predictor.out):
            torch.nn.init.normal_(p.weight, std=0.02)           # as after training: corrections are at work
        cls.g, cls.a = cls.D.grids([0], [0], CONTEXT + 2), cls.D.arrivals([0], [0], CONTEXT + 2)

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

    def test_head_counts_only_on_the_floor(self):
        m = StationModel(); z = torch.randn(2, 3, 32, *m.plan.patches); n = m.count(z); self.assertEqual(n.shape, (2, 3, 3, *m.plan.patches))
        self.assertEqual(float(n[..., m.plan.mask == 0].detach().abs().max()), 0); i = tuple(m.plan.mask.nonzero()[40])
        self.assertTrue(torch.allclose(n[1, 2][(slice(None), *i)], m.people(z[1, 2][(slice(None), *i)][None, :, None, None])[0, :, 0, 0] * 10, atol=1e-4))

    def test_head_counts_are_learned_alone_and_change_nothing_else(self):
        torch.manual_seed(0); m = StationModel(); before = {k: v.clone() for k, v in m.state_dict().items()}; D = self.D; r = D.runs["train"][:1]
        g, a = D.grids(r, [0], CONTEXT), D.arrivals(r, [0], CONTEXT + 2); want = station_train.people_in(D.grids(r, [CONTEXT], 2))
        m.eval(); wrong = lambda ahead=None: float(((m.count(m.rollout(m.encode(g), a[:, -2:])[:, 1:], ahead) - want[:, 1:]) ** 2).mean())
        with torch.no_grad():
            first = wrong()
        with mock.patch.object(station_train, "READ_STEPS", 60), mock.patch.object(station_train, "READ_RUNS", 1):
            station_train.learn_counts(m, D, 0)
        with torch.no_grad():
            self.assertLess(wrong(), 0.8 * first); self.assertLess(wrong(2), 0.8 * first); self.assertNotEqual(wrong(2), wrong())
        self.assertEqual(list(m.reads), [str(h) for h in station_train.HORIZONS])
        for k, v in before.items():
            self.assertEqual(torch.equal(v, m.state_dict()[k]), not k.startswith("people."), k)

    def test_jepa_learns_from_unlabelled_runs(self):
        m = StationModel(); torch.nn.init.normal_(m.predictor.out.weight, std=.01); g, a = self.D.grids([1], [0], CONTEXT + ROLLOUT), self.D.arrivals([1], [0], CONTEXT + ROLLOUT)
        ssl_loss(m, g, a, None, per_window=32, directions=16)[0].backward()
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in [*m.encoder.parameters(), *m.predictor.parameters()]))


    def test_rolling_forward_in_parts_is_the_same(self):
        g, a = self.D.grids([0], [0], CONTEXT), self.D.arrivals([0], [CONTEXT - 1], 20)
        with torch.no_grad(), mock.patch.object(station_train, "SEGMENT", 6):
            for m, close in ((self.m.jepa, 1e-5), (self.m, 0.05)):        # the world model spreads a queue evenly over a patch's doors at each join
                z = m.encode(g); whole, parts = m.rollout(z, a), station_train.ahead(m, z, a)
                self.assertLess(float((whole[:, -CONTEXT:] - parts).abs().max()), close)


@unittest.skipUnless(torch.cuda.is_available(), "needs an NVIDIA card")
class Cuda(unittest.TestCase):
    """Our CUDA code against the PyTorch code it stands in for: results and every gradient."""
    def same(self, a, b, close):
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            self.assertGreater(float(y.abs().max()), 0, k); self.assertLess(float((x.double() - y.double()).norm() / y.double().norm()), close, k)

    def test_physics(self):
        torch.manual_seed(0); m = StationWorldModel().cuda(); p = m.plan; W, r = len(p.area), lambda *n: torch.rand(*n, device="cuda")
        n = r(2, 2, W) * 20 * (r(2, 2, W) < .5) * p.area.clamp(max=4) / 4; queue, due = r(2, 2, W) * 4 * p.door, r(2, 2, W) * p.door          # empty, busy and packed cells
        ways = (r(2, 2, W, 6) * p.open).clamp(min=1e-6); given = n, queue, ways / ways.sum(-1, keepdim=True), r(2, 2, W) * 3, r(2, W) + .3, r(2, W) + .3
        def slow(n, queue, *plans):
            for _ in range(station_train.STEP):
                n, queue, _ = m.move(n, queue, due, *plans)
            return n, queue
        got = []
        for f in (lambda n, queue, *plans: cuda.Walk.apply(p.physics(), n, queue, due, *plans), slow):
            x = [v.clone().requires_grad_() for v in given]; out = f(*x)
            sum((o * torch.sin(torch.arange(o.numel(), device="cuda").view_as(o))).sum() for o in out).backward(); got.append([*(o.detach() for o in out), *(v.grad for v in x)])
        self.same(*got, 1e-5)

    def test_layers(self):
        for m, f, shape in ((Block(24), lambda m, x: m(x), (3, 24, 30, 21)), (Predictor(8, 40, 2, told=3), lambda m, x: m.step(x.unflatten(1, (CONTEXT, 8)).float(), x[:, :3]), (3, 32, 30, 21))):
            torch.manual_seed(0); m = m.cuda().to(memory_format=torch.channels_last); got = []
            for q in m.parameters():
                torch.nn.init.normal_(q, .1, .3)
            x0 = (torch.randn(shape, device="cuda") + .5).bfloat16().to(memory_format=torch.channels_last)
            for fast in (True, False):                          # the second in full precision
                x = (x0 if fast else x0.float()).clone(memory_format=torch.preserve_format).requires_grad_(); m.zero_grad()
                with torch.autocast("cuda", torch.bfloat16, enabled=fast), mock.patch.object(cuda.NormLayer, "apply", wraps=cuda.NormLayer.apply) as used:
                    y = f(m, x)
                self.assertEqual(used.called, fast)
                (y.float() * torch.sin(torch.arange(y.numel(), device="cuda").view_as(y))).sum().backward(); got.append([y.detach(), x.grad, *(q.grad for q in m.parameters())])
            self.same(*got, 0.03)                               # half precision keeps about 2 to 3 digits


class Large(unittest.TestCase):
    def test_size_and_that_working_layers_out_again_changes_nothing(self):
        D = station_train.Runs([made_up(k, people=3000) for k in range(2)], "cpu"); got = []
        for lean in (True, False):
            torch.manual_seed(0); m = StationModel("10m"); self.assertTrue(m.encoder.lean); m.encoder.lean = lean
            torch.nn.init.normal_(m.predictor.out.weight, std=.01)
            loss = m.count(m.rollout(m.encode(D.grids([0], [0], CONTEXT)), D.arrivals([0], [CONTEXT - 1], 2))).square().mean(); loss.backward()
            got.append([loss.detach(), *(p.grad for p in m.parameters())])
        self.assertAlmostEqual(sum(p.numel() for p in m.parameters()) / 1e6, 10, delta=0.1)
        self.assertGreater(float(got[0][1].abs().max()), 0)
        self.assertTrue(all(torch.allclose(a, b, rtol=1e-3, atol=1e-5) for a, b in zip(*got)))

    def test_half_precision_norm_matches_full(self):
        n = Norm(1, 8); torch.nn.init.normal_(n.weight); torch.nn.init.normal_(n.bias); x = torch.randn(2, 8, 9, 5).bfloat16()
        out = n(x); self.assertEqual(out.dtype, torch.bfloat16); self.assertLess(float((out.float() - n(x.float())).detach().abs().max()), 0.05)

    def test_sizes_are_saved_apart(self):
        with mock.patch.object(station_train, "Runs", side_effect=RuntimeError), mock.patch.object(station_train, "options") as o:
            for size, out in (("1m", "x"), ("10m", "x-10m")):
                a = o.return_value.parse_args.return_value = argparse.Namespace(size=size, out="x", runs=None, val_runs=None, test_runs=None)
                with self.assertRaises(RuntimeError):
                    station_train.main([], [])
                self.assertEqual(a.out, out)


class FarAhead(unittest.TestCase):
    def test_targets_match_the_run(self):
        train = [s for s in range(60) if split_of(s) == "train"][:3]
        D = station_train.Runs([made_up(s, T=120, people=20, onset=400 if i else NEVER) for i, s in enumerate(train)], "cpu"); skips, seen_yes = set(), 0
        for n in range(60):
            seen, due, skip, want, y, ok = D.labelled("train", 2, np.random.default_rng(n)); skips.add(skip)
            self.assertEqual((seen.shape[1], due.shape[1], want.shape[1], y.shape), (CONTEXT, skip + station_train.SEGMENT, station_train.SEGMENT, (2, station_train.SEGMENT)))
            self.assertLessEqual(float(y.sum(1).max()), 1); self.assertEqual(float((y * (1 - ok)).sum()), 0); seen_yes += int(y.sum())
            after = y.cumsum(1) - y; self.assertEqual(float((after * ok).sum()), 0)        # once a crush has started, nothing more is asked
        self.assertIn(0, skips); self.assertGreater(max(skips), 70); self.assertLessEqual(max(skips), 84); self.assertGreater(seen_yes, 0)

    def test_every_distance_is_scored_where_there_is_an_answer(self):
        class Still(torch.nn.Module):                                   # forecasts that nothing changes, and a fixed chance of a crush per step
            def encode(self, g): return station_train.people_in(g)
            def rollout(self, z, due): return z[:, -1:].expand(-1, due.shape[1], -1, -1, -1)
            def count(self, z, ahead): return z
        D = station_train.Runs([made_up(1, T=120, people=50)], "cpu"); odds = -4.0
        seen, people, risk = station_train.forecast(Still(), lambda z: torch.full((len(z), z.shape[1] - 2), odds), D, 0)
        self.assertEqual(list(people), list(station_train.HORIZONS)); self.assertEqual(list(risk), list(station_train.WARN))
        for h, (t, p) in people.items():
            self.assertEqual(t.tolist(), [s for s in station_train.moments(120, h) if s + h < 120]); self.assertTrue(torch.equal(p, seen[t]), h)
        stay = 1 - 1 / (1 + np.exp(-odds))
        for w, v in risk.items():
            self.assertEqual(len(v), len(station_train.moments(120, w))); self.assertAlmostEqual(v[0], 1 - stay ** w, places=5)
            self.assertGreaterEqual(v[0], risk[6][0])


class Training(unittest.TestCase):
    def test_stopping_and_starting_again_gives_the_same_models_and_scores(self):
        seeds = {k: [s for s in range(100) if split_of(s) == k][:2] for k in ("train", "val", "test")}
        runs = lambda: [made_up(s, onset=90 if i else NEVER) for v in seeds.values() for i, s in enumerate(v)]
        real, calls = station_train.save, []
        def stop(what, path):
            real(what, path); calls.append(path)
            if len(calls) == 1:
                raise KeyboardInterrupt
        with tempfile.TemporaryDirectory() as d, mock.patch.object(station_train, "CHECK", 1), mock.patch.object(station_train, "READ_STEPS", 3), contextlib.redirect_stdout(io.StringIO()) as said:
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
            # Scoring later, or on fewer runs, leaves the full scores alone and uses the same numbers for the runs it does score.
            c = os.path.join(d, "quick"); read = lambda end: Path(a, "tune-s0-test" + end).read_text(); full = read(".json"); quick = ["--test-runs", "1", "--stages", "ssl", "tune"]
            station_train.main([*args(c), *quick, "--no-score"], runs()); self.assertEqual(sorted(os.listdir(c)), ["ssl-s0.pt", "tune-s0.pt"])
            for k in (a, c):
                station_train.main([*args(k), *quick], runs())
            self.assertEqual(sorted(os.listdir(c)), ["ssl-s0.pt", "tune-s0-test-2val-1test.json", "tune-s0.pt"])
            self.assertEqual(read(".json"), full)
            few, every = (json.loads(read(k))["scores"]["test"] for k in ("-2val-1test.json", ".json"))
            self.assertEqual(few["people"]["60"]["run_error"], every["people"]["60"]["run_error"][:1]); self.assertEqual(few["crush_scores"]["60"], every["crush_scores"]["60"][:1])
            with self.assertRaises(SystemExit):
                station_train.main([*args(c), "--test-runs", "0"], runs())
        for a, b in (("world", "tune"), ("tune", "sup"), ("world", "sup")):
            self.assertIn(f"{station_train.STAGES[a]} - {station_train.STAGES[b]}, with", said.getvalue())


if __name__ == "__main__":
    unittest.main()
