"""python3 -m unittest crowdsim.test_crowdsim"""
import unittest
import numpy as np
from .config import Config, Labels
from .geometry import corridor, narrowing
from .graph import to_graph
from .labels import label, local_density
from .release import schedule
from .labels import part_window, patch_flow
from .sim import Simulation
from . import trichy as measured
from .station import RIDE, STEP_FREE, WALK, StationSimulation, station_schedule, to_latlon, trichy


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

    def test_compiled_forces_match_numpy(self):
        from unittest import mock
        from . import fast, sim
        from .validate import packed
        if fast._kernel is None:
            self.skipTest("no C compiler")
        for g in (narrowing(), corridor(30, 4, periodic=True)):
            for follow, lam, heading in ((False, 1.0, False), (True, 0.3, False), (False, 1.0, True)):
                c = Config(); c.forces.noise = 0; c.forces.follow_oncoming = follow; c.forces.anisotropy = lam
                s = packed(g, c, 8.0, 0.5); s.by_heading = heading
                for _ in range(100): s.step()
                a, over = s.acceleration(), s.max_overlap
                with mock.patch.object(sim, "pair_forces", lambda *_: None):
                    b = s.acceleration()
                self.assertGreater(over, 0); self.assertAlmostEqual(over, s.max_overlap, places=12)
                self.assertLess(np.abs(a - b).max(), 1e-8 * np.abs(b).max())

    def test_dataset_resumes_and_rebuilds_links(self):
        import os, tempfile
        from unittest import mock
        from .dataset import generate, scenario
        from .graph import load
        with tempfile.TemporaryDirectory() as d, mock.patch("crowdsim.dataset.low_battery", return_value=False):
            generate(d, 1, 0.5, 1); f = os.path.join(d, "run-100000.npz"); t = os.path.getmtime(f)
            rows = generate(d, 2, 0.5, 1)
            self.assertEqual((len(rows), os.path.getmtime(f)), (2, t))
            n, e, a = load(f, 29); n2, e2, a2 = to_graph(np.column_stack([n[:, 0] * 0, n[:, :4], n[:, 5], n[:, 0] * 0, n[:, 4]]))
            self.assertGreater(e.shape[1], 0); self.assertTrue((e == e2).all() and (a == a2).all())
        self.assertEqual({scenario(k)[3] for k in range(200)}, {"train", "val", "test", "test-new-gap"})

    def test_station_parts_join_up(self):
        g = trichy(); r, n = g.floor, len(g.parts)
        for i in range(n):                                          # no two parts on one level overlap
            for j in range(i):
                w = np.minimum(r[i, 2:], r[j, 2:]) - np.maximum(r[i, :2], r[j, :2])
                self.assertFalse((w > 1e-6).all() and g.levels[i] & g.levels[j], (g.parts[i]["name"], g.parts[j]["name"]))
        places = np.flatnonzero(np.isin(g.kind, ("platform", "hall"))); mid = (r[:, :2] + r[:, 2:]) / 2
        for way in (WALK, STEP_FREE, RIDE):                         # everyone can get everywhere
            for a in places:
                for b in places:
                    self.assertTrue(np.isfinite(g.best(mid[a], a, mid[b], b, way)[2]), (g.parts[a]["name"], g.parts[b]["name"], way))
        lat, lon = to_latlon(436.7, 80.0)
        self.assertAlmostEqual(lat, 10.7943, delta=0.0005); self.assertAlmostEqual(lon, 78.6864, delta=0.0005)

    def test_station_matches_the_measurements(self):
        g = trichy(); kinds = list(g.kind)
        self.assertEqual((kinds.count("lift"), kinds.count("escalator"), kinds.count("deck"), kinds.count("subway")), (6, 7, 1, 1))
        self.assertEqual({p["name"] for p in g.parts if p["name"].endswith("subway stairs")},
                         {f"{p} subway stairs" for p in ("P1", "P2/3", "P4/5", "P6/7")})             # not P8
        self.assertEqual({f["name"] for f in g.faces}, {"1", "1A", "2", "3", "4", "5", "6", "7", "8"})
        for place, stretches in measured.PLATFORMS.items():                # cutting round the stairs keeps the outline
            r = np.array([p["rect"] for p in g.parts if p["name"].startswith(place + ",")])
            self.assertEqual((r[:, 0].min(), r[:, 2].max()), (stretches[0][0], stretches[-1][1]))

    def test_station_platforms_are_open_on_both_sides(self):
        # Beside every escalator, lift and flight of stairs, except the P1 subway stairs along the building.
        g = trichy(); ground = g.floor[g.kind == "platform"]
        for p in g.parts:
            place = p["name"].split()[0]
            if p["kind"] in ("stair", "escalator", "lift") and place != "Main" and p["name"] != "P1 subway stairs":
                x0, y0, x1, y1 = p["rect"]; at = ground[(ground[:, 0] < (x0 + x1) / 2) & (ground[:, 2] > (x0 + x1) / 2)]
                own = [s for a, b, *s in measured.PLATFORMS[place] if a <= (x0 + x1) / 2 <= b][0]
                at = at[(at[:, 1] >= own[0] - 1e-6) & (at[:, 3] <= own[1] + 1e-6)]
                self.assertEqual(((at[:, 3] <= y0 + 1e-6).sum(), (at[:, 1] >= y1 - 1e-6).sum()), (1, 1), p["name"])

    def walk(self, start, goal, way):
        """Names of the parts one person passes through, platforms shortened to their number."""
        c = Config(); c.forces.noise = 0
        g = trichy(); s = StationSimulation(g, c); part, end = g.locate(np.array([start, goal], float))
        s.place(np.array([start], float), np.zeros((1, 2)), [1.0], [1.3], [0], [1], [part], np.array([goal], float), [end], way)
        seen = []
        for _ in range(60000):
            s.step()
            if not len(s.pos): break
            name = g.parts[s.part[0]]["name"].split(",")[0]
            if not seen or seen[-1] != name: seen.append(name)
        self.assertEqual(len(s.exits), 1, seen)
        return seen

    def test_station_routes(self):
        # Along a platform nobody climbs the bridge; the subway serves the west end; lifts are step-free.
        self.assertEqual(self.walk((470, 157), (391, 165.5), WALK), ["P8"])
        self.assertEqual(self.walk((300, 93), (328, 42.6), WALK), ["P4/5", "P4/5 subway stairs", "Subway", "P1 subway stairs", "P1"])
        self.assertEqual(self.walk((470, 70), (470, 157), WALK), ["P2/3", "P2/3 stairs", "Bridge", "P8 stairs", "P8"])
        self.assertEqual(self.walk((395, 93), (470, 157), RIDE), ["P4/5", "P4/5 escalator", "P4/5 landing", "Bridge", "P8 stairs", "P8"])
        self.assertEqual(self.walk((328, 43), (355, 70), RIDE), ["P1", "P1 subway stairs", "Subway", "P2/3 subway escalator", "P2/3"])
        self.assertEqual(self.walk((470, 70), (470, 157), STEP_FREE), ["P2/3", "P2/3 lift", "P2/3 landing", "Bridge", "P8 lift", "P8"])

    def test_station_people_stay_on_the_floor(self):
        c = Config(); c.left.trickle_groups_per_min = c.right.trickle_groups_per_min = 150; c.left.bursts_per_min = 0
        g = trichy(); s = StationSimulation(g, c, seed=3); _, fr, _ = s.run(60)
        a = np.concatenate(fr); r = g.floor[g.locate(a[:, 1:3], a[:, 8].astype(int))]
        self.assertLess(np.maximum(r[:, :2] - a[:, 1:3], a[:, 1:3] - r[:, 2:]).max(), 0.05)

    def test_station_levels_are_kept_apart(self):
        # Two people at one spot, one on the bridge and one on the platform below, do not meet.
        g = trichy(); s = StationSimulation(g, Config()); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        spot = np.array([[436.7, 73.0]] * 2); below = g.locate(spot[:1])[0]
        s.place(spot, np.zeros((2, 2)), [1, 1], [1.3, 1.3], [0, 1], 1, [ix["Bridge"], below], spot + [0, 30], [ix["Bridge"], ix["Bridge"]])
        self.assertEqual(len(s._neighbours()), 0)
        f = s.frame(); self.assertEqual(to_graph(f)[1].shape[1], 0)
        self.assertLess(local_density(f[:, 1:3], g, levels=f[:, 8].astype(int)).max(), 0.6)
        self.assertEqual(list(g.locate(spot, f[:, 8].astype(int))), [ix["Bridge"], below])

    def test_station_lift_and_escalator_rules(self):
        g = trichy()
        for t in np.arange(0, 120, 0.5):                            # never both doors of one lift at once
            self.assertFalse((g.lift_doors(t) > 0).all(1).any())
        for i in np.flatnonzero(g.kind == "escalator"):             # up only: subway to ground, or ground to bridge
            into, out = ([g.steps[k] for k in x[i]] for x in (g.into, g.out))
            self.assertEqual((len(into), len(out)), (1, 1))
            self.assertIn((g.levels[into[0][1]], g.levels[out[0][2]]), ((1, 2), (4, 1)))
        s = StationSimulation(g, Config()); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        n = 30; pos = np.column_stack([428 + np.arange(n) % 10 * 0.5, 72.2 + np.arange(n) // 10 * 0.6])
        s.place(pos, np.zeros((n, 2)), np.ones(n), np.full(n, 1.3), np.arange(n), 1, g.locate(pos), np.tile([436.7, 100.0], (n, 1)),
                np.full(n, ix["Bridge"]), STEP_FREE)
        most = 0
        for _ in range(16000):                                      # two round trips
            s.step(); most = max(most, (s.part == ix["P2/3 lift"]).sum())
        self.assertGreater(most, 5); self.assertLessEqual(most, 14); self.assertGreater(len(s.exits), 5)

    def test_station_escalator_keeps_moving_under_a_crowd(self):
        g = trichy(); s = StationSimulation(g, Config()); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        pos = crowd(4, 397, 406.8, width=9)[:, 1:3] + [0, 65]; n = len(pos)
        s.place(pos, np.zeros((n, 2)), np.ones(n), np.full(n, 1.3), np.arange(n), 1, g.locate(pos),
                np.tile([436.7, 100.0], (n, 1)), np.full(n, ix["Bridge"]), RIDE)
        got_off, closest = set(), 9.0
        for k in range(9000):
            s.step(); x = np.sort(s.pos[s.part == ix["P2/3 escalator"], 0])
            closest = min(closest, np.diff(x).min(initial=9.0))
            got_off.update(s.id[s.part == ix["P2/3 landing"]].tolist())
        self.assertGreater(closest, 0.3)                            # never two on one step
        self.assertGreater(len(got_off), 30)                        # riders arrive for about 50 s, at 40 to 60 a minute

    def test_one_train_is_one_train(self):
        from .engine import PRESETS, make_config, random_settings
        c, g = make_config(PRESETS["one-train"]), trichy()
        for q, off in ((station_schedule(c, g, 480, np.random.default_rng(0)), 1), (schedule(c, corridor(), 480, np.random.default_rng(0)), 1)):
            t = q[q[:, 1] == off, 0]
            self.assertGreater((t < 125).sum(), 700)                    # about 1,000 people, all off by two minutes
            self.assertLess((t > 125).sum(), 400)                       # then only the trickle
        self.assertNotIn("trains", random_settings(0)["left"])          # so old random scenarios stay the same

    def test_station_two_streams_share_narrow_stairs(self):
        # 2 m wide, 100 people each way. They used to lock up; keeping left, they pass in about 110 s.
        g = trichy(); s = StationSimulation(g, Config()); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        up, down = crowd(3, 0, 45, width=2.0)[:, 1:3][:, ::-1] + [331.65, 42.4], crowd(3, 345.4, 375, width=8)[:, 1:3] + [0, 42.6]
        up, down = up[np.argsort(up[:, 1])][:100], down[np.argsort(down[:, 0])][:100]
        rising = np.arange(200) < 100
        s.place(np.vstack([up, down]), np.zeros((200, 2)), np.ones(200), np.full(200, 1.3), np.arange(200), 1,
                np.where(rising, ix["Subway"], ix["P1, 345 to 397 m"]), np.where(rising[:, None], [[385.0, 47.0]], [[333.0, 115.0]]),
                np.where(rising, ix["P1, 345 to 397 m"], ix["Subway"]))
        for k in range(13000):
            s.step()
            if k == 3000:                                                # on the way up, left is towards the building
                on = s.part == ix["P1 subway stairs"]; up_y, down_y = (s.pos[on & (s.goal[:, 0] == x), 1].mean() for x in (385.0, 333.0))
                self.assertLess(up_y, down_y - 0.5)
        there = ~np.isin(np.arange(200), s.id) | np.isin(np.arange(200), s.id[s.part == s.goal_part])
        self.assertGreater(there.mean(), 0.97)

    def test_station_people_turning_back_at_the_top_of_stairs_pass_each_other(self):
        # Between Gate 1 and the subway everyone turns round the head of the platform 1 stairs, 100 people each way.
        # When both cut the corner they met head-on and about 55 of 200 were through after 3 minutes; now 130 or more.
        g = trichy(); s = StationSimulation(g, Config()); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        up, down = crowd(3, 0, 45, width=2.0)[:, 1:3][:, ::-1] + [331.65, 42.4], crowd(3, 305, 334, width=5)[:, 1:3] + [0, 45.3]
        up, down = up[np.argsort(up[:, 1])][:100], down[np.argsort(-down[:, 0])][:100]
        rising = np.arange(200) < 100
        s.place(np.vstack([up, down]), np.zeros((200, 2)), np.ones(200), np.full(200, 1.3), np.arange(200), 1,
                np.where(rising, ix["Subway"], ix["P1, 266 to 334.5 m"]), np.where(rising[:, None], [[328.0, 43.0]], [[333.0, 115.0]]),
                np.where(rising, ix["P1, 266 to 334.5 m"], ix["Subway"]))
        for _ in range(18000):
            s.step()
        there = ~np.isin(np.arange(200), s.id) | np.isin(np.arange(200), s.id[s.part == s.goal_part])
        self.assertGreater(there.sum(), 100)

    def test_station_stairs_are_slower_going_up(self):
        g = trichy(); ix = {p["name"]: i for i, p in enumerate(g.parts)}; c = Config(); c.forces.noise = 0
        ends = [("P2/3 stairs", [450.0, 69.4], [430.0, 68.0], "P2/3 landing", 0.455), ("P2/3 stairs", [443.0, 69.4], [470.0, 69.0], "P2/3, 454.4 to 529 m", 0.50),
                ("P1 subway stairs", [337.0, 43.5], [370.0, 45.0], "P1, 345 to 397 m", 0.455), ("P1 subway stairs", [342.0, 43.5], [333.0, 70.0], "Subway", 0.50)]
        for on, start, goal, end, share in ends:
            s = StationSimulation(g, c)
            s.place(np.array([start]), np.zeros((1, 2)), [1.0], [1.34], [0], [1], [ix[on]], np.array([goal]), [ix[end]])
            for _ in range(300): s.step()
            self.assertEqual(s.part[0], ix[on]); self.assertAlmostEqual(abs(s.vel[0, 0]), 1.34 * share, delta=0.03, msg=(on, end))

    def test_station_people_avoid_a_queue_they_can_see(self):
        # Alone, people who like to ride take the escalator. Behind a long queue for it, some walk on to the stairs.
        g = trichy(); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        self.assertIn("P2/3 escalator", self.walk((400, 70), (436.7, 100), RIDE))
        s = StationSimulation(g, Config()); pos = crowd(3, 390, 406.8, width=9)[:, 1:3] + [0, 65]; n = len(pos)
        s.place(pos, np.zeros((n, 2)), np.ones(n), np.full(n, 1.3), np.arange(n), 1, g.locate(pos),
                np.tile([436.7, 100.0], (n, 1)), np.full(n, ix["Bridge"]), RIDE)
        used = {"P2/3 escalator": set(), "P2/3 stairs": set()}
        for k in range(8000):
            s.step()
            for name in used: used[name].update(s.id[s.part == ix[name]].tolist())
        self.assertGreater(len(used["P2/3 stairs"]), n / 5); self.assertGreater(len(used["P2/3 escalator"]), 30)

    def test_patch_flow_matches_corridor_flow(self):
        from .labels import gross_flow, paths
        c = Config(); s = Simulation(corridor(), c); _, fr, _ = s.run(90)
        part = dict(axis=0, rect=(0.0, 0.0, 100.0, 12.0), kind="subway"); ends = np.array([[28.0, 6.0], [32.0, 6.0]])
        line = np.mean([gross_flow(paths(fr), 89, 60, x, 12.0, 60) for x in np.linspace(28.1, 31.9, 20)])
        self.assertAlmostEqual(patch_flow(part_window(fr, 89, 60), part, ends, 60) / line, 1, delta=0.03)

    def test_station_crush_needs_people_to_be_stuck(self):
        # The same dense crowd of 4 by 4 m on the open floor of platform 1, standing, creeping on and walking on slowly.
        g = trichy(); f = crowd(7.5, 346, 350, width=4); f[:, 2] += 45
        def moving(speed):
            out = []
            for t in range(120):
                h = f.copy(); gone = np.floor((f[:, 1] - 346 + speed * t) / 4); h[:, 1] += speed * t - 4 * gone
                h[:, 0] += 1000 * gone; out.append(h)            # whoever leaves at the front is replaced at the back
            return label(np.arange(120.0), out, g, Labels())[0].max()
        self.assertEqual(moving(0), 3); self.assertEqual(moving(0.03), 3); self.assertLess(moving(0.12), 3)

    def test_station_two_way_stairs_do_not_lock_up(self):
        # Everyone is "off a train", so only their heading shows that the two crowds are opposed.
        g = trichy(); s = StationSimulation(g, Config()); ix = {p["name"]: i for i, p in enumerate(g.parts)}
        up, down = crowd(3, 455, 467, width=5)[:, 1:3] + [0, 66], crowd(3, 0, 4, width=12)[:, 1:3] + [434.7, 63]
        n, rising = len(up) + len(down), np.arange(len(up) + len(down)) < len(up)
        s.place(np.vstack([up, down]), np.zeros((n, 2)), np.ones(n), np.full(n, 1.3), np.arange(n), 1,
                np.where(rising, ix["P2/3, 454.4 to 529 m"], ix["Bridge"]), np.where(rising[:, None], [[436.7, 20.0]], [[520.0, 70.0]]),
                np.where(rising, ix["Bridge"], ix["P2/3, 454.4 to 529 m"]))
        for _ in range(9000): s.step()
        still = np.isin(np.arange(n), s.id[np.isin(s.part, [ix["P2/3 stairs"]])])
        there = np.isin(np.arange(n), s.id[s.part == s.goal_part]) | ~np.isin(np.arange(n), s.id)
        there |= np.isin(np.arange(n), s.id[(s.pos[:, 0] < 434.7) & (s.pos[:, 1] > 64)])    # walked round to the escalator
        self.assertLess(still.mean(), 0.1); self.assertGreater(there[rising].mean(), 0.8); self.assertGreater(there[~rising].mean(), 0.8)

    def test_station_jam_on_stairs_is_a_crush(self):
        g = trichy(); f = crowd(6.8, 440, 448, width=4.5); f[:, 2] += 67.15
        lev, _ = label(np.arange(120.0), [f] * 120, g, Labels())
        self.assertEqual(lev.max(), 3)

    def test_graph(self):
        f = crowd(1, 0, 10); n, e, a = to_graph(f, 1.01)
        self.assertEqual(n.shape, (len(f), 6)); self.assertEqual(e.shape[1], len(a))
        self.assertLessEqual(a[:, 0].max(), 1.01)


if __name__ == "__main__":
    unittest.main()
