"""Compare the movement model with published crowd results."""
import copy
import numpy as np
from .config import Config
from .geometry import corridor, narrowing
from .sim import Simulation


def weidmann(rho, v0=1.34, gamma=1.913, rho_max=5.4):
    return v0 * (1 - np.exp(-gamma * (1 / np.asarray(rho, float) - 1 / rho_max)))


def packed(geom, cfg, density, share_right=1.0, seed=0, region=None):
    """Fill a region evenly with single people at a chosen density."""
    s = Simulation(geom, cfg, seed)
    x0, x1 = region or (0, geom.length)
    n = round(density * (x1 - x0) * geom.width)
    ny = max(1, round(np.sqrt(n * geom.width / (x1 - x0)))); nx = int(np.ceil(n / ny))
    gx, gy = np.meshgrid((np.arange(nx) + .5) / nx * (x1 - x0) + x0,
                         (np.arange(ny) + .5) / ny * (geom.width - .4) + .2, indexing="ij")
    p = np.stack([gx.ravel(), gy.ravel()], 1)
    p = p[s.rng.permutation(len(p))[:n]] + s.rng.uniform(-.03, .03, (n, 2))
    d = np.where(s.rng.random(n) < share_right, 1.0, -1.0)
    v = np.maximum(s.rng.normal(cfg.people.speed_mean, cfg.people.speed_sd, n), .4)
    s.add(p, np.stack([d * v * .3, 0 * v], 1), d, v, np.arange(n), 1)
    return s


def speed_at(cfg, density, share=1.0, warm=15, measure=10, length=16, width=4, seed=0):
    s = packed(corridor(length, width, periodic=True), cfg, density, share, seed)
    out = []
    for k in range(round((warm + measure) / cfg.dt)):
        s.step()
        if s.t > warm and k % 20 == 0:
            out.append((s.vel[:, 0] * s.dir).mean())
    return float(np.mean(out)), s


def lane_order(s, half=0.35):
    """0 = mixed, 1 = every person shares a strip only with their own direction."""
    y, d = s.pos[:, 1], s.dir
    same = np.abs(y[:, None] - y[None]) < half
    a = (same & (d[:, None] == d[None])).sum(1); b = (same & (d[:, None] != d[None])).sum(1)
    return float((((a - b) / (a + b)) ** 2).mean())


def gap_flow(cfg, gap=1.2, seed=0, density=3.0, duration=40):
    """People per second through a gap, from a waiting crowd (steady part)."""
    g = narrowing(24, 6, gap, 0.4, at=14)
    s = packed(g, cfg, density, 1.0, seed, region=(1.0, 13.5))
    times, seen = [], set()
    n = len(s.id)
    while s.t < duration and len(times) < 0.75 * n:
        s.step()
        for i in s.id[s.pos[:, 0] > 14.4]:
            if i not in seen:
                seen.add(i); times.append(s.t)
    k0 = int(.15 * n)
    return (len(times) - 1 - k0) / (times[-1] - times[k0]) if len(times) > k0 + 10 else 0.0


def two_way_gap(cfg, gap, two_way=True, seed=0, start=8, stop=28):
    """(people per second per metre, longest pause in s, smaller direction's share) at a gap
    between two waiting crowds, or with one crowd only."""
    g = narrowing(40, 12, gap, 0.4, at=20)
    s = packed(g, cfg, 3.0, 1.0, seed, region=(4, 36))
    s.dir = np.where(s.pos[:, 0] < 20, 1.0, -1.0)
    if not two_way:
        s._keep(s.dir > 0)
    waiting, times, right = set(s.id.tolist()), [], 0
    while s.t < stop:
        s.step()
        for i in np.flatnonzero((s.pos[:, 0] - 20.2) * s.dir > 0.3):
            if s.id[i] in waiting:
                waiting.remove(s.id[i])
                if s.t >= start:
                    times.append(s.t); right += s.dir[i] > 0
    pause = np.diff([start, *times, stop]).max()
    n = len(times)
    return n / (stop - start) / gap, float(pause), min(right, n - right) / max(n, 1)


def variant(**kw):
    c = Config(); c.forces = copy.copy(c.forces)
    for k, v in kw.items():
        setattr(c.forces, k, v)
    return c


PUBLISHED = dict(A=2000.0, headway=0.0, sidestep=0.0, cutoff=1.2, follow_oncoming=True, turn=1.0)


GAP_STARTS = range(3)
BUSY = (1.5, 2.0, 3.0)          # people/m2 where two-way corridor flow was measured
LANE_STARTS = range(6)          # single starts vary a lot, so judge the median


def _job(a):
    kind, x, kw, dt = a
    c = variant(**kw); c.dt = dt
    if kind == "speed":
        return speed_at(c, x, warm=12, measure=6)[0]
    if kind == "gap":
        return gap_flow(c, x) / x
    if kind == "mixed":
        return speed_at(c, x[0], x[1], warm=30, measure=10, seed=x[2])[0]
    if kind == "two-way":
        return two_way_gap(c, *x)
    return lane_order(speed_at(c, 1.5, 0.5, warm=30, measure=2, seed=x)[1])


def _gpu_job(a):
    """The same measurements as _job, from people simulated on the graphics card."""
    from .gpu import simulate
    kind, x, kw, dt = a
    c = variant(**kw); c.dt = dt
    watch = lambda s, seconds, every: (lambda r: (r.times, r.frames))(simulate([s], seconds, scheduled=False, every=every)[0])
    if kind in ("speed", "mixed", "lanes"):
        density, share, seed, warm, measure = dict(speed=(x, 1.0, 0, 12, 6), mixed=(*x, 30, 10) if kind == "mixed" else 0, lanes=(1.5, 0.5, x, 30, 2))[kind]
        t, frames = watch(packed(corridor(16, 4, periodic=True), c, density, share, seed), warm + measure, 0.2)
        if kind == "lanes":
            last = frames[-1]
            return lane_order(type("Last", (), dict(pos=last[:, 1:3], dir=last[:, 5])))
        return float(np.mean([(f[:, 3] * f[:, 5]).mean() for f, now in zip(frames, t) if now > warm]))
    gap, two_way, seed = (x, None, 0) if kind == "gap" else x
    if kind == "gap":
        s = packed(narrowing(24, 6, gap, 0.4, at=14), c, 3.0, 1.0, seed, region=(1.0, 13.5)); line, beyond, start, stop = 14.4, 0, 0, 40
    else:
        s = packed(narrowing(40, 12, gap, 0.4, at=20), c, 3.0, 1.0, seed, region=(4, 36)); line, beyond, start, stop = 20.2, 0.3, 8, 28
        s.dir = np.where(s.pos[:, 0] < 20, 1.0, -1.0)
        if not two_way:
            s._keep(s.dir > 0)
    n, crossed = len(s.id), {}
    for now, f in zip(*watch(s, stop, 0.1)):
        for i, d in f[(f[:, 1] - line) * f[:, 5] > beyond][:, [0, 5]]:
            crossed.setdefault(i, (now, d))
    times = sorted(t for t, _ in crossed.values() if t >= start)
    if kind == "gap":
        times = times[:int(np.ceil(0.75 * n))]; k0 = int(.15 * n)
        return (len(times) - 1 - k0) / (times[-1] - times[k0]) / x
    right = sum(d > 0 for t, d in crossed.values() if t >= start); m = len(times)
    return m / (stop - start) / gap, float(np.diff([start, *times, stop]).max()), min(right, m - right) / max(m, 1)


def run(dt=None, workers=8, gpu=False, **kw):
    """All checks. Returns a list of (name, passed, detail)."""
    from concurrent.futures import ProcessPoolExecutor
    dt = dt or Config().dt
    rhos = (0.5, 1, 2, 3, 4, 5, 6, 8)
    jobs = [("speed", r, kw, dt) for r in rhos] + [("gap", 1.2, kw, dt), ("gap", 2.0, kw, dt)] \
        + [("lanes", s, kw, dt) for s in LANE_STARTS] \
        + [("two-way", (3.0, both, s), kw, dt) for both in (True, False) for s in GAP_STARTS] \
        + [("mixed", (r, share, s), kw, dt) for r in BUSY for share in (0.5, 1.0) for s in GAP_STARTS] \
        + [("two-way", (1.2, True, s), kw, dt) for s in GAP_STARTS]
    if gpu:
        v = {j[:2]: _gpu_job(j) for j in jobs}
    else:
        with ProcessPoolExecutor(workers) as ex:
            v = dict(zip([j[:2] for j in jobs], ex.map(_job, jobs)))
    sp = np.array([v["speed", r] for r in rhos]); flow = sp * rhos
    ref = np.where(np.array(rhos) < 5.4, weidmann(np.minimum(rhos, 5.39)), 0)
    err = float(np.sqrt(np.mean((sp - ref)[:6] ** 2)))
    lanes = sorted(v["lanes", s] for s in LANE_STARTS); drop = flow.max() / max(flow[-1], 1e-9)
    wide, narrow = ([v["two-way", (w, True, s)] for s in GAP_STARTS] for w in (3.0, 1.2))
    alone = np.mean([v["two-way", (3.0, False, s)][0] for s in GAP_STARTS])
    loss = 1 - np.mean([q[0] for q in wide]) / alone
    mix = [1 - np.mean([v["mixed", (r, 0.5, s)] for s in GAP_STARTS]) / np.mean([v["mixed", (r, 1.0, s)] for s in GAP_STARTS])
           for r in BUSY]
    pause = max(q[1] for q in wide + narrow); share = min(q[2] for q in wide)
    gaps = [v["gap", 1.2], v["gap", 2.0]]
    table = ", ".join(f"{r:g}: {a:.2f} vs {b:.2f}" for r, a, b in zip(rhos, sp, ref))
    return [
        ("Speed falls as density rises", bool(np.all(np.diff(sp) < 0.02)), "people/m2: speed vs Weidmann, m/s -> " + table),
        ("Close to Weidmann's curve", err < 0.2, f"typical error {err:.2f} m/s up to 5 people/m2 (our limit 0.20)"),
        ("Peak flow in the published range", 1.2 <= flow.max() <= 1.8, f"{flow.max() * 60:.0f} people/min/m (published 72-108)"),
        ("Opposing streams form lanes", bool(np.median(lanes) > 0.6), "typical order %.2f over %d random starts: " % (np.median(lanes), len(lanes)) + ", ".join(f"{x:.2f}" for x in lanes) + " (random is about 0.03, perfect 1)"),
        ("Flow through a gap", all(1.4 <= g <= 2.4 for g in gaps), f"{gaps[0]:.2f} and {gaps[1]:.2f} people/s/m (published about 1.9)"),
        ("Two-way crowds keep moving through a gap", pause < 10 and share > 0.2,
         f"longest pause {pause:.1f} s at 3 and 1.2 m (our limit 10); smaller stream {share:.0%} of the flow. NOT CHECKED: "
         f"{loss:.0%} less flow than one-way at 3 m. No experiment found for this; corridors lose 6-37%, so it may be too slow"),
        ("Two-way corridor flow", np.mean(mix) <= 0.37,
         "less flow than one-way: " + ", ".join(f"{m:.0%} at {r:g}/m2" for r, m in zip(BUSY, mix)) + " (published losses 6-37%, though one study found a gain)"),
        ("Dense flow collapses", drop >= 3, f"flow at 8 people/m2 is {drop:.1f} times below its peak (Mina: 3 or more above 6 local)"),
    ]
