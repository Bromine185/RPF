"""Saved runs -> floor grids and arrivals. Only numpy, so it works without PyTorch."""
import json
import numpy as np
from crowdsim.config import Config, Forces, Labels, People, Release
from crowdsim.engine import layout_of
from crowdsim.release import schedule
from crowdsim.sim import Simulation

STEP = 5            # s between model steps; at 1 s "nothing changes" is nearly perfect
PATCH = 4           # m; one summary per PATCH x PATCH metres
CHANNELS = ("people", "x momentum", "y momentum", "net direction")
SCALE = np.array([2.0, 1.5, 0.5, 2.0], np.float32)     # rough sizes, so inputs are near 1


def config_of(meta):
    c = dict(meta["config"])
    for k, cls in dict(people=People, forces=Forces, left=Release, right=Release, labels=Labels).items():
        c[k] = cls(**c[k])
    return Config(**c)


def grids(d, length=100, width=12):
    """(time, channel, x, y) sums per 1 m cell. Sums, not means: the head count must survive."""
    n, T = d["nodes"], len(d["times"])
    t = np.repeat(np.arange(T), np.diff(d["node_ptr"]))
    x = np.clip(n[:, 0].astype(int), 0, length - 1)
    y = np.clip(n[:, 1].astype(int), 0, width - 1)
    cell = (t * length + x) * width + y
    out = [np.bincount(cell, w, T * length * width) for w in (np.ones(len(n)), n[:, 2], n[:, 3], n[:, 5])]
    return np.stack(out).reshape(4, T, length, width).transpose(1, 0, 2, 3).astype(np.float32)


def arrivals(meta, T):
    """(second, end) people SCHEDULED to reach each end (0 left, 1 right).

    The schedule is redrawn from the run's seed. Real train times would be much
    coarser than this, so results that use it are optimistic.
    """
    cfg, geom = config_of(meta), layout_of(meta)
    q = schedule(cfg, geom, meta["minutes"] * 60, Simulation(geom, cfg).rng)
    s, right = np.floor(q[:, 0]).astype(int), (q[:, 1] < 0).astype(int)
    ok = (s >= 0) & (s < T)
    return np.bincount(s[ok] * 2 + right[ok], minlength=2 * T).reshape(T, 2).astype(np.float32)


def load_run(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return grids(d), arrivals(meta, len(d["times"]))


def load_runs(paths):
    """Grids (run, time, 4, 100, 12) and arrivals during the STEP seconds after each second."""
    g, a = zip(*[load_run(p) for p in paths])
    a = np.stack(a)
    c = np.concatenate([np.zeros_like(a[:, :1]), a.cumsum(1)], 1)
    T = a.shape[1]
    end = np.minimum(np.arange(T) + STEP, T)
    return np.stack(g), c[:, end] - c[:, :T]


def patch_counts(g):
    """People in each patch: (..., 100, 12) -> (..., 25, 3)."""
    s = g.shape
    return g.reshape(*s[:-2], s[-2] // PATCH, PATCH, s[-1] // PATCH, PATCH).sum((-3, -1))
