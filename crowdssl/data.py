"""Saved runs -> floor grids and arrivals. Only numpy, so it works without PyTorch."""
import glob, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from crowdsim.config import Config, Forces, Labels, People, Release
from crowdsim.engine import layout_of
from crowdsim.release import schedule
from crowdsim.sim import Simulation

STEP = 5            # s between model steps; at 1 s "nothing changes" is nearly perfect
NEVER = 10 ** 6     # crush start time of a run that never reaches crush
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


def floor_map(geom, length=100, width=12):
    """Walkable share of each 1 m cell: this is how the model sees walls and gaps."""
    lo_x, lo_y = np.arange(length)[:, None], np.arange(width)[None]
    out = np.zeros((length, width), np.float32)
    for x0, y0, x1, y1 in geom.floor:
        out += np.clip(np.minimum(lo_x + 1, x1) - np.maximum(lo_x, x0), 0, 1) \
             * np.clip(np.minimum(lo_y + 1, y1) - np.maximum(lo_y, y0), 0, 1)
    return out


def load_run(path):
    """One frame every STEP seconds. arrive[k]: people due at each end between frames k and k + 1."""
    d = np.load(path); meta = json.loads(str(d["meta"])); T = len(d["times"]) // STEP * STEP
    crush = d["level"] >= 3
    return dict(g=grids(d)[:T:STEP].astype(np.float16), arrive=arrivals(meta, T).reshape(-1, STEP, 2).sum(1),
                floor=floor_map(layout_of(meta)), onset=int(crush.argmax()) if crush.any() else NEVER)


def build(folder, out, workers=8):
    """Pack every finished run into one small set of arrays. Rebuilt only when runs were added."""
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "rows", "*.json")))]
    if not rows:
        raise SystemExit(f"No runs in {folder}. Make them with: ./crowd dataset")
    names, info = np.array([r["name"] for r in rows]), os.path.join(out, "runs.npz")
    if not os.path.exists(info) or not np.array_equal(np.load(info)["name"], names):
        os.makedirs(out, exist_ok=True)
        T, rest = int(rows[0]["minutes"] * 60) // STEP, []
        G = np.lib.format.open_memmap(os.path.join(out, "g.npy"), "w+", np.float16, (len(rows), T, 4, 100, 12))
        with ProcessPoolExecutor(workers) as ex:
            for k, r in enumerate(ex.map(load_run, [os.path.join(folder, n + ".npz") for n in names], chunksize=4)):
                G[k] = r.pop("g"); rest.append(r)
        G.flush()
        np.savez(info, name=names, split=np.array([r["split"] for r in rows]), gap=np.array([r["gap"] for r in rows]),
                 **{k: np.stack([r[k] for r in rest]) for k in rest[0]})
    return np.load(os.path.join(out, "g.npy"), mmap_mode="r"), dict(np.load(info))


def patch_counts(g):
    """People in each patch: (..., 100, 12) -> (..., 25, 3)."""
    s = g.shape
    return g.reshape(*s[:-2], s[-2] // PATCH, PATCH, s[-1] // PATCH, PATCH).sum((-3, -1))
