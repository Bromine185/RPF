"""One place that runs a scenario. The command line and the viewer both use it."""
import csv, json, os, re, time
from dataclasses import asdict
import numpy as np
from .config import Config, Release
from .geometry import corridor, narrowing
from .graph import save
from .labels import label
from .sim import Simulation
from .station import StationSimulation, trichy

LAYOUTS = ("corridor", "narrowing", "trichy")
LEVELS = ("Normal", "Congested", "Critical", "Crush state", "Severe")
# setting: ((guessed low, guessed high), command-line name, meaning)
SETTINGS = {
    "trickle_groups_per_min": ((5, 100), "trickle", "groups per minute arriving at random"),
    "bursts_per_min": ((0.0, 1.0), "bursts", "bursts per minute, like a train unloading"),
    "burst_groups": ((50, 600), "burst-size", "groups in each burst"),
    "burst_duration": ((20, 120), "burst-seconds", "seconds each burst takes to unload"),
}


def _end(*v):
    return dict(zip(SETTINGS, v))


# Starting points only; every number is a guess.
PRESETS = {
    "quiet": dict(left=_end(20, 0, 50, 60), right=_end(20, 0, 50, 60)),
    "rush": dict(left=_end(80, .3, 200, 60), right=_end(80, .3, 200, 60)),
    "one-train": dict(left=_end(20, 1, 500, 60), right=_end(40, 0, 50, 60)),
    "two-trains": dict(left=_end(40, 1, 500, 60), right=_end(40, 1, 500, 60)),
}


def random_settings(seed):
    """Settings drawn evenly and independently for each end."""
    rng = np.random.default_rng([seed, 1])
    return {e: {k: float(rng.uniform(*r[0])) for k, r in SETTINGS.items()} for e in ("left", "right")}


def make_config(ends, seed=0):
    return Config(left=Release(**ends["left"]), right=Release(**ends["right"]), seed=int(seed))


def clean_name(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:60] or "run"


def make_layout(layout, gap=3.0):
    return trichy() if layout == "trichy" else corridor() if layout == "corridor" else narrowing(gap=gap)


def run_one(name, cfg, layout, gap, minutes, folder, progress=None, edges=True):
    """Simulate, label, save. Returns a summary row."""
    t0, name = time.time(), clean_name(name)
    g = make_layout(layout, gap)
    s = (StationSimulation if layout == "trichy" else Simulation)(g, cfg)
    times, frames, waiting = s.run(minutes * 60, progress=progress and (lambda x: progress(0.9 * x)))
    level, m = label(times, frames, g, cfg.labels)
    os.makedirs(folder, exist_ok=True)
    meta = json.dumps(dict(config=asdict(cfg), layout=layout, gap=gap, minutes=minutes,
                           warning="PROVISIONAL: thresholds not fitted to Indian conditions"))
    path = os.path.join(folder, name + ".npz")
    save(path + ".tmp.npz", times, frames, level, waiting, cfg.edge_radius, meta, m, edges)
    os.replace(path + ".tmp.npz", path)
    if progress:
        progress(1.0)
    return dict(name=name, seed=cfg.seed, layout=layout, max_level=int(level.max()),
                crush_starts_s=round(float(times[np.argmax(level >= 3)]), 1) if level.max() >= 3 else "",
                peak_density=round(float(m["peak_density"].max()), 2),
                biggest_patch_m2=round(float(m["patch_area"].max()), 1),
                most_people=max(map(len, frames)), most_waiting=int(waiting.max()),
                entered=s.next_id, left=len(s.exits), seconds=round(time.time() - t0, 1),
                **{f"{e}_{k}": round(v, 2) for e in ("left", "right") for k, v in asdict(getattr(cfg, e)).items()})


def write_summary(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    return path


def layout_of(meta):
    return make_layout(meta["layout"], meta["gap"])
