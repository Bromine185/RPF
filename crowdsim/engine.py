"""One place that runs a scenario. The command line and the viewer both use it."""
import csv, itertools, json, os, re, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import numpy as np
from . import gpu
from .config import Config, Release
from .geometry import corridor, narrowing
from .graph import save
from .labels import label
from .sim import Simulation
from .station import StationSimulation, trichy

BATCH, STATION_BATCH = 64, 16       # runs simulated together on the graphics card; station runs need more memory while they wait for labels
LAYOUTS = ("corridor", "narrowing", "trichy")
LEVELS = ("Normal", "Congested", "Critical", "Crush state", "Severe")
# setting: ((guessed low, guessed high), command-line name, meaning)
SETTINGS = {
    "trickle_groups_per_min": ((5, 100), "trickle", "groups per minute arriving at random"),
    "bursts_per_min": ((0.0, 1.0), "bursts", "bursts per minute, like a train unloading"),
    "burst_groups": ((50, 600), "burst-size", "groups in each burst"),
    "burst_duration": ((20, 120), "burst-seconds", "seconds each burst takes to unload"),
    "trains": ((0, 3), "trains", "bursts that come exactly once, in the first minute"),
}


def _end(*v, trains=0):
    return dict(zip(SETTINGS, (*v, trains)))


# Starting points only; every number is a guess.
PRESETS = {
    "quiet": dict(left=_end(20, 0, 50, 60), right=_end(20, 0, 50, 60)),
    "rush": dict(left=_end(80, .3, 200, 60), right=_end(80, .3, 200, 60)),
    "one-train": dict(left=_end(20, 0, 500, 60, trains=1), right=_end(40, 0, 50, 60)),
    "two-trains": dict(left=_end(40, 1, 500, 60), right=_end(40, 1, 500, 60)),
}


def random_settings(seed):
    """Settings drawn evenly and independently for each end."""
    rng = np.random.default_rng([seed, 1])
    return {e: {k: float(rng.uniform(*r[0])) for k, r in SETTINGS.items() if k != "trains"} for e in ("left", "right")}


def make_config(ends, seed=0):
    return Config(left=Release(**ends["left"]), right=Release(**ends["right"]), seed=int(seed))


def clean_name(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:60] or "run"


def make_layout(layout, gap=3.0):
    return trichy() if layout == "trichy" else corridor() if layout == "corridor" else narrowing(gap=gap)


def new_run(cfg, layout, gap):
    return (StationSimulation if layout == "trichy" else Simulation)(make_layout(layout, gap), cfg)


def use_gpu(cpu=False):
    """The graphics card is used whenever there is one."""
    return not cpu and gpu.available()


def run_one(name, cfg, layout, gap, minutes, folder, progress=None, edges=True, cpu=False):
    """Simulate, label, save. Returns a summary row."""
    t0, on_gpu = time.time(), use_gpu(cpu)
    s = new_run(cfg, layout, gap)
    p = progress and (lambda x: progress(0.9 * x))
    if on_gpu:
        r = gpu.simulate([s], minutes * 60, progress=p)[0]
        ran = r.times, r.frames, r.waiting, r.entered, r.left
    else:
        ran = *s.run(minutes * 60, progress=p), s.next_id, len(s.exits)
    row = _finish(name, cfg, layout, gap, minutes, folder, edges, ran, time.time() - t0, "gpu" if on_gpu else "cpu")
    if progress:
        progress(1.0)
    return row


def run_many(jobs, folder, workers, edges=True, cpu=False, start=None):
    """Run (name, cfg, layout, gap, minutes) jobs of equal length, all in the station or none; yields each summary row when it is saved.

    On the graphics card, runs are simulated in batches while other processes label and save the
    last ones. Otherwise each process does whole runs. jobs may be a generator: it is read as needed.
    """
    jobs, busy = iter(jobs), set()
    head = list(itertools.islice(jobs, 1))
    jobs = itertools.chain(head, jobs)
    on_gpu = bool(head) and use_gpu(cpu)
    size = 1 if not on_gpu else STATION_BATCH if head[0][2] == "trichy" else BATCH
    limit = 2 * size if on_gpu else workers
    with ProcessPoolExecutor(workers, initializer=start) as pool:
        while True:
            batch = list(itertools.islice(jobs, size))
            if on_gpu and batch:
                t0 = time.time()
                results = gpu.simulate([new_run(*j[1:4]) for j in batch], batch[0][4] * 60)
                each = (time.time() - t0) / len(batch)
                busy |= {pool.submit(_finish_gpu, j, folder, edges, r, each) for j, r in zip(batch, results)}
                del results
            elif batch:
                busy |= {pool.submit(run_one, *j, folder, edges=edges, cpu=True) for j in batch}
            while busy and (not batch or len(busy) + size > limit):
                done, busy = wait(busy, return_when=FIRST_COMPLETED)
                yield from (f.result() for f in done)
            if not batch:
                return


def _finish_gpu(job, folder, edges, r, seconds):
    t0 = time.time(); ran = r.times, r.frames, r.waiting, r.entered, r.left
    return _finish(*job, folder, edges, ran, seconds + time.time() - t0, "gpu")


def _finish(name, cfg, layout, gap, minutes, folder, edges, ran, seconds, device):
    """Label and save one simulated run."""
    t0, name = time.time(), clean_name(name)
    times, frames, waiting, entered, left = ran
    level, m = label(times, frames, make_layout(layout, gap), cfg.labels)
    os.makedirs(folder, exist_ok=True)
    meta = json.dumps(dict(config=asdict(cfg), layout=layout, gap=gap, minutes=minutes, device=device,
                           warning="PROVISIONAL: thresholds not fitted to Indian conditions"))
    path = os.path.join(folder, name + ".npz")
    save(path + ".tmp.npz", times, frames, level, waiting, cfg.edge_radius, meta, m, edges)
    os.replace(path + ".tmp.npz", path)
    return dict(name=name, seed=cfg.seed, layout=layout, max_level=int(level.max()),
                crush_starts_s=round(float(times[np.argmax(level >= 3)]), 1) if level.max() >= 3 else "",
                peak_density=round(float(m["peak_density"].max()), 2),
                biggest_patch_m2=round(float(m["patch_area"].max()), 1),
                most_people=max(map(len, frames)), most_waiting=int(waiting.max()),
                entered=entered, left=left, seconds=round(seconds + time.time() - t0, 1),
                **{f"{e}_{k}": round(v, 2) for e in ("left", "right") for k, v in asdict(getattr(cfg, e)).items()})


def write_summary(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    return path


def layout_of(meta):
    return make_layout(meta["layout"], meta["gap"])
