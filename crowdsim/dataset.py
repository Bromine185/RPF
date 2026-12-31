"""Many varied runs for training. Safe to stop and start again: finished runs are skipped.

PROVISIONAL: nothing here is fitted to Indian conditions, and every range is a guess.
"""
import ctypes, json, os, re, shutil, subprocess, time
import numpy as np
from .engine import LEVELS, make_config, random_settings, run_many, use_gpu, write_summary

FIRST_SEED = 100_000            # far from the seeds used by hand and by ./crowd sweep
MIN_FREE_GB = 15


def scenario(k):
    """Everything about run k follows from k: (settings, layout, gap, split)."""
    rng = np.random.default_rng([k, 2])
    if rng.random() < 0.2:
        layout, gap = "corridor", 12.0
    else:
        layout, gap = "narrowing", round(float(rng.uniform(1.2, 8.0)), 2)
    u = rng.random()
    if 4 <= gap < 5:            # never trained on, to test gap widths the model has not seen
        split = "test-new-gap"
    else:
        split = "train" if u < 0.8 else "val" if u < 0.9 else "test"
    return random_settings(k), layout, gap, split


def low_priority():
    """Let other programs go first."""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)      # below normal
    else:
        os.nice(10)


def low_battery(limit=30):
    """True on a Mac or Windows laptop running from a battery below `limit` percent."""
    if os.name == "nt":
        b = (ctypes.c_ubyte * 12)()             # SYSTEM_POWER_STATUS: plugged in, flags, percent (255 = unknown), ...
        return bool(ctypes.windll.kernel32.GetSystemPowerStatus(b)) and b[0] == 0 and b[2] < limit
    try:
        t = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    m = re.search(r"(\d+)%", t)
    return "'Battery Power'" in t and bool(m) and int(m[1]) < limit


def summary(folder):
    r = os.path.join(folder, "rows")
    rows = [json.load(open(os.path.join(r, f))) for f in sorted(os.listdir(r)) if f.endswith(".json")]
    if rows:
        write_summary(rows, os.path.join(folder, "summary.csv"))
    return rows


def generate(folder, runs, minutes, workers, cpu=False):
    os.makedirs(os.path.join(folder, "rows"), exist_ok=True)
    for row in summary(folder):
        if row["minutes"] != minutes:
            raise SystemExit(f"{folder} holds {row['minutes']:g}-minute runs. Use another --folder for {minutes:g} minutes.")
    todo = [k for k in range(FIRST_SEED, FIRST_SEED + runs) if not os.path.exists(os.path.join(folder, "rows", f"{k}.json"))]
    on_gpu = use_gpu("corridor", cpu)
    print(f"{runs - len(todo)} of {runs} runs already done, {len(todo)} to go, on "
          + (f"the graphics card and {workers} processors" if on_gpu else f"{workers} processors"), flush=True)

    def jobs():
        """The next run to do, unless the disk is full. Waits while the battery is low."""
        for k in todo:
            if shutil.disk_usage(folder).free < MIN_FREE_GB * 1e9:
                print(f"Stopping: less than {MIN_FREE_GB} GB of disk left", flush=True); return
            if low_battery():
                print("Paused: battery is low. Plug in to continue", flush=True)
                while low_battery():
                    time.sleep(20)
                print("Continuing", flush=True)
            ends, layout, gap, _ = scenario(k)
            yield f"run-{k}", make_config(ends, k), layout, gap, minutes

    t0 = time.time()
    for done, row in enumerate(run_many(jobs(), folder, workers, edges=False, cpu=cpu, start=low_priority), 1):
        k = row["seed"]; _, _, gap, split = scenario(k)
        path = os.path.join(folder, "rows", f"{k}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(dict(split=split, gap=gap, minutes=minutes, **row), f)
        os.replace(path + ".tmp", path)                 # marks the run as finished
        if done % 20 == 0:
            print(f"{done} done, {len(todo) - done} to go, {(time.time() - t0) / done:.1f} s each", flush=True)
    rows = summary(folder)
    print("\nRuns by highest level reached:")
    for s in sorted({r["split"] for r in rows}):
        print(f"  {s:<13}" + "  ".join(f"{n} {sum(r['max_level'] == k and r['split'] == s for r in rows)}" for k, n in enumerate(LEVELS)))
    return rows
