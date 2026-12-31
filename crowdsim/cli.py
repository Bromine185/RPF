"""Command line for the crowd simulator. Try:  ./crowd view"""
import argparse, os, sys, textwrap, time
import numpy as np
from .engine import LAYOUTS, LEVELS, PRESETS, SETTINGS, make_config, random_settings, run_many, run_one, use_gpu, write_summary

WARNING = "PROVISIONAL: these thresholds are not fitted to Indian conditions."
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EXAMPLES = """\
examples:
  ./crowd view                            open the visual viewer in your browser
  ./crowd run --preset two-trains         simulate one scenario
  ./crowd run --layout narrowing --gap 2 --left-trickle 80
  ./crowd run --layout trichy --preset one-train    Trichy station, one busy platform
  ./crowd map                             draw the Trichy station geometry
  ./crowd sweep --runs 20                 simulate many random scenarios
  ./crowd list                            show saved runs
  ./crowd show two-trains                 see when a saved run became dangerous
  ./crowd check                           test the simulator against published results
"""


def bar(done):
    if sys.stdout.isatty():
        n = int(done * 30)
        print(f"\r  [{'#' * n}{'.' * (30 - n)}] {done:4.0%}", end="" if done < 1 else "\n", flush=True)


def clock(s):
    s = round(float(s))
    return f"{s // 60}:{s % 60:02d}"


def report(path):
    d = np.load(path); t, lev = d["times"], d["level"]
    sizes = np.diff(d["node_ptr"])
    print(f"\n{os.path.basename(path)[:-4]}: {clock(t[-1])} simulated, up to {sizes.max()} people inside")
    print(f"  Highest level        {lev.max()} - {LEVELS[lev.max()]}")
    print(f"  Peak local density   {d['label_peak_density'].max():.1f} people/m2 (crush limit 6)")
    print(f"  Most people waiting  {d['waiting'].max()} outside, with no room to enter")
    if lev.max() >= 3:
        print(f"  Crush state begins   {clock(t[np.argmax(lev >= 3)])}")
    cells = np.array_split(lev, min(60, len(lev)))
    print("  Level over time      " + "".join(".1234"[c.max()] for c in cells))
    print(f"  {WARNING}")


def find(name):
    path = name if name.endswith(".npz") else os.path.join(DATA, name + ".npz")
    if not os.path.exists(path):
        sys.exit(f"No saved run called '{name}'. See them with: ./crowd list")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(prog="crowd", description="Simulate crowds and turn them into labelled graphs.",
                                epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", metavar="command")
    v = sub.add_parser("view", help="open the visual viewer")
    v.add_argument("--port", type=int, default=8765); v.add_argument("--no-browser", action="store_true")
    r = sub.add_parser("run", help="simulate one scenario")
    r.add_argument("--preset", choices=PRESETS, default="rush", help="starting settings (default: rush)")
    r.add_argument("--name", help="name for the saved run")
    r.add_argument("--seed", type=int, default=0, help="change this for a different random crowd")
    for end in ("left", "right"):
        for key, (_, flag, text) in SETTINGS.items():
            r.add_argument(f"--{end}-{flag}", dest=f"{end}_{key}", type=float, metavar="N", help=f"{end} end (trichy: {'off trains' if end == 'left' else 'from the street'}): {text}")
    s = sub.add_parser("sweep", help="simulate many random scenarios")
    s.add_argument("--runs", type=int, default=20); s.add_argument("--first-seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    for q in (r, s):
        q.add_argument("--layout", choices=LAYOUTS, default="corridor")
        q.add_argument("--gap", type=float, default=3.0, help="gap width in metres, for the narrowing layout")
        q.add_argument("--minutes", type=float, default=3.0)
    t = sub.add_parser("dataset", help="make many varied runs for training; can be stopped and resumed")
    t.add_argument("--runs", type=int, default=1000); t.add_argument("--minutes", type=float, default=6.0)
    t.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    t.add_argument("--folder", default=os.path.join(DATA, "train-v2"))
    for q in (r, s, t):
        q.add_argument("--cpu", action="store_true", help="do not use the graphics card")
    sub.add_parser("map", help="draw the Trichy station geometry as an SVG")
    sub.add_parser("list", help="show saved runs")
    w = sub.add_parser("show", help="summarise a saved run"); w.add_argument("name")
    c = sub.add_parser("check", help="test the simulator against published results")
    c.add_argument("--gpu", action="store_true", help="test the graphics card version")
    a = p.parse_args(argv)
    if a.cmd in ("run", "sweep", "dataset"):
        if not 0.5 <= a.minutes <= 60:
            p.error("--minutes must be between 0.5 and 60")
        if a.cmd != "dataset" and not 0.8 <= a.gap <= 12:
            p.error("--gap must be between 0.8 and 12 metres")

    if a.cmd == "view":
        from .server import serve
        serve(DATA, a.port, not a.no_browser)
    elif a.cmd == "run":
        ends = {}
        for end in ("left", "right"):
            ends[end] = dict(PRESETS[a.preset][end])
            for key in SETTINGS:
                x = getattr(a, f"{end}_{key}")
                if x is not None:
                    if x < 0: p.error(f"--{end}-{SETTINGS[key][1]} cannot be negative")
                    ends[end][key] = x
        name = a.name or a.preset
        print(f"Simulating '{name}' ...")
        row = run_one(name, make_config(ends, a.seed), a.layout, a.gap, a.minutes, DATA, bar, cpu=a.cpu)
        report(os.path.join(DATA, row["name"] + ".npz"))
        print(f"\nWatch it:  ./crowd view   (then pick '{row['name']}')")
    elif a.cmd == "sweep":
        jobs = [(f"{a.layout}-{k:04d}", make_config(random_settings(k), k), a.layout, a.gap, a.minutes)
                for k in range(a.first_seed, a.first_seed + a.runs)]
        rows, t0 = [], time.time()
        print(f"Simulating {a.runs} scenarios on " + ("the graphics card ..." if use_gpu(a.layout, a.cpu) else f"{a.workers} processors ..."))
        for k, row in enumerate(run_many(jobs, DATA, a.workers, cpu=a.cpu)):
            rows.append(row); bar((k + 1) / a.runs)
        rows.sort(key=lambda x: x["seed"])
        out = write_summary(rows, os.path.join(DATA, f"summary-{a.layout}.csv"))
        print(f"\nDone in {clock(time.time() - t0)}. Runs by highest level reached:")
        for k, text in enumerate(LEVELS):
            print(f"  {k} {text:<12}{sum(x['max_level'] == k for x in rows):>4}")
        print(f"Details: {out}\n{WARNING}")
    elif a.cmd == "dataset":
        from .dataset import generate
        generate(a.folder, a.runs, a.minutes, a.workers, a.cpu)
        print(WARNING)
    elif a.cmd == "map":
        from .stationmap import draw
        print("Saved", draw(os.path.join(os.path.dirname(DATA), "design", "Trichy station geometry.svg")))
    elif a.cmd == "list":
        files = sorted(f for f in os.listdir(DATA) if f.endswith(".npz")) if os.path.isdir(DATA) else []
        if not files:
            print("No saved runs yet. Make one with: ./crowd run")
        for f in files:
            d = np.load(os.path.join(DATA, f)); m = d["level"].max()
            print(f"  {f[:-4]:<28}{clock(d['times'][-1]):>6}   {m} {LEVELS[m]}")
    elif a.cmd == "show":
        report(find(a.name))
    elif a.cmd == "check":
        from .validate import run
        print("Testing the simulator against published results (about 20 seconds) ...")
        res = run(gpu=a.gpu)
        for name, ok, detail in res:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
            print(textwrap.fill(detail, 88, initial_indent=" " * 8, subsequent_indent=" " * 8))
        print("\nPassing means it agrees with published experiments, not with Indian stations.")
        sys.exit(0 if all(x[1] for x in res) else 1)
    else:
        p.print_help()
