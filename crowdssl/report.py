"""Tables from the scored test runs.   python -m crowdssl.report [folder]"""
import glob, json, os, sys
import numpy as np
from .data import NEVER, STEP
from .evaluate import HORIZONS, WARN, average_precision, crush_truth, starts

H = [str(h * STEP) for h in HORIZONS]
NAMES = {"untrained": "Untrained, frozen", "sup": "Trained on labels", "ssl": "Self-supervised, frozen",
         "tune": "Self-supervised, then fine-tuned", "world": "Physics-guided world model"}
SPLITS = {"test": "Gap widths like those in training", "test-new-gap": "Gap widths never trained on (4 to 5 m)"}


def load(folder):
    """{(method, budget): (labelled runs, [scores of each seed])}"""
    out = {}
    for n in ("all", "few", "tiny"):
        f = f"{folder}/baselines-{n}-test.json"
        if os.path.exists(f):
            b = json.load(open(f))
            if n == "all":
                out["Nothing changes", n] = 0, [b["methods"]["nothing changes"]]
            out["Linear", n] = b["labelled"], [b["methods"]["linear"]]
        for k, name in NAMES.items():
            q = [json.load(open(x)) for x in sorted(glob.glob(f"{folder}/{k}-{n}-s*-test.json"))]
            if q:
                out[name, n] = q[0]["labelled"], [x["scores"] for x in q]
    return out


def people_gain(a, b, k, h, draws=5000):
    ea, eb = (np.mean([s[k]["people"][h]["run_error"] for s in q], 0) for q in (a, b))
    v = np.array(a[0][k]["people"][h]["run_spread"]); i = np.random.default_rng(0).integers(0, len(v), (draws, len(v)))
    return (eb - ea).sum() / v.sum(), *np.percentile((eb - ea)[i].sum(1) / v[i].sum(1), [5, 95])


def crush_gain(a, b, k, onset, T, draws=500, frames=None, warn=WARN):
    """Average precision of a minus b, averaged over seeds, with a 90% range from resampling whole runs."""
    y, ok = (q[..., -1] for q in crush_truth(onset, starts(T) if frames is None else frames, T, warn))
    A, B = (np.array([s[k]["crush_scores"] for s in q]) for q in (a, b))
    ap = lambda q, i: np.mean([average_precision(p[i][ok[i]], y[i][ok[i]]) for p in q])
    rng = np.random.default_rng(0); n = len(onset); d = []
    for _ in range(draws):
        i = rng.integers(0, n, n); d.append(ap(A, i) - ap(B, i))
    i = np.arange(n)
    return ap(A, i) - ap(B, i), *np.nanpercentile(d, [5, 95])


def cell(v, digits=2):
    v = np.array(v, float)
    return f"{v.mean():.{digits}f}" + (f" ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else "")


def main(folder="data/ssl-v2"):
    S, info = load(folder), np.load(os.path.join(folder, "runs.npz")); T = info["arrive"].shape[1]
    for k, title in SPLITS.items():
        onset = info["onset"][info["split"] == k]; c = S["Linear", "all"][1][0][k]["crush"]
        print(f"\n## {title}\n\n{len(onset)} runs, {(onset < NEVER).sum()} reach crush, {c['crushes']} of them can be scored for a warning.")
        print(f"\nPeople per patch, share of variation explained\n\n| Forecast | Labelled runs | " + " | ".join(h + " s" for h in H) + " |\n|" + "---|" * (len(H) + 2))
        for (name, _), (n, q) in S.items():
            print(f"| {name} | {n} | " + " | ".join(cell([s[k]["people"][h]["r2"] for s in q]) for h in H) + " |")
        print(f"\nCrush starts within 60 s (knowing nothing scores {c['chance']:.2f})\n\n| Forecast | Labelled runs | Average precision | Crushes warned of 30 to 60 s ahead | False alarms | Quiet runs with a false alarm |\n|" + "---|" * 6)
        for (name, _), (n, q) in S.items():
            print(f"| {name} | {n} | {cell([s[k]['crush']['ap'] for s in q])} | " + " | ".join(
                f"{100 * np.mean([s[k]['crush'][m] for s in q]):.0f}%" for m in ("caught", "false_alarms", "quiet_runs_alarmed")) + " |")
        print("\nDifferences, with 90% ranges over test runs")
        for b in ("all", "few", "tiny"):
            for x, z in (("world", "tune"), ("world", "sup"), ("world", "Linear"), ("tune", "sup"), ("tune", "Linear"), ("ssl", "Linear"), ("ssl", "sup"), ("sup", "Linear"), ("ssl", "untrained")):
                p, q = (NAMES[x], b), (NAMES.get(z, z), b)
                if p in S and q in S:
                    u, v = S[p][1], S[q][1]
                    print(f"  {S[p][0]:>5} labelled: {p[0]} - {q[0]}: crush AP {{:+.2f}} [{{:+.2f}}, {{:+.2f}}]; people at 60 s {{:+.2f}} [{{:+.2f}}, {{:+.2f}}]".format(
                        *crush_gain(u, v, k, onset, T), *people_gain(u, v, k, "60")))


if __name__ == "__main__":
    main(*sys.argv[1:])
