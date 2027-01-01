"""Tables from the scored test runs.   python -m crowdssl.first_round.report [data/corridor-v2]"""
import glob, json, sys
import numpy as np

NAMES = {"untrained": "Untrained, frozen", "sup": "Trained on labels", "ssl": "Self-supervised, frozen",
         "tune": "Self-supervised, then fine-tuned", "xgb": "XGBoost", "gru": "GRU", "tcn": "TCN",
         "physics": "Physics-guided", "ssl60": "Self-supervised to 60 s, frozen", "sup60": "Trained on labels to 60 s",
         "tune60": "Self-supervised to 60 s, then fine-tuned"}
# (method, compared with, labelled runs)
COMPARISONS = [("ssl", "Linear regression", "all"), ("ssl", "sup", "all"), ("ssl", "Linear regression", "few"),
               ("ssl", "sup", "few"), ("tune", "sup", "few"), ("ssl", "untrained", "all")]
COMPARISONS += [(m, other, "all") for m in ("xgb", "gru", "tcn") for other in ("sup", "ssl")]
COMPARISONS += [(m, other, "few") for m in ("xgb", "gru", "tcn") for other in ("sup", "tune")]
COMPARISONS += [("physics", other, n) for n in ("all", "few") for other in ("xgb", "gru", "ssl", "tune", "sup", "ssl60", "tune60", "sup60")]


def load(folder="data/corridor-v2"):
    """{(method, 'all' or 'few'): [scores of each seed]}"""
    b = json.load(open(f"{folder}/baselines-test.json"))
    out = {("Nothing changes", "all"): [b["all"]["nothing changes"]]}
    for n in ("all", "few"):
        out["Linear regression", n] = [b[n]["linear"]]
        for k, name in NAMES.items():
            f = sorted(glob.glob(f"{folder}/{k}-{n}-s*-test.json"))
            if f:
                out[name, n] = [json.load(open(x))["scores"] for x in f]
    return out


def gain(a, b, h):
    """R2 of a minus R2 of b, with a 90% range from resampling whole test runs."""
    ea, eb = (np.mean([s[h]["run_error"] for s in q], 0) for q in (a, b))
    v = np.array(a[0][h]["run_spread"]); i = np.random.default_rng(0).integers(0, len(v), (5000, len(v)))
    d = (eb - ea)[i].sum(1) / v[i].sum(1)
    return (eb - ea).sum() / v.sum(), *np.percentile(d, [5, 95])


if __name__ == "__main__":
    S = load(*sys.argv[1:]); H = list(S["Nothing changes", "all"][0])
    for key, title in (("r2", "Share of variation in patch head count explained"), ("ap", "Finding patches at 4+ people/m2 (average precision)")):
        print(f"\n{title}\n| Forecast | Labelled runs | " + " | ".join(h + " s" for h in H) + " |\n|" + "---|" * (len(H) + 2))
        for (name, n), q in S.items():
            v = np.array([[s[h][key] for h in H] for s in q])
            cells = [f"{m:.2f}" + (f" ± {d:.2f}" if len(q) > 1 else "") for m, d in zip(v.mean(0), v.std(0, ddof=1) if len(q) > 1 else v[0])]
            print(f"| {name} | {'0' if name == 'Nothing changes' else 40 if n == 'all' else 4} | " + " | ".join(cells) + " |")
    print("\nGain in R2, 90% range over test runs")
    for a, b, n in COMPARISONS:
        x, y = (NAMES[a], n), (NAMES.get(b, b), n)
        if x in S and y in S:
            print(f"  {n}: {x[0]} - {y[0]}: " + "; ".join("{} s {:+.2f} [{:+.2f}, {:+.2f}]".format(h, *gain(S[x], S[y], h)) for h in H))
