"""Train and score every variant in the comparison. Safe to stop and start again.

python -m crowdssl.suite            all variants, three seeds, on the test runs
"""
import os, time
import torch
from .train import Data, options, run

SEEDS = (0, 1, 2)
FEW, TINY = 0.10, 0.01                  # shares of the training runs whose labels may be used
LEAST = 20                              # labelled runs; a budget smaller than this is skipped


def jobs(train):
    """(name, options). Order matters: later ones load or continue from earlier ones."""
    budgets = [("all", 0)] + [(n, round(s * train)) for n, s in (("few", FEW), ("tiny", TINY)) if s * train >= LEAST]
    for n, k in budgets:
        yield f"baselines-{n}", dict(mode="baselines", labelled=k)
    for s in SEEDS:
        yield f"ssl-all-s{s}", dict(seed=s)
        for n, k in budgets:
            if k:
                yield f"ssl-{n}-s{s}", dict(seed=s, labelled=k, load=f"ssl-all-s{s}")
            yield f"sup-{n}-s{s}", dict(mode="supervised", seed=s, labelled=k)
            yield f"tune-{n}-s{s}", dict(mode="supervised", seed=s, labelled=k, init=f"ssl-all-s{s}")
        yield f"untrained-all-s{s}", dict(mode="untrained", seed=s)


def main(argv=None):
    p = options(); a = p.parse_args(argv); a.split = "test"
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    D, t0 = Data(a.runs, a.out, dev), time.time()
    todo = [(n, o) for n, o in jobs(len(D.runs["train"])) if not os.path.exists(os.path.join(a.out, f"{n}-test.json"))]
    print({k: len(v) for k, v in D.runs.items()}, f"{len(todo)} variants to go", flush=True)
    for i, (n, o) in enumerate(todo):
        o = {k: os.path.join(a.out, v + ".pt") if k in ("load", "init") else v for k, v in o.items()}
        run(type(a)(**{**vars(a), "name": n, **o}), D)
        print(f"== {i + 1} of {len(todo)} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
