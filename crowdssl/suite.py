"""Train and score every variant in the comparison. Safe to stop and start again.

python -m crowdssl.suite            all variants, three seeds, on the test runs
python -m crowdssl.suite --help     fewer seeds or labels, other folders
"""
import os, time
import torch
from .train import Data, options, run

FEW, TINY = 240, 24                     # labelled runs: about 10% and 1% of the training runs


def jobs(seeds, few, tiny):
    """(name, options). Order matters: later ones load or continue from earlier ones."""
    budgets = [("all", 0), ("few", few)] + [("tiny", tiny)] * (tiny > 0)
    for n, k in budgets:
        yield f"baselines-{n}", dict(mode="baselines", labelled=k)
    for s in range(seeds):
        yield f"ssl-all-s{s}", dict(seed=s)
        for n, k in budgets:
            if k:
                yield f"ssl-{n}-s{s}", dict(seed=s, labelled=k, load=f"ssl-all-s{s}")
            yield f"sup-{n}-s{s}", dict(mode="supervised", seed=s, labelled=k)
            yield f"tune-{n}-s{s}", dict(mode="supervised", seed=s, labelled=k, init=f"ssl-all-s{s}")
            yield f"world-{n}-s{s}", dict(mode="supervised", model="world", seed=s, labelled=k, init=f"ssl-all-s{s}")
        yield f"untrained-all-s{s}", dict(mode="untrained", seed=s)


def main(argv=None):
    p = options(); p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--few", type=int, default=FEW, help="labelled runs in the second budget")
    p.add_argument("--tiny", type=int, default=TINY, help="labelled runs in the third budget; 0 leaves it out")
    a = p.parse_args(argv); a.split = "test"
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    todo = [(n, o) for n, o in jobs(a.seeds, a.few, a.tiny) if not os.path.exists(os.path.join(a.out, f"{n}-test.json"))]
    print(f"{len(todo)} variants to go", flush=True); D, t0 = Data(a.runs, a.out, dev), time.time()
    for i, (n, o) in enumerate(todo):
        o = {k: os.path.join(a.out, v + ".pt") if k in ("load", "init") else v for k, v in o.items()}
        run(type(a)(**{**vars(a), "name": n, **o}), D)
        print(f"== {i + 1} of {len(todo)} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
