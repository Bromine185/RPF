"""Train and score every forecaster on the same runs, inputs and scores.

    python -m crowdssl.benchmark --folder data/corridor-v2 --make-runs 4    make 64 runs of 4 minutes
    python -m crowdssl.benchmark --folder data/corridor-v2                  train and score every model on them
    python -m crowdssl.report data/corridor-v2                              tables

4-minute runs are scored 5, 10, 30 and 60 s ahead; 8-minute runs also 120, 180 and 300 s.
Finished work is skipped, so it can be stopped and resumed. Sets of runs so far, in data/:
    ssl (runs in data/ itself)   4 minutes, movement rules before the two-way gap fix
    ssl-long                     8 minutes, movement rules before the two-way gap fix
    corridor-v2                  4 minutes, current rules
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
from crowdsim.engine import make_config, random_settings, run_one
from . import boosted_trees, train
from .data import patch_counts
from .physics_model import PhysicsGuided
from .sequence_models import Gru, SequenceForecaster, Tcn, train_and_score
from .train import OUT, TEST, TRAIN, VAL

LABELLED = {"all": 40, "few": 4}        # training runs whose head counts may be used
SUPERVISED_MODELS = {
    "xgb": boosted_trees.train_and_score,
    "gru": lambda *a: train_and_score(lambda steps: SequenceForecaster(Gru(), steps), *a),
    "tcn": lambda *a: train_and_score(lambda steps: SequenceForecaster(Tcn(), steps), *a),
    "physics": lambda *a: train_and_score(lambda steps: PhysicsGuided(), *a, replay=True),
}


def make_run(job):
    seed, minutes, folder = job
    return run_one(f"corridor-{seed:04d}", make_config(random_settings(seed), seed), "corridor", 3.0, minutes, folder, edges=False)


def make_runs(folder, minutes, workers):
    todo = [(k, minutes, folder) for k in range(64) if not os.path.exists(os.path.join(folder, f"corridor-{k:04d}.npz"))]
    with ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(make_run, todo), 1):
            print(f"{i}/{len(todo)} {row['name']} {row['seconds']} s", flush=True)


def score_path(folder, name, split):
    return os.path.join(folder, f"{name}-{split}.json")


def run_self_supervised(folder, split, seeds):
    """The self-supervised model, its variants, and the two simplest forecasts."""
    few = ["--labelled", str(LABELLED["few"])]
    jobs = [("baselines", ["--mode", "baselines", *few])]
    for s in range(seeds):
        seed = ["--seed", str(s)]
        jobs.append((f"untrained-all-s{s}", ["--mode", "untrained", *seed]))
        for tag, rollout in (("", []), ("60", ["--rollout", "12"])):        # trained up to 20 s ahead, or 60 s
            weights = os.path.join(folder, f"ssl{tag}-all-s{s}.pt")
            supervised = ["--mode", "supervised", *rollout, *seed]
            jobs += [(f"ssl{tag}-all-s{s}", [*rollout, *seed]),
                     (f"ssl{tag}-few-s{s}", ["--load", weights, *few, *seed]),
                     (f"sup{tag}-all-s{s}", supervised),
                     (f"sup{tag}-few-s{s}", [*supervised, *few]),
                     (f"tune{tag}-all-s{s}", [*supervised, "--init", weights]),
                     (f"tune{tag}-few-s{s}", [*supervised, *few, "--init", weights])]
    for name, args in jobs:
        if not os.path.exists(score_path(folder, name, split)):
            train.main([*args, "--name", name, "--split", split, "--folder", folder])


def run_supervised(folder, split, seeds):
    """XGBoost, GRU, TCN and the physics-guided network."""
    grids, arrivals = train.dataset(folder)
    patches = patch_counts(grids)
    del grids                           # large, and no longer needed
    scored = dict(val=VAL, test=TEST)[split]
    for model, run in SUPERVISED_MODELS.items():
        for amount, count in LABELLED.items():
            for seed in range(seeds):
                path = score_path(folder, f"{model}-{amount}-s{seed}", split)
                if os.path.exists(path):
                    continue
                began = time.time()
                scores = run(patches, arrivals, TRAIN[:count], scored, seed)
                with open(path, "w") as f:
                    json.dump(dict(scores=scores), f, indent=1)
                short = {h: (round(v["r2"], 3), round(v["ap"], 3)) for h, v in scores.items()}
                print(model, amount, seed, short, f"{time.time() - began:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", default=OUT, help="which set of runs to use; results go there too")
    p.add_argument("--make-runs", type=float, metavar="MINUTES", help="make 64 runs of this length in the folder")
    p.add_argument("--seeds", type=int, default=1, help="repeats of each model")
    p.add_argument("--split", choices=("val", "test"), default="test", help="use val while choosing settings")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args()
    if a.make_runs:
        if a.folder == OUT:
            p.error("give the new runs their own --folder")
        return make_runs(a.folder, a.make_runs, a.workers)
    run_self_supervised(a.folder, a.split, a.seeds)
    run_supervised(a.folder, a.split, a.seeds)


if __name__ == "__main__":
    main()
