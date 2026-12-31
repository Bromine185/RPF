"""Train and score every forecaster on the same runs, inputs and scores.

    python -m crowdssl.benchmark                     4-minute runs: 5, 10, 30 and 60 s ahead
    python -m crowdssl.benchmark --make-long-runs    make 64 runs of 8 minutes, with the same seeds
    python -m crowdssl.benchmark --long              8-minute runs: also 120, 180 and 300 s ahead
    python -m crowdssl.report [data/ssl-long]        tables

Finished work is skipped, so it can be stopped and resumed. The 4-minute runs come from:
    python -m crowdsim sweep --runs 64 --minutes 4
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
from crowdsim.engine import make_config, random_settings, run_one
from . import boosted_trees, train
from .data import patch_counts
from .physics_model import PhysicsGuided
from .sequence_models import Gru, SequenceForecaster, Tcn, train_and_score
from .train import LONG, OUT, TEST, TRAIN, VAL

SEEDS = 3
LABELLED = {"all": 40, "few": 4}        # training runs whose head counts may be used
SUPERVISED_MODELS = {
    "xgb": boosted_trees.train_and_score,
    "gru": lambda *a: train_and_score(lambda steps: SequenceForecaster(Gru(), steps), *a),
    "tcn": lambda *a: train_and_score(lambda steps: SequenceForecaster(Tcn(), steps), *a),
    "physics": lambda *a: train_and_score(lambda steps: PhysicsGuided(), *a),
}


def make_long_run(seed):
    config = make_config(random_settings(seed), seed)
    config.edge_radius = 0.0            # links are not used by these models, and take most of the space
    return run_one(f"corridor-{seed:04d}", config, "corridor", 3.0, 8.0, LONG)


def make_long_runs(workers):
    todo = [k for k in range(64) if not os.path.exists(os.path.join(LONG, f"corridor-{k:04d}.npz"))]
    with ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(make_long_run, todo), 1):
            print(f"{i}/{len(todo)} {row['name']} {row['seconds']} s", flush=True)


def score_path(folder, name, split):
    return os.path.join(folder, f"{name}-{split}.json")


def run_self_supervised(folder, split, long):
    """The self-supervised model, its variants, and the two simplest forecasts."""
    few = ["--labelled", str(LABELLED["few"])]
    jobs = [("baselines", ["--mode", "baselines", *few])]
    for s in range(SEEDS):
        seed, weights = ["--seed", str(s)], os.path.join(folder, f"ssl-all-s{s}.pt")
        jobs += [(f"ssl-all-s{s}", seed),
                 (f"ssl-few-s{s}", ["--load", weights, *few, *seed]),
                 (f"sup-all-s{s}", ["--mode", "supervised", *seed]),
                 (f"sup-few-s{s}", ["--mode", "supervised", *few, *seed]),
                 (f"untrained-all-s{s}", ["--mode", "untrained", *seed]),
                 (f"tune-few-s{s}", ["--mode", "supervised", *few, "--init", weights, *seed])]
    for name, args in jobs:
        if not os.path.exists(score_path(folder, name, split)):
            train.main([*args, "--name", name, "--split", split, *(["--long"] if long else [])])


def run_supervised(folder, split, long):
    """XGBoost, GRU, TCN and the physics-guided network."""
    grids, arrivals = train.dataset(LONG if long else "data", folder)
    patches = patch_counts(grids)
    del grids                           # large, and no longer needed
    scored = dict(val=VAL, test=TEST)[split]
    for model, run in SUPERVISED_MODELS.items():
        for amount, count in LABELLED.items():
            for seed in range(SEEDS):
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
    p.add_argument("--long", action="store_true", help="use the 8-minute runs")
    p.add_argument("--make-long-runs", action="store_true")
    p.add_argument("--split", choices=("val", "test"), default="test", help="use val while choosing settings")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.make_long_runs:
        return make_long_runs(a.workers)
    folder = LONG if a.long else OUT
    run_self_supervised(folder, a.split, a.long)
    run_supervised(folder, a.split, a.long)


if __name__ == "__main__":
    main()
