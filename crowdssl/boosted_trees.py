"""XGBoost forecaster: one model per horizon, one row per 4 m patch.

It predicts the change in head count from now, using the last CONTEXT frames and the
scheduled arrivals.
"""
import numpy as np
import torch
from .data import STEP
from .evaluate import horizons, score, starts
from .model import CONTEXT
from .train import VAL

COLUMNS, ROWS = 25, 3                   # patches along and across the corridor
NEARBY = 3                              # columns either side described in detail
ARRIVAL_BINS = 12


def patch_features(patches, arrivals, runs, seconds, horizon):
    """One row per patch: who is upstream in each direction, who is due, and what is here now."""
    context = np.stack([patches[runs][:, seconds - (CONTEXT - 1 - k) * STEP] for k in range(CONTEXT)], 2)
    context = context.reshape(-1, CONTEXT, 4, COLUMNS, ROWS)
    n = len(context)
    now = context[:, -1]
    due = np.stack([arrivals[runs][:, seconds + k * STEP] for k in range(horizon)], 2).reshape(n, horizon, 2)
    bins = np.array_split(np.arange(horizon), min(horizon, ARRIVAL_BINS))
    due = np.stack([due[:, b].sum(1) for b in bins], 1).reshape(n, -1)

    # Channel 0 counts people and channel 3 sums their directions (+1 right, -1 left).
    right, left = (now[:, 0] + now[:, 3]) / 2, (now[:, 0] - now[:, 3]) / 2
    outside = np.full((n, COLUMNS - 1), np.nan, np.float32)
    upstream_right = np.hstack([outside, right.sum(2)])
    upstream_left = np.hstack([left.sum(2), outside])
    nearby = np.pad(now[:, :2].sum(3), ((0, 0), (0, 0), (NEARBY, NEARBY)), constant_values=np.nan)

    rows = []
    for x in range(COLUMNS):
        shared = np.hstack([upstream_right[:, x:x + COLUMNS], upstream_left[:, x:x + COLUMNS], due,
                            nearby[:, :, x:x + 2 * NEARBY + 1].reshape(n, -1), np.full((n, 1), x)])
        for y in range(ROWS):
            here = context[:, :, :, x, y].reshape(n, -1)
            from_middle = np.full((n, 1), abs(y - ROWS // 2))
            rows.append(np.hstack([shared, here, right[:, x], left[:, x], from_middle]))
    return np.stack(rows, 1).reshape(n * COLUMNS * ROWS, -1).astype(np.float32)


def mirrored(patches, arrivals):
    """The same runs seen from the other end of the corridor."""
    flipped = patches[..., ::-1, :].copy()
    flipped[:, :, [1, 3]] *= -1         # momentum along the corridor, and direction
    return flipped, arrivals[..., ::-1]


def train_and_score(patches, arrivals, train_runs, scored_runs, seed):
    """Scores at every horizon, as {seconds ahead: score}."""
    from xgboost import XGBRegressor
    T = patches.shape[1]
    train_seconds, scored_seconds = starts(T, 3), starts(T)

    def change(patches, runs, h):
        return patches[runs][:, train_seconds + h * STEP, 0] - patches[runs][:, train_seconds, 0]

    scores = {}
    for h in horizons(T):
        views = [(patches, arrivals), mirrored(patches, arrivals)]
        X = np.concatenate([patch_features(p, a, train_runs, train_seconds, h) for p, a in views])
        y = np.concatenate([change(p, train_runs, h).ravel() for p, _ in views])
        model = XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=6, min_child_weight=20, subsample=0.7,
                             colsample_bytree=0.5, early_stopping_rounds=50, random_state=seed,
                             device="cuda" if torch.cuda.is_available() else "cpu")
        model.fit(X, y, verbose=False, eval_set=[(patch_features(patches, arrivals, VAL, train_seconds, h),
                                                  change(patches, VAL, h).ravel())])
        truth = patches[scored_runs][:, scored_seconds + h * STEP, 0]
        predicted = model.predict(patch_features(patches, arrivals, scored_runs, scored_seconds, h))
        forecast = patches[scored_runs][:, scored_seconds, 0] + predicted.reshape(truth.shape)
        scores[h * STEP] = score(forecast.astype(float), truth.astype(float))
    return scores
