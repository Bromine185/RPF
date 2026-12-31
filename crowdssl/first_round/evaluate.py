"""Scores on held-out runs. Every forecast is told the same scheduled arrivals.

R2    share of the variation in people per 4 m patch that is explained (1 = perfect)
AP    average precision for patches at 4 people/m2 or more (chance = how common they are)
"""
import numpy as np
from .data import STEP, patch_counts

WARMUP = 30                             # s skipped while the corridor fills
CROWDED = 4 * 16                        # people in a 16 m2 patch


def horizons(T):
    """Model steps to score: 5, 10, 30, 60 s, plus 120, 180, 300 s when the runs are long enough
    to leave 150 starting seconds, as 4-minute runs do at 60 s."""
    return (1, 2, 6, 12) + ((24, 36, 60) if T >= WARMUP + 150 + 60 * STEP else ())


def starts(T, every=1):
    """Frames with enough past and future for every method."""
    return np.arange(WARMUP, T - max(horizons(T)) * STEP, every)


def average_precision(score, truth):
    o = np.argsort(-score, kind="stable"); t = truth[o]
    return float((np.cumsum(t) / np.arange(1, len(t) + 1))[t].mean()) if t.any() else float("nan")


def score(pred, y):
    """pred, y: (run, start, x, y). Also the spread of R2 when whole runs are resampled."""
    e, v = ((pred - y) ** 2).sum((1, 2, 3)), ((y - y.mean()) ** 2).sum((1, 2, 3))
    pick = np.random.default_rng(0).integers(0, len(y), (2000, len(y)))
    lo, hi = np.percentile(1 - e[pick].sum(1) / v[pick].sum(1), [5, 95])
    return dict(r2=float(1 - e.sum() / v.sum()), r2_lo=float(lo), r2_hi=float(hi),
                ap=average_precision(pred.ravel(), y.ravel() >= CROWDED), chance=float((y >= CROWDED).mean()),
                run_error=e.tolist(), run_spread=v.tolist())


def baselines(G, A, train, val, test):
    """'Nothing changes' and ridge regression on the whole corridor plus arrivals."""
    C = patch_counts(G)                                        # (run, time, 4, 25, 3)
    s, out = starts(G.shape[1]), {"nothing changes": {}, "linear": {}}
    for h in horizons(G.shape[1]):
        def xy(r):
            a = np.stack([A[r][:, s + k * STEP] for k in range(h)], 2).reshape(len(r) * len(s), -1)
            now = C[r][:, s].reshape(len(r) * len(s), -1)
            before = C[r][:, s - STEP].reshape(len(r) * len(s), -1)
            return np.concatenate([now, now - before, a], 1), C[r][:, s + h * STEP, 0]
        (X, Y), (Xv, Yv), (Xt, Yt) = xy(train), xy(val), xy(test)
        m, sd, ym = X.mean(0), X.std(0) + 1e-6, Y.reshape(len(X), -1).mean(0)
        Z, Zv, Zt = ((q - m) / sd for q in (X, Xv, Xt))
        K, B = Z.T @ Z, Z.T @ (Y.reshape(len(X), -1) - ym)
        best = None
        for lam in (1e2, 1e3, 1e4, 1e5, 1e6):
            W = np.linalg.solve(K + lam * np.eye(len(K)), B)
            err = (((Zv @ W + ym).reshape(Yv.shape) - Yv) ** 2).mean()
            if best is None or err < best[0]:
                best = err, W
        out["linear"][h * STEP] = score((Zt @ best[1] + ym).reshape(Yt.shape), Yt)
        out["nothing changes"][h * STEP] = score(C[test][:, s, 0], Yt)
    return out
