"""Scores on held-out runs. Every forecast is told the same scheduled arrivals.

People: R2, the share of the variation in people per 4 m patch that is explained (1 = perfect).
Crush:  "will a crush start within 30 or 60 s?", asked only while there is none yet.
        AP is average precision; a forecast that knows nothing scores the share of yes answers.
"""
import numpy as np
from .data import NEVER, STEP, patch_counts

HORIZONS = (1, 2, 6, 12)                # model steps: 5, 10, 30, 60 s
WARN = (6, 12)                          # model steps: crush within 30, 60 s
WARMUP = 6                              # frames skipped while the corridor fills
SETTLE = 30                             # s. A crush must last 30 s to count, so none is ever seen in the last 30 s
ALARM = 0.05                            # share of quiet moments allowed to raise a false alarm


def starts(T, every=1):
    """Frames with enough past and future for every method."""
    return np.arange(WARMUP, T - max(HORIZONS), every)


def crush_truth(onset, frames, T, warn=WARN):
    """Answers and which of them count: (run, frame, len(warn)) each."""
    now = np.asarray(frames)[None, :, None] * STEP; ahead = np.array(warn) * STEP
    start = np.asarray(onset)[:, None, None]
    return (start > now) & (start <= now + ahead), (start > now) & (now + ahead <= T * STEP - SETTLE)


def average_precision(score, truth):
    """Ties share their precision, so equal scores earn nothing from their order."""
    o = np.argsort(-score, kind="stable"); s, t = score[o], truth[o]
    if not t.any():
        return float("nan")
    last = np.append(np.flatnonzero(np.diff(s)), len(s) - 1); hits = np.cumsum(t)[last]
    return float((np.diff(hits, prepend=0) * hits / (last + 1)).sum() / hits[-1])


def score_people(pred, y):
    """pred, y: (run, start, x, y). Also the parts needed to resample whole runs."""
    e, v = ((pred - y) ** 2).sum((1, 2, 3)), ((y - y.mean()) ** 2).sum((1, 2, 3))
    return dict(r2=float(1 - e.sum() / v.sum()), run_error=e.tolist(), run_spread=v.tolist())


def score_crush(p, onset, frames, T, limit, warn=WARN):
    """p: (run, frame) scores for 'within 60 s', or the last of warn; limit: alarm level, set on validation runs."""
    y, ok = (q[..., -1] for q in crush_truth(onset, frames, T, warn)); far = warn[-1] * STEP
    alarm, t = (p >= limit) & ok, np.asarray(frames) * STEP
    # Caught: an alarm 30 to 60 s before the crush starts (from half as far ahead), for crushes with such a moment scored.
    lead = onset[:, None] - t[None]
    window = (lead >= far / 2) & (lead <= far) & ok
    can = window.any(1); quiet = onset == NEVER
    return dict(ap=average_precision(p[ok], y[ok]), chance=float(y[ok].mean()), crushes=int(can.sum()),
                caught=float((alarm & window).any(1)[can].mean()) if can.any() else float("nan"),
                false_alarms=float(alarm[ok & ~y].mean()), quiet_runs_alarmed=float(alarm[quiet].any(1).mean()))


def alarm_level(p, onset, frames, T, warn=WARN):
    y, ok = (q[..., -1] for q in crush_truth(onset, frames, T, warn))
    return float(np.quantile(p[ok & ~y], 1 - ALARM))


def ridge(X, Y, Xv, Yv, Xts):
    """Linear regression; its strength is chosen on validation runs."""
    m, sd, ym = X.mean(0), X.std(0) + 1e-6, Y.mean(0)
    Z, Zv = (X - m) / sd, (Xv - m) / sd
    K, B, best = Z.T @ Z, Z.T @ (Y - ym), None
    for lam in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6):
        W = np.linalg.solve(K + lam * np.eye(len(K)), B); err = ((Zv @ W + ym - Yv) ** 2).mean()
        if best is None or err < best[0]:
            best = err, W
    return [(q - m) / sd @ best[1] + ym for q in Xts]


def logistic(X, y, Xv, yv, Xts):
    """Logistic regression by Newton steps; its strength is chosen on validation runs."""
    m, sd = X.mean(0), X.std(0) + 1e-6
    f = lambda q: np.concatenate([np.clip((q - m) / sd, -8, 8), np.ones((len(q), 1))], 1)
    A, best = f(X), None
    for lam in (1, 10, 100, 1000):
        w = np.zeros(A.shape[1])
        for _ in range(25):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30))); reg = np.full(len(w), float(lam)); reg[-1] = 1e-3
            w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + np.diag(reg), A.T @ (p - y) + reg * w)
        q = np.clip(f(Xv) @ w, -30, 30); loss = np.mean(np.logaddexp(0, q) - yv * q)
        if best is None or loss < best[0]:
            best = loss, w
    return [f(q) @ best[1] for q in Xts]


def crush_features(C, arrive, floor, s):
    """What a careful engineer would watch: crowding, movement, queues at the gap, trains due."""
    N, T = len(C), len(s); D = C[:, s]; before = C[:, s - 3]
    top = lambda c: -np.sort(-c[:, :, 0].reshape(N, T, -1), -1)[..., :6]
    zone = lambda c: np.stack([c[..., a:b, :].sum((-2, -1)) for a, b in ((0, 6), (6, 12), (12, 13), (13, 19), (19, 25))], -1).reshape(N, T, -1)
    due = np.stack([arrive[:, s + k] for k in range(max(WARN))], 2)
    gap = np.repeat(floor[:, 50].sum(-1)[:, None, None], T, 1)
    x = np.concatenate([top(D), top(D) - top(before), zone(D), zone(D) - zone(before),
                        due[:, :, :6].sum(2), due.sum(2), gap, 1 / gap], -1).reshape(N * T, -1).astype(np.float64)
    return np.concatenate([x, x ** 2], 1)


def baselines(C, info, train, val, tests):
    """C: people and movement per patch (run, frame, 4, 25, 3). Returns {method: {split: scores}}."""
    T, A, floor, onset = C.shape[1], info["arrive"], info["floor"], info["onset"]
    every = 4 if len(train) > 500 else 1
    s, few = starts(T), starts(T, every); out = {}
    keep = lambda m, k: out.setdefault(m, {}).setdefault(k, dict(people={}))
    gap = floor[:, 50].sum(-1)
    for h in HORIZONS:
        def x(r, s):
            due = np.stack([A[r][:, s + k] for k in range(h)], 2).reshape(len(r) * len(s), -1)
            now, old = (C[r][:, q].reshape(len(r) * len(s), -1) for q in (s, s - 1))
            g = np.repeat(gap[r], len(s))[:, None]
            return np.concatenate([now, now - old, due, g, 1 / g], 1)
        y = lambda r, s: C[r][:, s + h, 0].reshape(len(r) * len(s), -1)
        P = ridge(x(train, few), y(train, few), x(val, s), y(val, s), [x(r, s) for r in tests.values()])
        for (k, r), p in zip(tests.items(), P):
            Y = C[r][:, s + h, 0]
            keep("linear", k)["people"][h * STEP] = score_people(p.reshape(Y.shape), Y)
            keep("nothing changes", k)["people"][h * STEP] = score_people(C[r][:, s, 0], Y)

    def xy(r, s):
        y, ok = (q[..., 1].ravel() for q in crush_truth(onset[r], s, T))
        return crush_features(C[r], A[r], floor[r], s), y, ok
    (X, y, ok), (Xv, yv, okv) = xy(train, few), xy(val, s)
    P = logistic(X[ok], y[ok], Xv[okv], yv[okv], [Xv] + [xy(r, s)[0] for r in tests.values()])
    dense = lambda r: C[r][:, s, 0].reshape(len(r), len(s), -1).max(-1)
    for m, pv, ps in (("linear", P[0], P[1:]), ("nothing changes", dense(val), [dense(r) for r in tests.values()])):
        shape = lambda p, r: np.asarray(p).reshape(len(r), len(s))
        limit = alarm_level(shape(pv, val), onset[val], s, T)
        for (k, r), p in zip(tests.items(), ps):
            q = keep(m, k); q["crush"] = score_crush(shape(p, r), onset[r], s, T, limit); q["crush_scores"] = shape(p, r).tolist()
    return out
