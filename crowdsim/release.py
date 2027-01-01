"""Hidden holding zones: turn release settings into a schedule of people."""
import numpy as np


def shape(kind, n, rng, spacing=0.6):
    """Offsets (along travel, across), centred on zero."""
    if kind == "line":            # side by side
        o = np.stack([np.zeros(n), np.arange(n) * spacing], 1)
    elif kind == "snake":         # single file, wavy
        s = np.arange(n) * spacing
        o = np.stack([s, 0.4 * np.sin(s * 1.5 + rng.uniform(0, 6.28))], 1)
    else:                         # blob: hexagonal spiral-like cluster
        i = np.arange(n)
        r, a = spacing * 0.6 * np.sqrt(i), i * 2.39996
        o = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    return o - o.mean(0)


def schedule(cfg, geom, duration, rng):
    """Everyone who will arrive, sorted by the time they reach the entrance."""
    P, rows, gid = cfg.people, [], 0
    for direction, rel in ((1, cfg.left), (-1, cfg.right)):
        n = rng.poisson(rel.trickle_groups_per_min * duration / 60)
        times = [rng.uniform(0, duration, n)]
        n = rng.poisson(rel.bursts_per_min * duration / 60)
        for k in range(n + int(rel.trains)):
            start = rng.uniform(0, duration if k < n else min(duration, 60))
            times.append(start + rng.uniform(0, rel.burst_duration, rng.poisson(rel.burst_groups)))
        for t in np.concatenate(times):
            size = int(min(1 + rng.poisson(P.group_poisson_mean), P.group_max))
            off = shape(rng.choice(["blob", "line", "snake"]), size, rng)
            v = max(rng.normal(P.speed_mean, P.speed_sd), 0.4)
            half = np.abs(off[:, 1]).max() + 0.3
            y = rng.uniform(half, geom.width - half)
            speeds = np.maximum(rng.normal(v, P.member_speed_sd, size), 0.3)
            for o, s in zip(off, speeds):
                rows.append((t + (off[:, 0].max() - o[0]) / v, direction, y + o[1], s,
                             gid, size, o[0], o[1]))
            gid += 1
    a = np.array(rows, float).reshape(-1, 8)
    return a[np.argsort(a[:, 0])]
