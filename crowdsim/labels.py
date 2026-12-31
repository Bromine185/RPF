"""Crush-state labels from true positions.

PROVISIONAL: these thresholds are NOT fitted to Indian conditions. The rule and
its evidence are in 'reports/Crowd crush threshold evidence.md'.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def local_density(xy, geom, R=1.0):
    """Gaussian kernel exp(-d2/R2)/(pi R2), self included, corrected for walls."""
    if not len(xy):
        return np.zeros(0)
    rho = np.full(len(xy), 1 / (np.pi * R * R))
    if geom.periodic:
        q = xy.copy(); q[:, 0] %= geom.length
        t = cKDTree(q, boxsize=[geom.length, 0])
    else:
        t = cKDTree(xy)
    p = t.query_pairs(2.5 * R, output_type="ndarray")
    if len(p):
        d = xy[p[:, 0]] - xy[p[:, 1]]
        if geom.periodic:
            d[:, 0] -= geom.length * np.round(d[:, 0] / geom.length)
        w = np.exp(-(d ** 2).sum(1) / R ** 2) / (np.pi * R * R)
        rho += np.bincount(p[:, 0], w, len(xy)) + np.bincount(p[:, 1], w, len(xy))
    return rho / geom.kernel_share(xy, R)


def patches(xy, rho, limit, link, min_area):
    """Connected groups above the limit: list of (member indices, area)."""
    idx = np.flatnonzero(rho >= limit)
    if not len(idx):
        return []
    p = cKDTree(xy[idx]).query_pairs(link, output_type="ndarray")
    m = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (len(idx),) * 2)
    _, c = connected_components(m, directed=False)
    area = np.bincount(c, 1 / rho[idx])
    return [(idx[c == k], area[k]) for k in np.flatnonzero(area >= min_area)]


def paths(frames):
    """x of every person at every time, and when each was first and last there. Nobody comes back."""
    a, t = np.concatenate(frames), np.repeat(np.arange(len(frames)), [len(f) for f in frames])
    who, i = np.unique(a[:, 0], return_inverse=True)
    x = np.full((len(frames), len(who)), np.nan); x[t, i] = a[:, 1]
    here = ~np.isnan(x)
    return x, here.argmax(0), len(frames) - 1 - here[::-1].argmax(0)


def gross_flow(paths, k, back, x, width, seconds):
    """People ending on the far side of a line at x, both directions, per min per m."""
    at, came, went = paths
    first, last = np.maximum(came, k - back), np.minimum(went, k)
    i = np.flatnonzero(first <= last)
    n = int(((at[first[i], i] < x) != (at[last[i], i] < x)).sum())
    return n / (seconds / 60) / width


def part_window(frames, k, back):
    """The last frames joined up and sorted by person, in time order."""
    a = np.concatenate(frames[max(0, k - back):k + 1])
    return a[np.argsort(a[:, 0], kind="stable")]


def part_flow(a, part, at, seconds):
    """As gross_flow, for one rectangle of a branching layout: people whose last
    crossing state of the line across it differs from their first."""
    q, lo, hi = part["axis"], part["rect"][1 - part["axis"]], part["rect"][3 - part["axis"]]
    u, v = a[:, 1 + q], a[:, 2 - q]
    hit = (a[1:, 0] == a[:-1, 0]) & ((u[1:] < at) != (u[:-1] < at))
    mid = (v[1:] + v[:-1]) / 2
    hit &= (mid > lo - 0.3) & (mid < hi + 0.3)
    _, n = np.unique(a[1:, 0][hit], return_counts=True)
    return (n % 2).sum() / (seconds / 60) / (hi - lo)


def _part_counts(xy, geom, area):
    """People per m2 in slices of about `area` m2 along every part."""
    where, out = geom.locate(xy) if len(xy) else np.zeros(0, int), []
    for i, p in enumerate(geom.parts):
        q, r = p["axis"], p["rect"]
        size = (r[2] - r[0]) * (r[3] - r[1])
        e = np.linspace(r[q], r[q + 2], max(1, round(size / area)) + 1)
        out.append(np.histogram(np.clip(xy[where == i, q], r[q], r[q + 2]), e)[0] / (size / (len(e) - 1)))
    return np.concatenate(out)


def _sustained(flag, need):
    """Mark whole stretches of True lasting at least `need` frames (from their start)."""
    out, start = np.zeros(len(flag), bool), None
    for i, v in enumerate(list(flag) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= need:
                out[start:i] = True
            start = None
    return out


def _patch_runs(per_frame, need):
    """Frames covered by one patch, followed through shared members, for `need` frames."""
    out = np.zeros(len(per_frame), bool)
    prev = []                                   # (member ids, start frame)
    for k, found in enumerate(per_frame):
        now = []
        for ids in found:
            now.append((ids, min([s for m, s in prev if ids & m], default=k)))
        for _, s in now:
            if k - s + 1 >= need:
                out[s:k + 1] = True
        prev = now
    return out


def label(times, frames, geom, L):
    """Per-frame level 0-4 plus the measurements behind it."""
    n = len(frames); step = times[1] - times[0]
    fr = lambda s: int(np.ceil(s / step - 1e-9))
    peak, area, flow = np.zeros(n), np.zeros(n), np.full(n, np.nan)
    zone, q6, q8 = np.zeros(n), [], []
    parts = getattr(geom, "parts", None)
    dx = L.zone_area / geom.width
    edges = np.linspace(0, geom.length, max(1, round(geom.length / dx)) + 1)
    counts = np.zeros((n, len(edges) - 1)) if not parts else \
        np.array([_part_counts(f[:, 1:3], geom, L.zone_area) for f in frames])
    zarea = np.array([(edges[1] - edges[0]) * max(geom.width_at((a + b) / 2), .1) for a, b in zip(edges, edges[1:])])
    back = fr(L.flow_window)
    tracks = None if parts else paths(frames)
    for k, f in enumerate(frames):
        xy = f[:, 1:3]
        if not parts:
            counts[k] = np.histogram(xy[:, 0], edges)[0] / zarea
        rho = local_density(xy, geom, L.density_radius)
        peak[k] = rho.max(initial=0)
        window = None
        for lim, store in ((L.crush_density, q6), (L.severe_density, q8)):
            good = []
            for m, a in patches(xy, rho, lim, L.patch_link, L.patch_area):
                if lim == L.crush_density:
                    area[k] = max(area[k], a)
                x = float(np.clip(xy[m, 0].mean(), 0.01, geom.length - 0.01))
                # Before a full window has passed, flow cannot be judged.
                if times[k] < L.flow_window:
                    continue
                cap = L.reference_capacity
                if parts:
                    p = parts[np.bincount(geom.locate(xy[m])).argmax()]
                    window = part_window(frames, k, back) if window is None else window
                    q = part_flow(window, p, xy[m, p["axis"]].mean(), L.flow_window)
                    cap = L.stair_capacity if p["kind"] == "stair" else cap
                else:
                    q = gross_flow(tracks, k, back, x, geom.width_at(x), L.flow_window)
                flow[k] = np.nanmin([flow[k], q])
                if q <= L.breakdown_ratio * cap:
                    good.append(set(f[m, 0].astype(int)))
            store.append(good)
    zone = counts.max(1)
    level = np.zeros(n, int)
    for lim, v in ((L.congested_density, 1), (L.critical_density, 2)):
        level[np.any([_sustained(c >= lim, fr(L.persist)) for c in counts.T], axis=0)] = v
    crush = _patch_runs(q6, fr(L.persist))
    k = 0                                       # hold until peak < end_density for 30 s
    while k < n:
        if crush[k]:
            quiet = 0
            while k < n and quiet < fr(L.persist):
                quiet = 0 if (crush[k] or peak[k] >= L.end_density) else quiet + 1
                crush[k] = True; k += 1
        else:
            k += 1
    level[crush] = 3
    level[_patch_runs(q8, fr(L.severe_persist))] = 4
    return level, dict(peak_density=peak, patch_area=area, patch_flow=flow, zone_density=zone)
