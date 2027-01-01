"""Crush-state labels from true positions.

PROVISIONAL: these thresholds are NOT fitted to Indian conditions. The rule and
its evidence are in 'reports/Crowd crush threshold evidence.md'.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def share_level(pairs, levels):
    """Keep pairs of people on the same level (all of them where a layout has only one)."""
    return pairs if levels is None or not len(pairs) else pairs[(levels[pairs[:, 0]] & levels[pairs[:, 1]]) > 0]


def levels_of(frame):
    """The levels saved with each person, in layouts that have them."""
    return frame[:, 8].astype(int) if frame.shape[1] > 8 else None


def local_density(xy, geom, R=1.0, levels=None):
    """Gaussian kernel exp(-d2/R2)/(pi R2), self included, corrected for walls."""
    if not len(xy):
        return np.zeros(0)
    rho = np.full(len(xy), 1 / (np.pi * R * R))
    if geom.periodic:
        q = xy.copy(); q[:, 0] %= geom.length
        t = cKDTree(q, boxsize=[geom.length, 0])
    else:
        t = cKDTree(xy)
    p = share_level(t.query_pairs(2.5 * R, output_type="ndarray"), levels)
    if len(p):
        d = xy[p[:, 0]] - xy[p[:, 1]]
        if geom.periodic:
            d[:, 0] -= geom.length * np.round(d[:, 0] / geom.length)
        w = np.exp(-(d ** 2).sum(1) / R ** 2) / (np.pi * R * R)
        rho += np.bincount(p[:, 0], w, len(xy)) + np.bincount(p[:, 1], w, len(xy))
    return rho / (geom.kernel_share(xy, R) if levels is None else geom.kernel_share(xy, R, levels))


def patches(xy, rho, limit, link, min_area, levels=None):
    """Connected groups above the limit: list of (member indices, area)."""
    idx = np.flatnonzero(rho >= limit)
    if not len(idx):
        return []
    p = share_level(cKDTree(xy[idx]).query_pairs(link, output_type="ndarray"), None if levels is None else levels[idx])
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


def patch_flow(a, part, xy, seconds):
    """Flow past a dense patch of a branching layout, in people per minute per metre: the distance people moved in the
    area around it, over its size and the time. In a straight passage this is the flow through a line across it, and it
    also holds where people turn corners or cross. Going back and forth cancels out, and other levels do not count.
    On stairs, the bridge and in the subway the area is the full width beside the patch. On open floor it is the
    ground within half a metre of someone in the patch, as the width there says nothing about the patch."""
    q, r = part["axis"], np.array(part["rect"], float)
    if part["kind"] in ("stair", "escalator", "lift", "deck", "subway"):
        r[q], r[q + 2] = max(r[q], xy[:, q].min()), min(r[q + 2], xy[:, q].max())
        near = None
    else:
        r[:2], r[2:] = np.maximum(r[:2], xy.min(0) - .5), np.minimum(r[2:], xy.max(0) + .5)
        near = cKDTree(xy)
    size = np.prod(r[2:] - r[:2])
    if near is not None:
        side = [np.arange(r[i] + .1, r[i + 2], .2) for i in (0, 1)]
        size *= np.isfinite(near.query(np.stack(np.meshgrid(*side), -1).reshape(-1, 2), distance_upper_bound=.5)[0]).mean()
    if a.shape[1] > 8:
        a = a[(a[:, 8].astype(int) & part["levels"]) > 0]
    mid, step = (a[1:, 1:3] + a[:-1, 1:3]) / 2, a[1:, 1:3] - a[:-1, 1:3]
    m = (a[1:, 0] == a[:-1, 0]) & (mid >= r[:2]).all(1) & (mid <= r[2:]).all(1)
    if near is not None:
        m[m] = np.isfinite(near.query(mid[m], distance_upper_bound=.5)[0])
    _, who = np.unique(a[1:][m, 0], return_inverse=True)
    return np.hypot(np.bincount(who, step[m, 0]), np.bincount(who, step[m, 1])).sum() / size / (seconds / 60)


def _part_counts(frames, geom, area):
    """People per m2 at every time in slices of about `area` m2 along every part. Lifts are meant to be full, so they are left out."""
    size = (geom.floor[:, 2] - geom.floor[:, 0]) * (geom.floor[:, 3] - geom.floor[:, 1])
    many = np.array([max(1, round(s / area)) for s in size]); first = np.cumsum(np.append(0, many))
    # All slices end to end on one line, each part 10 km after the last, so one search finds everyone's slice.
    ax, away = np.array([p["axis"] for p in geom.parts]), 1e4 * np.arange(len(many))
    lo, hi = geom.floor[np.arange(len(many)), ax], geom.floor[np.arange(len(many)), ax + 2]
    starts = np.concatenate([np.linspace(a, b, n + 1)[:-1] + d for a, b, n, d in zip(lo, hi, many, away)])
    keep = np.repeat([p["kind"] != "lift" for p in geom.parts], many)
    out = np.zeros((len(frames), first[-1]))
    for k, f in enumerate(frames):
        if len(f):
            i = geom.locate(f[:, 1:3], levels_of(f)); v = np.clip(f[np.arange(len(f)), 1 + ax[i]], lo[i], hi[i])
            out[k] = np.bincount(np.searchsorted(starts, v + away[i], side="right") - 1, minlength=first[-1])
    return (out / np.repeat(size / many, many))[:, keep]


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
        _part_counts(frames, geom, L.zone_area)
    zarea = np.array([(edges[1] - edges[0]) * max(geom.width_at((a + b) / 2), .1) for a, b in zip(edges, edges[1:])])
    back = fr(L.flow_window)
    tracks = None if parts else paths(frames)
    for k, f in enumerate(frames):
        xy, lv = f[:, 1:3], levels_of(f)
        if not parts:
            counts[k] = np.histogram(xy[:, 0], edges)[0] / zarea
        rho = local_density(xy, geom, L.density_radius, lv)
        peak[k] = rho.max(initial=0)
        window = None
        for lim, store in ((L.crush_density, q6), (L.severe_density, q8)):
            good = []
            for m, a in patches(xy, rho, lim, L.patch_link, L.patch_area, lv):
                if lim == L.crush_density:
                    area[k] = max(area[k], a)
                x = float(np.clip(xy[m, 0].mean(), 0.01, geom.length - 0.01))
                # Before a full window has passed, flow cannot be judged.
                if times[k] < L.flow_window:
                    continue
                cap = L.reference_capacity
                if parts:
                    p = parts[np.bincount(geom.locate(xy[m], None if lv is None else lv[m])).argmax()]
                    window = part_window(frames, k, back) if window is None else window
                    q = patch_flow(window, p, xy[m], L.flow_window)
                    cap = L.stair_capacity if p["kind"] in ("stair", "escalator") else cap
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
