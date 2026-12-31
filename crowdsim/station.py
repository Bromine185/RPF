"""A branching station: platforms, stairs and one bridge, joined by openings.

The floor is a set of rectangles ("parts"). Each person carries a goal point in
some part and always walks to the next opening on the only route there.

What is simplified:
  * Seen from above. The strip of platform beside the stairs and under the
    bridge is left out, because it would sit below the bridge on the same plan.
  * Escalators are plain stairs and lifts are not used.
  * Trains do not stand at the platform; people appear at coach doors and
    boarding passengers disappear at their coach.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import cKDTree
from . import trichy as T
from .geometry import Geometry
from .release import shape
from .sim import Simulation

STAIR_SPEED = 0.55        # share of level walking speed (guess)
EXIT_SHARE = {"Main entrance": 0.7, "Second entry": 0.15, "change": 0.15}   # leaving a train (guess)
ENTRY_SHARE = {"Main entrance": 0.8, "Second entry": 0.2}                   # arriving from the street (guess)
COACH_DOOR = 11.5         # m between coach doors, two per 23 m coach (estimate)
TRAIN_HALF = 270.0        # m of train either side of the bridge (estimate)


@dataclass
class Station(Geometry):
    parts: list = field(default_factory=list)      # dict(name, kind, axis, rect)
    joins: list = field(default_factory=list)      # (part, part, segment)
    doors: list = field(default_factory=list)      # dict(name, exit, part, seg)
    faces: list = field(default_factory=list)      # dict(name, part, y, x0, x1)

    def __post_init__(self):
        n = len(self.parts)
        self.speed = np.array([STAIR_SPEED if p["kind"] == "stair" else 1.0 for p in self.parts])
        self.next_part = np.full((n, n), -1); self.gate = np.zeros((n, n, 4))
        near = [[] for _ in range(n)]
        for a, b, seg in self.joins:
            near[a].append((b, seg)); near[b].append((a, seg))
        for goal in range(n):                      # breadth-first outwards from each goal
            todo, seen = [goal], {goal}
            while todo:
                a = todo.pop(0)
                for b, seg in near[a]:
                    if b not in seen:
                        seen.add(b); todo.append(b)
                        self.next_part[b, goal] = a; self.gate[b, goal] = seg

    def locate(self, pos, old=None):
        """Index of the part each point is in; just outside keeps the old one."""
        r = self.floor
        x, y = pos[:, :1], pos[:, 1:]
        inside = (x >= r[:, 0]) & (x <= r[:, 2]) & (y >= r[:, 1]) & (y <= r[:, 3])
        out = inside.argmax(1)
        lost = ~inside.any(1)
        if lost.any():
            if old is None:
                dx = np.maximum(np.maximum(r[:, 0] - x, x - r[:, 2]), 0)
                dy = np.maximum(np.maximum(r[:, 1] - y, y - r[:, 3]), 0)
                out[lost] = (dx ** 2 + dy ** 2).argmin(1)[lost]
            else:
                out[lost] = old[lost]
        return out

    def route(self, pos, part, goal, goal_part, radius):
        """Unit vectors towards the next opening, or the goal if already in its part."""
        aim = goal.copy()
        m = np.flatnonzero(part != goal_part)
        if len(m):
            g = self.gate[part[m], goal_part[m]]
            nxt = self.floor[self.next_part[part[m], goal_part[m]]]
            r = radius[m] + 0.05
            vert = g[:, 0] == g[:, 2]              # opening runs along y, so people cross it in x
            beyond = np.where(vert, np.sign(nxt[:, 0] + nxt[:, 2] - 2 * g[:, 0]),
                              np.sign(nxt[:, 1] + nxt[:, 3] - 2 * g[:, 1])) * 0.3
            aim[m, 0] = np.where(vert, g[:, 0] + beyond, np.clip(pos[m, 0], g[:, 0] + r, g[:, 2] - r))
            aim[m, 1] = np.where(vert, np.clip(pos[m, 1], g[:, 1] + r, g[:, 3] - r), g[:, 1] + beyond)
        d = aim - pos
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def _walls(parts, openings):
    """Rectangle edges with the openings cut out."""
    out = []
    for p in parts:
        x0, y0, x1, y1 = p["rect"]
        for vert, at, lo, hi in ((0, y0, x0, x1), (0, y1, x0, x1), (1, x0, y0, y1), (1, x1, y0, y1)):
            cuts = sorted((s[vert], s[vert + 2]) for s in openings
                          if (s[0] == s[2]) == bool(vert) and abs(s[1 - vert] - at) < 1e-6
                          and s[vert] < hi and s[vert + 2] > lo)
            for a, b in cuts + [(hi, hi)]:
                if a - lo > 1e-6:
                    out.append((at, lo, at, a) if vert else (lo, at, a, at))
                lo = max(lo, b)
    return np.array(out, float)


def trichy():
    parts, joins, doors, faces, ix = [], [], [], [], {}

    def add(name, kind, axis, *rect):
        ix[name] = len(parts)
        parts.append(dict(name=name, kind=kind, axis=axis, rect=tuple(map(float, rect))))

    b0, b1 = T.BRIDGE
    add("Bridge", "deck", 1, b0, T.BRIDGE_Y[0], b1, T.BRIDGE_Y[1])
    for name, y, w in T.MAIN_FLIGHTS:
        add(name, "stair", 0, b1, y - w / 2, T.MAIN_FOOT, y + w / 2)
        joins.append((0, ix[name], (b1, y - w / 2, b1, y + w / 2)))
        doors.append(dict(name=name, exit="Main entrance", part=ix[name],
                          seg=(T.MAIN_FOOT, y - w / 2, T.MAIN_FOOT, y + w / 2)))
    foot, head, edge = T.WEST
    for name, face, y0, y1, x0, x1, y in T.PLATFORMS:
        w, e = T.WEST_WIDTH / 2, T.EAST_WIDTH / 2
        add(f"{name} west", "platform", 0, x0, y0, foot, y1)
        add(f"{name} west stairs", "stair", 0, foot, y - w, head, y + w)
        add(f"{name} landing", "landing", 0, head, y - w, edge, y + w)
        add(f"{name} east stairs", "stair", 0, b1, y - e, T.EAST[1], y + e)
        add(f"{name} east", "platform", 0, T.EAST[1], y0, x1, y1)
        for a, b, x, h in ((f"{name} west", f"{name} west stairs", foot, w),
                           (f"{name} west stairs", f"{name} landing", head, w),
                           (f"{name} landing", "Bridge", edge, w), ("Bridge", f"{name} east stairs", b1, e),
                           (f"{name} east stairs", f"{name} east", T.EAST[1], e)):
            joins.append((ix[a], ix[b], (x, y - h, x, y + h)))
        # P1 meets its track on the far side from the building; P8 on the side nearest the bridge.
        track = {"P1": (y1,), "P8": (y0,)}.get(name, (y0, y1))
        for f, at in zip([f for f in face if f], track):
            for side in ("west", "east"):
                r = parts[ix[f"{name} {side}"]]["rect"]
                faces.append(dict(name=f, part=ix[f"{name} {side}"], y=at, x0=r[0], x1=r[2]))
    for name, exit_, plat, side, x, at in T.STREET_DOORS:
        i = ix[f"{plat} {side}"]; r = parts[i]["rect"]; y = r[1] if at == "top" else r[3]
        doors.append(dict(name=name, exit=exit_, part=i,
                          seg=(x - T.EXIT_WIDTH / 2, y, x + T.EXIT_WIDTH / 2, y)))
    walls = _walls(parts, [j[2] for j in joins] + [d["seg"] for d in doors])
    return Station("trichy", T.LENGTH, T.WIDTH, np.array([p["rect"] for p in parts]), walls,
                   np.zeros((0, 3)), False, parts, joins, doors, faces)


def to_latlon(x, y):
    """Layout metres to latitude and longitude."""
    s, a, th = x - T.X_SHIFT, T.Y_SHIFT - y, np.radians(T.AXIS_DEG)
    e, n = s * np.cos(th) - a * np.sin(th), s * np.sin(th) + a * np.cos(th)
    return T.REF_LAT + n / 110600, T.REF_LON + e / (111320 * np.cos(np.radians(T.REF_LAT)))


def station_schedule(cfg, g, duration, rng):
    """Everyone who will appear, sorted by time.

    cfg.left  drives people leaving trains (each burst is one train arriving).
    cfg.right drives people coming in from the street.
    Columns: time, sign, x, y, speed, group, group size, offset x, y, goal x, y, goal part, door axis.
    """
    P, rows, gid = cfg.people, [], 0
    names = sorted({f["name"] for f in g.faces})
    inward = {p: (r["rect"][1] + r["rect"][3]) / 2 for p, r in enumerate(g.parts)}

    def coach(face, x=None):
        """A coach door on this platform face: point just inside the edge, and its part."""
        fs = [f for f in g.faces if f["name"] == face]
        mid = sum(T.BRIDGE) / 2
        if x is None:
            lo = max(min(f["x0"] for f in fs), mid - TRAIN_HALF); hi = min(max(f["x1"] for f in fs), mid + TRAIN_HALF)
            while True:                             # skip coaches that stop beside the stairs
                x = lo + COACH_DOOR * (0.5 + rng.integers(int((hi - lo) / COACH_DOOR)))
                if any(f["x0"] + 1 < x < f["x1"] - 1 for f in fs):
                    break
        f = next(f for f in fs if f["x0"] < x < f["x1"])
        return x, f["y"] + (0.4 if inward[f["part"]] > f["y"] else -0.4), f["part"]

    def door(exit_, part=None):
        """A street door: on the same platform half if there is one, else over the bridge."""
        ds = [d for d in g.doors if d["exit"] == exit_]
        here = [d for d in ds if d["part"] == part]
        if not here and exit_ == "Main entrance":
            here = [d for d in ds if g.parts[d["part"]]["kind"] == "stair"]
        ds = here or ds
        w = np.array([d["seg"][2] - d["seg"][0] + d["seg"][3] - d["seg"][1] for d in ds])
        d = ds[rng.choice(len(ds), p=w / w.sum())]; s = d["seg"]; u = rng.uniform(0.1, 0.9)
        return s[0] + u * (s[2] - s[0]), s[1] + u * (s[3] - s[1]), d["part"], float(s[0] == s[2])

    def group(t, sign, start, goal, along_y):
        nonlocal gid
        size = int(min(1 + rng.poisson(P.group_poisson_mean), P.group_max))
        off = shape("blob", size, rng)              # round, so it can turn corners
        v = max(rng.normal(P.speed_mean, P.speed_sd), 0.4)
        for o, s in zip(off, np.maximum(rng.normal(v, P.member_speed_sd, size), 0.3)):
            rows.append((t, sign, start[0], start[1], s, gid, size, *o, goal[0], goal[1], goal[2], along_y))
        gid += 1

    def off_train(t, face):
        x, y, part = coach(face)
        k = rng.choice(list(EXIT_SHARE), p=list(EXIT_SHARE.values()))
        goal = coach(rng.choice([n for n in names if n != face])) if k == "change" else door(k, part)
        group(t, 1, (x, y), goal, 0.0)

    def off_street(t):
        x, y, part = coach(rng.choice(names))
        k = rng.choice(list(ENTRY_SHARE), p=list(ENTRY_SHARE.values()))
        d = door(k, part)
        group(t, -1, d, (x, y, part), d[3])

    for rel, make, train in ((cfg.left, off_train, True), (cfg.right, off_street, False)):
        for t in rng.uniform(0, duration, rng.poisson(rel.trickle_groups_per_min * duration / 60)):
            make(t, rng.choice(names)) if train else make(t)
        for _ in range(rng.poisson(rel.bursts_per_min * duration / 60)):
            start, face = rng.uniform(0, duration), rng.choice(names)
            for t in start + rng.uniform(0, rel.burst_duration, rng.poisson(rel.burst_groups)):
                make(t, face) if train else make(t)
    a = np.array(rows, float).reshape(-1, 13)
    return a[np.argsort(a[:, 0], kind="stable")]


class StationSimulation(Simulation):
    by_heading = True         # here direction only says "off a train" or "in from the street"
    FIELDS = Simulation.FIELDS + ("goal", "goal_part", "part")

    def __init__(self, geom, cfg, seed=None):
        super().__init__(geom, cfg, seed)
        self.goal, self.goal_part, self.part = np.zeros((0, 2)), np.zeros(0, int), np.zeros(0, int)
        self.queue = np.zeros((0, 13)); self.tick = 0

    def _schedule(self, duration):
        return station_schedule(self.c, self.g, duration, self.rng)

    def _steer(self):
        self.part = self.g.locate(self.pos, self.part)
        e = self.g.route(self.pos, self.part, self.goal, self.goal_part, self.r)
        return e, self.v0 * self.g.speed[self.part]

    def _enter(self):
        self.tick += 1
        due = np.searchsorted(self.queue[:, 0], self.t, side="right")
        if not due or self.tick % 10:               # ten times a second is enough
            return
        q, size = self.queue[:min(due, 600)], self.c.people.diameter_mean + 0.05
        # Five spots along the door for each person; keep those with room, then fill in order.
        shift = np.array([0, .45, -.45, .9, -.9])
        spots = np.repeat(q[:, None, 2:4], 5, axis=1)
        spots[:, :, 0] += np.where(q[:, 12:] > 0, 0, shift); spots[:, :, 1] += np.where(q[:, 12:] > 0, shift, 0)
        flat = spots.reshape(-1, 2); r = self.g.floor[self.g.locate(flat)]
        flat = np.clip(flat, r[:, :2] + 0.22, r[:, 2:] - 0.22)
        free = cKDTree(self.pos).query(flat, distance_upper_bound=size)[0] >= size if len(self.pos) else np.ones(len(flat), bool)
        pos, idx = [], []
        for c in np.flatnonzero(free):
            i, p = c // 5, flat[c]
            if (idx and idx[-1] == i) or any((p[0] - o[0]) ** 2 + (p[1] - o[1]) ** 2 < size ** 2 for o in pos):
                continue
            pos.append(p); idx.append(i)
        if not idx:
            return
        q, pos = q[idx], np.array(pos)
        part, gp = self.g.locate(pos), q[:, 11].astype(int)
        e = self.g.route(pos, part, q[:, 9:11], gp, np.full(len(pos), .18))
        self.add(pos, 0.3 * e, q[:, 1], q[:, 4], q[:, 5], q[:, 6], q[:, 7:9])
        self.goal = np.vstack([self.goal, q[:, 9:11]])
        self.goal_part = np.append(self.goal_part, gp); self.part = np.append(self.part, part)
        self.queue = np.delete(self.queue, idx, axis=0)

    def _leavers(self):
        return (self.goal_part == self.part) & (((self.goal - self.pos) ** 2).sum(1) < 0.8 ** 2)
