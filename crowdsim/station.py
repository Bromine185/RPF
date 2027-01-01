"""A station on three levels: platforms, a footbridge above them and a subway below.

The floor is a set of rectangles ("parts") joined by openings. Each part says
which levels it touches, and people only meet others on a level they share, so
a platform can run on underneath the bridge. Everyone carries a goal point and
takes the quickest way there for them, allowing for the queues and crowds they
can see: those on their own platform, the bridge or the subway they are in.

What is simplified:
  * Seen from above. Stairs are flat floor with a slower walking speed, up slower than down.
  * People stand on escalators one behind another; escalators only go up (estimate).
  * People keep to the street door or coach they first chose, however crowded the way.
  * On and beside stairs, on the footbridge and in the subway, people keep left when others come the other way. Each stream
    takes a share of the width that matches its size. Real people do so less strictly: at Delhi Metro stairs
    41 to 80% took the left-hand flight (Goyal et al. 2019).
  * Trains do not stand at the platform; people appear at coach doors and
    boarding passengers disappear at their coach.
"""
import functools
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.special import erf
from . import trichy as T
from .geometry import Geometry
from .release import shape
from .sim import Simulation
from .validate import weidmann

GROUND, BRIDGE, SUBWAY = 1, 2, 4      # levels; a stair touches two, so its number is the sum
# Shares of level walking speed (1.34 m/s). Up: 0.61 m/s along the plan (Weidmann's mean of 58 studies,
# quoted in arXiv 0802.1620). Down: a tenth faster, as at Dadar (Shah et al. 2015) and in Delhi (Goyal et al. 2019).
STAIR_UP, STAIR_DOWN = 0.455, 0.50
ESCALATOR_GAP = 0.5       # m between riders (estimate), which carries about 54 people a minute
ESCALATOR_SPEED = 0.45    # m/s along the plan: 0.5 m/s up a 30 degree slope
LIFT_CYCLE, LIFT_OPEN = 60.0, 15.0    # s for a round trip, and that each door stays open (guess)
LIFT_ROOM = 13            # people in one lift (guess, a common size)
LIFT_WAIT = 40.0          # s people expect a lift to take when choosing a way
QUEUE_FLOW = 0.85         # people/s per metre of opening, when people judge a queue (Weidmann's stairs, second-hand)
QUEUE_REACH = 15.0        # m from an opening that people heading for it count as its queue (guess)
SLOWEST = 0.1             # people expect to keep at least this share of their speed in a crowd (guess)
SWITCH = 10.0             # s another way must save before people leave the one they are on (guess)
LANE_MIN = 0.8            # m kept free for the smaller stream where two meet, or half of a narrow way (guess)
RETHINK = 5               # s between looks at the crowd (guess)
WALK, STEP_FREE, RIDE = 0, 1, 2       # how a group gets about: quickest way, lifts only, escalators if it can
WAYS = (0.45, 0.05, 0.5)  # share of groups doing each (guess); step-free is wheelchairs, frail people, heavy bags
EXIT_SHARE = {"Main entrance": 0.7, "Second entry": 0.15, "change": 0.15}   # leaving a train (guess)
ENTRY_SHARE = {"Main entrance": 0.8, "Second entry": 0.2}                   # arriving from the street (guess)
COACH_DOOR = 11.5         # m between coach doors, two per 23 m coach (estimate)
TRAIN_HALF = 270.0        # m of train either side of the bridge (estimate)


@dataclass
class Station(Geometry):
    parts: list = field(default_factory=list)      # dict(name, kind, axis, rect, levels)
    joins: list = field(default_factory=list)      # (part, part, segment); an escalator is only entered from its first
    doors: list = field(default_factory=list)      # dict(name, exit, part, seg)
    faces: list = field(default_factory=list)      # dict(name, part, y, x0, x1)
    wall_levels: np.ndarray = None
    lifts: list = field(default_factory=list)      # dict(part, joins, walls), ground door first

    def __post_init__(self):
        n, kind = len(self.parts), np.array([p["kind"] for p in self.parts])
        self.kind, self.levels = kind, np.array([p["levels"] for p in self.parts])
        self.segs = np.array([s for *_, s in self.joins])
        self.mid = (self.segs[:, :2] + self.segs[:, 2:]) / 2
        # A step is going through a join into one of its two parts. No step goes down an escalator.
        self.steps = [(j, a, b) for j, (p, q, _) in enumerate(self.joins) for a, b in ((p, q), (q, p))
                      if not (kind[b] == "escalator" and b == p) and not (kind[a] == "escalator" and a == q)]
        m = len(self.steps)
        # climb[j]: the stair that join j is the top of, or -1. Walking a stair towards its top join is going up.
        # Levels in height order are SUBWAY, GROUND, BRIDGE; % SUBWAY makes them 0, 1, 2.
        self.climb = np.full(len(self.joins), -1)
        for p in np.flatnonzero(kind == "stair"):
            ends = [(self.levels[b if a == p else a] % SUBWAY, j) for j, (a, b, _) in enumerate(self.joins) if p in (a, b)]
            self.climb[max(ends)[1]] = p
        self.banned = [np.array([kind[b] in ban for _, _, b in self.steps]) for ban in (("lift",), ("stair", "escalator"), ("lift",))]
        J, A, B = np.array(self.steps).T
        self.leaving, self.step_of = A, np.full((len(self.joins), 2), -1)
        self.step_of[J, (B == np.array([q for _, q, _ in self.joins])[J]).astype(int)] = np.arange(m)
        # Free speed (m/s) across the part each step leaves, and people per second through its opening.
        self.pace = np.where(kind[A] == "escalator", ESCALATOR_SPEED, 1.3 * self.share(A, J))
        self.flow = QUEUE_FLOW * np.abs(self.segs[J, 2:] - self.segs[J, :2]).sum(1)
        self.flow[kind[B] == "escalator"] = ESCALATOR_SPEED / ESCALATOR_GAP
        self.flow[kind[B] == "lift"] = LIFT_ROOM / LIFT_CYCLE
        # Pairs of steps that can follow each other, crossing part B[s], and how far apart they are.
        self.after = np.array([(s, t) for s in range(m) for t in range(m) if A[t] == B[s] and J[t] != J[s]]).T
        s, t = self.after
        self.apart = np.maximum(np.linalg.norm(self.mid[J[s]] - self.mid[J[t]], axis=1), 0.1)
        self.times = [self.travel_times(way) for way in (WALK, STEP_FREE, RIDE)]
        # Zones people can see across: each platform, the halls, the bridge and the subway, with the ways off them.
        flat, near = ~np.isin(kind, ("stair", "escalator", "lift")), np.zeros((n, n), bool)
        for a, b, _ in self.joins:
            near[a, b] = near[b, a] = True
        zone = connected_components(csr_array(near & flat & flat[:, None]))[1]
        self.zone = np.where(flat, np.unique(np.where(flat, zone, zone[flat][0]), return_inverse=True)[1], -1)
        self.sees = [(self.zone == z) | (~flat & near[self.zone == z].any(0)) for z in range(self.zone.max() + 1)]
        self.near = near
        self.axis = np.array([p["axis"] for p in self.parts])
        # People keep left on stairs and in the passages beside stairs and escalators, from one end to the other: those who
        # turn back at the top would otherwise cut the corner and meet the others head-on. On the bridge and in the
        # subway they only do so between the openings, which are at the side.
        r, block = self.floor, np.isin(kind, ("stair", "escalator"))
        beside = (np.minimum(r[:, None, 2], r[:, 2]) - np.maximum(r[:, None, 0], r[:, 0]) > 0.1) \
            & (np.maximum(r[:, None, 1], r[:, 1]) - np.minimum(r[:, None, 3], r[:, 3]) < 0.4)
        self.keeps_left = (kind == "stair") | ((kind == "platform") & (beside & block & (self.levels[:, None] & self.levels > 0)).any(1))
        self.two_way = self.keeps_left | np.isin(kind, ("subway", "deck"))
        self.across = (self.floor[:, 2:] - self.floor[:, :2])[np.arange(n), 1 - self.axis]
        self.out = [[s for s, (_, a, _) in enumerate(self.steps) if a == p] for p in range(n)]
        self.into = [[s for s, (_, _, b) in enumerate(self.steps) if b == p] for p in range(n)]
        # For best(), per way and part: the steps out, their joins, openings, paces and next parts. Someone who needs a lift
        # but was pushed down into the subway, which has none, has to take the stairs.
        J, B = J.astype(int), B.astype(int)
        ok = [[np.array([s for s in out if not ban[s]] or out) for out in self.out] for ban in self.banned]
        self.ways_out = [[(s, J[s], self.segs[J[s], :2], self.segs[J[s], 2:], self.pace[s], B[s]) for s in way] for way in ok]
        self.ends = [(np.array(s, int), self.mid[J[s]]) for s in self.into]
        # Escalators run along x: (part, x of the foot, +1 or -1 for the way they run), and where riders get off.
        self.off = {b: [self.steps[s][2] for s in self.out[b]] for b in np.flatnonzero(kind == "escalator")}
        foot = {b: self.mid[self.steps[self.into[b][0]][0]][0] for b in self.off}
        self.belts = [(b, x, np.sign(self.mid[self.steps[self.out[b][0]][0]][0] - x)) for b, x in foot.items()]

    def share(self, part, gate):
        """Share of level walking speed for people in a part heading for a join."""
        return np.where(self.kind[part] != "stair", 1.0, np.where(self.climb[gate] == part, STAIR_UP, STAIR_DOWN))

    def travel_times(self, way, slow=1.0, wait=0.0):
        """Seconds from each step to each other, given the share of speed kept in each part and the wait for each
        step. To people who prefer to ride, an escalator is as good as level floor."""
        s, t = self.after
        over = self.leaving[t]
        pace = np.where(self.kind[over] == "escalator", 1.3, self.pace[t]) if way == RIDE else self.pace[t]
        w = self.apart / (pace * np.broadcast_to(slow, len(self.parts))[over]) + LIFT_WAIT * (self.kind[over] == "lift") \
            + np.broadcast_to(wait, len(self.steps))[t]
        ok = ~self.banned[way][t]
        return dijkstra(csr_array((w[ok], (s[ok], t[ok])), shape=(len(self.steps),) * 2))

    def locate(self, pos, levels=None):
        """Index of the part each point is in, or the nearest. Points under the bridge or over the
        subway need the levels saved with each person; without them the platform is assumed."""
        x, y = pos.T[:, :, None]
        x0, y0, x1, y1 = self.floor.T
        there = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if levels is not None:
            there &= np.asarray(levels)[:, None] == self.levels
        out = there.argmax(1)
        lost = np.flatnonzero(~there[np.arange(len(pos)), out])
        if len(lost):
            x, y = x[lost], y[lost]
            away = np.maximum(np.maximum(x0 - x, x - x1), 0) ** 2 + np.maximum(np.maximum(y0 - y, y - y1), 0) ** 2
            if levels is not None:
                away[np.asarray(levels)[lost, None] != self.levels] = np.inf
            out[lost] = away.argmin(1)
        return out

    def track(self, pos, part):
        """The part each person is in now, given the last one, and their position. They can only change
        part through a join; anyone who slips round the end of a wall is put back at its edge."""
        inside = lambda r, p: ((p >= r[..., :2]) & (p <= r[..., 2:])).all(-1)
        out, pos = part.copy(), pos.copy()
        for i in np.flatnonzero(~inside(self.floor[part], pos)):
            hit = np.flatnonzero(self.near[part[i]] & inside(self.floor, pos[i]))
            if len(hit):
                out[i] = hit[0]
            else:
                pos[i] = np.clip(pos[i], self.floor[part[i], :2] + 0.02, self.floor[part[i], 2:] - 0.02)
        return out, pos

    def best(self, pos, part, goal, goal_part, way, not_by=-1, times=None, wait=None, keep=-1):
        """Quickest way on for one person: (join or -1 if already there, next part, seconds left).
        times and wait are the travel times and the wait for each step as they see them; without them the
        station is empty. keep is the join they are heading for now, which they only leave to save SWITCH s."""
        if part == goal_part:
            return -1, part, np.linalg.norm(np.subtract(goal, pos)) / 1.3
        out, j, lo, hi, pace, to = self.ways_out[way][part]
        if not_by >= 0 and (other := j != not_by).any():
            out, j, lo, hi, pace, to = (a[other] for a in (out, j, lo, hi, pace, to))
        end, mid = self.ends[goal_part]
        d = np.minimum(np.maximum(pos, lo), hi) - pos
        there = np.sqrt((d * d).sum(1)) / pace
        if wait is not None:
            there = np.maximum(there, wait[out])           # a queue moves on while you walk up to it
        d = mid - goal
        last = np.sqrt((d * d).sum(1)) / 1.3
        cost = there + ((self.times[way] if times is None else times)[out[:, None], end] + last).min(1)
        k = (cost - SWITCH * (j == keep)).argmin()
        return j[k], to[k], cost[k]

    def heading(self, part, at, to):
        """+1 or -1: which way along a stair, the bridge or the subway someone goes from one point to another."""
        i, ax = np.arange(len(part)), self.axis[part]
        return np.where(to[i, ax] > at[i, ax], 1, -1)

    def lane(self, part, way, share):
        """Edges, across a stair, the bridge or the subway, of the left-hand share of it that people going this way use."""
        i, ax = np.arange(len(part)), self.axis[part]
        lo, hi = self.floor[part, 1 - ax], self.floor[part, 3 - ax]
        w = (hi - lo) * share[part, (way > 0).astype(int)]
        low = (way > 0) == (ax == 0)                   # seen from above with y down, left of +x is -y
        return np.where(low, lo, hi - w), np.where(low, lo + w, hi)

    def route(self, pos, goal, gate, into, radius, part=None, share=None):
        """Unit vectors towards each person's next opening, or their goal if it is in this part.
        share[p] is the part of the width that people going (-1, +1) along part p may use."""
        aim = goal.copy()
        m = np.flatnonzero(gate >= 0)
        if len(m):
            g, nxt, r = self.segs[gate[m]], self.floor[into[m]], radius[m] + 0.05
            vert = g[:, 0] == g[:, 2]              # opening runs along y, so people cross it in x
            beyond = np.where(vert, np.sign(nxt[:, 0] + nxt[:, 2] - 2 * g[:, 0]),
                              np.sign(nxt[:, 1] + nxt[:, 3] - 2 * g[:, 1])) * 0.3
            # Until lined up, aim just in front of the opening: aiming through it from along the wall
            # it is in would lead people round its corner and behind the wall.
            along, lo, hi = np.where(vert, pos[m, 1], pos[m, 0]), np.where(vert, g[:, 1], g[:, 0]), np.where(vert, g[:, 3], g[:, 2])
            if share is not None:                      # go on and off stairs, and round them, by the left-hand lane
                stair = np.where(self.kind[part[m]] == "stair", part[m], into[m])
                stair = np.where((self.kind[stair] != "stair") & self.keeps_left[part[m]], part[m], stair)
                k = np.flatnonzero(self.keeps_left[stair])
                on, off = self.mid[gate[m[k]]], (self.floor[stair[k], :2] + self.floor[stair[k], 2:]) / 2
                leaving = part[m[k]] == stair[k]
                left, right = self.lane(stair[k], self.heading(stair[k], on, off) * np.where(leaving, -1, 1), share)
                left, right = np.maximum(left, lo[k]), np.minimum(right, hi[k])
                k, left, right = (a[right - left > LANE_MIN - 0.01] for a in (k, left, right))     # an opening can miss the lane
                lo[k], hi[k] = left, right
            beyond = np.where((along > lo + r - 0.15) & (along < hi - r + 0.15), beyond, -beyond)
            across = np.clip(along, lo + r, hi - r)
            aim[m, 0] = np.where(vert, g[:, 0] + beyond, across)
            aim[m, 1] = np.where(vert, across, g[:, 1] + beyond)
            if share is not None:                      # and stay in it until near the way out, or level with it if it is at the side
                ax = self.axis[part[m]]
                far = np.where(vert == (ax == 0), np.abs(self.mid[gate[m]] - pos[m])[np.arange(len(m)), ax] > 2,
                               (along < lo - 0.1) | (along > hi + 0.1))
                k = m[far & self.two_way[part[m]]]
                way = self.heading(part[k], pos[k], self.mid[gate[k]])
                lo, hi = self.lane(part[k], way, share)
                k, way, lo, hi = (a[hi - lo < self.across[part[k]] - 1e-6] for a in (k, way, lo, hi))    # two streams only
                ax = self.axis[part[k]]
                aim[k, ax] = pos[k, ax] + 2 * way
                aim[k, 1 - ax] = np.clip(pos[k, 1 - ax], lo + radius[k], hi - radius[k])
        d = aim - pos
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def lift_doors(self, t):
        """(seconds until the ground door shuts, the same for the bridge door) per lift; 0 = shut."""
        at = (t + 7.0 * np.arange(len(self.lifts))) % LIFT_CYCLE       # not all in step
        left = np.stack([LIFT_OPEN - at, LIFT_CYCLE / 2 + LIFT_OPEN - at], 1)
        return np.where((left > 0) & (left <= LIFT_OPEN), left, 0.0)

    def kernel_share(self, pts, R, levels=None):
        if levels is None:
            return super().kernel_share(pts, R)
        c = np.zeros(len(pts))
        for v in np.unique(levels):
            m, (x0, y0, x1, y1) = levels == v, self.floor[(self.levels & v) > 0].T
            x, y, far = pts[m, :1], pts[m, 1:], 6 * R           # erf(6) is exactly 1, so parts further away add nothing
            i, k = np.nonzero((x > x0 - far) & (x < x1 + far) & (y > y0 - far) & (y < y1 + far))
            x, y = x[i, 0], y[i, 0]
            c[m] = np.bincount(i, 0.25 * (erf((x1[k] - x) / R) + erf((x - x0[k]) / R)) * (erf((y1[k] - y) / R) + erf((y - y0[k]) / R)), m.sum())
        return np.maximum(c, 0.05)


def _walls(parts, openings):
    """Rectangle edges with the openings cut out, and the levels each belongs to."""
    out, levels = [], []
    for p in parts:
        x0, y0, x1, y1 = p["rect"]
        for vert, at, lo, hi in ((0, y0, x0, x1), (0, y1, x0, x1), (1, x0, y0, y1), (1, x1, y0, y1)):
            cuts = sorted((s[vert], s[vert + 2]) for s in openings
                          if (s[0] == s[2]) == bool(vert) and abs(s[1 - vert] - at) < 1e-6
                          and s[vert] < hi and s[vert + 2] > lo)
            for a, b in cuts + [(hi, hi)]:
                if a - lo > 1e-6:
                    out.append((at, lo, at, a) if vert else (lo, at, a, at)); levels.append(p["levels"])
                lo = max(lo, b)
    return np.array(out, float), np.array(levels)


def _strips(stretches, blocks, narrowest=1.2):
    """Cut a platform into columns of rectangles that go round the blocks (stairs and lifts)."""
    cuts = sorted({x for s in stretches + blocks for x in s[:2]})
    for a, b in zip(cuts, cuts[1:]):
        y0, y1 = next(s[2:] for s in stretches if s[0] <= a and b <= s[1])
        column = []
        for _, _, lo, hi in sorted((k for k in blocks if k[0] <= a and b <= k[1]), key=lambda k: k[2]) + [(0, 0, y1, y1)]:
            if min(lo, y1) - y0 >= narrowest:
                column.append((a, y0, b, min(lo, y1)))
            y0 = max(y0, hi)
        yield column


@functools.lru_cache(maxsize=1)                # nothing changes a layout, so every run can share it
def trichy():
    parts, joins, doors, faces, ix = [], [], [], [], {}

    def add(name, kind, axis, levels, *rect):
        ix[name] = len(parts)
        parts.append(dict(name=name, kind=kind, axis=axis, levels=levels, rect=tuple(map(float, rect))))

    def join(a, b, *seg):
        joins.append((ix[a], ix[b], tuple(map(float, seg))))

    def ground(place, x, y):
        """Name of the ground-level part of a platform at a point."""
        return next(p["name"] for p in parts if p["kind"] == "platform" and p["name"].startswith(place + ",")
                    and p["rect"][0] <= x <= p["rect"][2] and p["rect"][1] <= y <= p["rect"][3])

    b0, b1 = T.BRIDGE
    w, e, s = T.ESCALATOR_WIDTH / 2, T.EAST_WIDTH / 2, T.ESCALATOR_SHIFT
    # Ways out of the subway: name, kind, platform, y, half width, x of foot and head.
    rises = [(f"{n} subway stairs", "stair", n, y, wide / 2, side) for n, (y, wide, side) in T.SUBWAY_STAIRS.items()]
    rises += [(f"{n} subway escalator", "escalator", n, y, w, side) for n, (y, side) in T.SUBWAY_ESCALATORS.items()]
    rises = [(*r[:5], T.SUBWAY[r[5] > 0], T.SUBWAY[r[5] > 0] + r[5] * T.SUBWAY_RUN) for r in rises]
    for name, stretches in T.PLATFORMS.items():
        y, c = T.STAIR_Y[name], T.CASING
        lift = next(k for n, k, *_ in T.LIFTS if n == name)
        blocks = [(*T.ESCALATOR, y + s - w - c, y + s + w + c), (b1, T.EAST_FOOT, y - e - c, y + e + c),
                  (lift[0] - c, lift[2] + c, lift[1] - c, lift[3])]      # flush on the side of its door
        blocks += [(min(foot, head), max(foot, head), at - half - c, at + half + c)
                   for _, _, n, at, half, foot, head in rises if n == name]
        before = []
        for column in _strips(stretches, blocks):
            now = []
            for i, r in enumerate(column):
                side = "" if len(column) == 1 else (" upper", " lower")[i]
                now.append(f"{name}, {r[0]:g} to {r[2]:g} m{side}"); add(now[-1], "platform", 0, GROUND, *r)
            for a in before:
                for b in now:
                    p, q = parts[ix[a]]["rect"], parts[ix[b]]["rect"]
                    lo, hi = max(p[1], q[1]), min(p[3], q[3])
                    if hi - lo > 0.8:
                        join(a, b, q[0], lo, q[0], hi)
            before = now
    for name, rect in T.HALL:
        add(name, "hall", 0, GROUND, *rect)
    (hall, h), (foyer, f) = T.HALL
    join(hall, foyer, f[0], f[1], f[2], f[1])

    # Bridge level. Stairs and escalators come before the deck and subway, so locate() prefers them.
    for name, y in T.STAIR_Y.items():
        foot, head = T.ESCALATOR
        add(f"{name} escalator", "escalator", 0, GROUND | BRIDGE, foot, y + s - w, head, y + s + w)
        add(f"{name} landing", "landing", 0, BRIDGE, head, y + T.LANDING_Y[0], b0, y + T.LANDING_Y[1])
        add(f"{name} stairs", "stair", 0, GROUND | BRIDGE, b1, y - e, T.EAST_FOOT, y + e)
    add("Main escalator", "escalator", 0, GROUND | BRIDGE, b1, T.MAIN_ESCALATOR_Y - w, T.MAIN_FOOT, T.MAIN_ESCALATOR_Y + w)
    add("Main stairs", "stair", 0, GROUND | BRIDGE, b1, T.MAIN_STAIRS_Y - e, T.MAIN_FOOT, T.MAIN_STAIRS_Y + e)
    for name, cabin, *_ in T.LIFTS:
        add(f"{name} lift", "lift", 1, GROUND | BRIDGE, *cabin)
    add("Bridge", "deck", 1, BRIDGE, b0, T.BRIDGE_Y[0], b1, T.BRIDGE_Y[1])
    for name, y in T.STAIR_Y.items():
        foot, head = T.ESCALATOR
        join(ground(name, foot - 0.1, y + s), f"{name} escalator", foot, y + s - w, foot, y + s + w)
        join(f"{name} escalator", f"{name} landing", head, y + s - w, head, y + s + w)
        join(f"{name} landing", "Bridge", b0, y + T.LANDING_Y[0], b0, y + T.LANDING_Y[1])
        join("Bridge", f"{name} stairs", b1, y - e, b1, y + e)
        join(f"{name} stairs", ground(name, T.EAST_FOOT + 0.1, y), T.EAST_FOOT, y - e, T.EAST_FOOT, y + e)
    y = T.MAIN_ESCALATOR_Y
    join(foyer, "Main escalator", T.MAIN_FOOT, y - w, T.MAIN_FOOT, y + w); join("Main escalator", "Bridge", b1, y - w, b1, y + w)
    y = T.MAIN_STAIRS_Y
    join(foyer, "Main stairs", T.MAIN_FOOT, y - e, T.MAIN_FOOT, y + e); join("Main stairs", "Bridge", b1, y - e, b1, y + e)
    lifts = []
    for name, cabin, low, high in T.LIFTS:
        x, y = (low[0] + low[2]) / 2, low[1]
        join(hall if name == "Main" else ground(name, x, y + 0.1), f"{name} lift", *low)
        join(f"{name} lift", "Bridge" if name in ("Main", "P8") else f"{name} landing", *high)
        lifts.append(dict(part=ix[f"{name} lift"], joins=(len(joins) - 2, len(joins) - 1)))

    # Subway level.
    for name, kind, _, y, half, foot, head in rises:
        add(name, kind, 0, GROUND | SUBWAY, min(foot, head), y - half, max(foot, head), y + half)
    ys = [y for y, *_ in T.SUBWAY_STAIRS.values()]
    add("Subway", "subway", 1, SUBWAY, T.SUBWAY[0], ys[0] - 1.5, T.SUBWAY[1], ys[-1] + 1.5)
    for name, _, place, y, half, foot, head in rises:
        join("Subway", name, foot, y - half, foot, y + half)
        join(name, ground(place, head + 0.1 * np.sign(head - foot), y), head, y - half, head, y + half)

    for f, place, edge, lo, hi in T.FACES:
        for p in [p for p in parts if p["kind"] == "platform" and p["name"].startswith(place + ",")]:
            r = p["rect"]; mid = (r[0] + r[2]) / 2
            at = next(k[2 if edge == "top" else 3] for k in T.PLATFORMS[place] if k[0] <= mid <= k[1])
            if r[1 if edge == "top" else 3] == at and min(r[2], hi) > max(r[0], lo):
                faces.append(dict(name=f, part=ix[p["name"]], y=at, x0=max(r[0], lo), x1=min(r[2], hi)))
    for name, exit_, place, x, width, edge in T.STREET_DOORS:
        i = ix[place] if place in ix else next(ix[p["name"]] for p in (parts if edge == "top" else parts[::-1])
                                               if p["kind"] == "platform" and p["name"].startswith(place + ",")
                                               and p["rect"][0] <= x <= p["rect"][2])
        r = parts[i]["rect"]; y = r[1] if edge == "top" else r[3]
        doors.append(dict(name=name, exit=exit_, part=i, seg=(x - width / 2, y, x + width / 2, y)))
    # Street doors stay solid: people appear just inside and leave just before them, so a crowd
    # cannot push anyone out of the station.
    walls, levels = _walls(parts, [j[2] for j in joins])
    for k in lifts:                                # shut lift doors are walls too; the simulation opens them
        k["walls"] = (len(walls), len(walls) + 1)
        walls = np.vstack([walls, [joins[j][2] for j in k["joins"]]]); levels = np.append(levels, [GROUND, BRIDGE])
    # Someone in a lift touches both levels, so both doors hold them in.
    return Station("trichy", T.LENGTH, T.WIDTH, np.array([p["rect"] for p in parts]), walls,
                   np.zeros((0, 3)), False, parts, joins, doors, faces, levels, lifts)


def to_latlon(x, y):
    """Layout metres to latitude and longitude."""
    s, a, th = x - T.X_SHIFT, T.Y_SHIFT - y, np.radians(T.AXIS_DEG)
    e, n = s * np.cos(th) - a * np.sin(th), s * np.sin(th) + a * np.cos(th)
    return T.REF_LAT + n / 110600, T.REF_LON + e / (111320 * np.cos(np.radians(T.REF_LAT)))


def station_schedule(cfg, g, duration, rng):
    """Everyone who will appear, sorted by time.

    cfg.left  drives people leaving trains (each burst is one train arriving).
    cfg.right drives people coming in from the street.
    Columns: time, sign, x, y, speed, group, group size, offset x, y, goal x, y, goal part, door axis,
    start part, way of getting about (WALK, STEP_FREE or RIDE).
    """
    P, rows, gid = cfg.people, [], 0
    names = sorted({f["name"] for f in g.faces})
    inward = {p: (r["rect"][1] + r["rect"][3]) / 2 for p, r in enumerate(g.parts)}

    def coach(face):
        """A coach door on this platform face: point just inside the edge, and its part."""
        fs = [f for f in g.faces if f["name"] == face]
        mid = sum(T.BRIDGE) / 2
        lo = max(min(f["x0"] for f in fs), mid - TRAIN_HALF); hi = min(max(f["x1"] for f in fs), mid + TRAIN_HALF)
        while True:                                 # skip coaches where the stairs leave no platform
            x = lo + COACH_DOOR * (0.5 + rng.integers(int((hi - lo) / COACH_DOOR)))
            f = next((f for f in fs if f["x0"] + 0.3 < x < f["x1"] - 0.3), None)
            if f:
                return x, f["y"] + (0.4 if inward[f["part"]] > f["y"] else -0.4), f["part"]

    def at_door(d):
        s, u = d["seg"], rng.uniform(0.1, 0.9)
        return s[0] + u * (s[2] - s[0]), s[1] + u * (s[3] - s[1]), d["part"]

    def group(t, sign, start, goal, along_y, way):
        nonlocal gid
        size = int(min(1 + rng.poisson(P.group_poisson_mean), P.group_max))
        off = shape("blob", size, rng)              # round, so it can turn corners
        v = max(rng.normal(P.speed_mean, P.speed_sd), 0.4)
        for o, s in zip(off, np.maximum(rng.normal(v, P.member_speed_sd, size), 0.3)):
            rows.append((t, sign, start[0], start[1], s, gid, size, *o, *goal, along_y, start[2], way))
        gid += 1

    def off_train(t, face):
        start, way = coach(face), rng.choice(3, p=WAYS)
        k = rng.choice(list(EXIT_SHARE), p=list(EXIT_SHARE.values()))
        if k == "change":
            goal = coach(rng.choice([n for n in names if n != face]))
        else:                                       # the street door that is quickest to reach
            goal = min((at_door(d) for d in g.doors if d["exit"] == k),
                       key=lambda q: g.best(start[:2], start[2], q[:2], q[2], way)[2])
        group(t, 1, start, goal, 0.0, way)

    def off_street(t):
        goal = coach(rng.choice(names))
        k = rng.choice(list(ENTRY_SHARE), p=list(ENTRY_SHARE.values()))
        ds = [d for d in g.doors if d["exit"] == k]
        w = np.array([d["seg"][2] - d["seg"][0] + d["seg"][3] - d["seg"][1] for d in ds])
        d = ds[rng.choice(len(ds), p=w / w.sum())]
        group(t, -1, at_door(d), goal, float(d["seg"][0] == d["seg"][2]), rng.choice(3, p=WAYS))

    for rel, make, train in ((cfg.left, off_train, True), (cfg.right, off_street, False)):
        for t in rng.uniform(0, duration, rng.poisson(rel.trickle_groups_per_min * duration / 60)):
            make(t, rng.choice(names)) if train else make(t)
        n = rng.poisson(rel.bursts_per_min * duration / 60)
        for k in range(n + int(rel.trains)):
            start, face = rng.uniform(0, duration if k < n else min(duration, 60)), rng.choice(names)
            for t in start + rng.uniform(0, rel.burst_duration, rng.poisson(rel.burst_groups)):
                make(t, face) if train else make(t)
    a = np.array(rows, float).reshape(-1, 15)
    return a[np.argsort(a[:, 0], kind="stable")]


class StationSimulation(Simulation):
    by_heading = True         # here direction only says "off a train" or "in from the street"
    FIELDS = Simulation.FIELDS + ("goal", "goal_part", "part", "gate", "into", "way")

    def __init__(self, geom, cfg, seed=None):
        super().__init__(geom, cfg, seed)
        self.goal = np.zeros((0, 2))
        self.goal_part, self.part, self.gate, self.into, self.way = (np.zeros(0, int) for _ in range(5))
        self.queue = np.zeros((0, 15)); self.tick = self.looks = 0
        self.wait = np.zeros(len(geom.steps)); self.seen = None       # nobody to wait for yet
        self.share, self.streams = np.ones((len(geom.parts), 2)), np.zeros((len(geom.parts), 2))

    def _schedule(self, duration):
        return station_schedule(self.c, self.g, duration, self.rng)

    def place(self, pos, vel, direction, v0, gid, gsize, part, goal, goal_part, way=WALK, off=None):
        """add(), plus where each person is and where they are going."""
        way = np.broadcast_to(way, len(pos))
        self.add(pos, vel, direction, v0, gid, gsize, off)
        on = [self._best(*a) for a in zip(pos, part, goal, goal_part, way)]
        self.goal = np.vstack([self.goal, goal]); self.goal_part = np.append(self.goal_part, goal_part).astype(int)
        self.part = np.append(self.part, part).astype(int); self.way = np.append(self.way, way).astype(int)
        self.gate = np.append(self.gate, [o[0] for o in on]).astype(int); self.into = np.append(self.into, [o[1] for o in on]).astype(int)

    def _best(self, pos, part, goal, goal_part, way, not_by=-1, wait=None, keep=-1):
        """The quickest way on, given the crowds this person can see."""
        z = self.g.zone[part]
        if self.seen is None or z < 0:
            return self.g.best(pos, part, goal, goal_part, way, not_by)
        return self.g.best(pos, part, goal, goal_part, way, not_by, self.seen[z][way], self.wait if wait is None else wait, keep)

    def _look_around(self):
        """Once a second: count the queues, and let a fifth of the people think again about their way."""
        g, going = self.g, np.flatnonzero(self.gate >= 0)
        q = np.array([q for _, q, _ in g.joins])
        step = g.step_of[self.gate[going], (self.into[going] == q[self.gate[going]]).astype(int)]
        s = g.segs[self.gate[going]]
        away = np.linalg.norm(np.clip(self.pos[going], s[:, :2], s[:, 2:]) - self.pos[going], axis=1)
        order = np.lexsort((away, step)); order = order[away[order] < QUEUE_REACH]
        queue = np.bincount(step[order], minlength=len(g.steps))
        ahead = np.zeros(len(going)); ahead[order] = np.arange(len(order)) - (np.cumsum(queue) - queue)[step[order]]
        self.wait = queue / g.flow
        # How many go each way along each stair, the bridge and the subway, on it or about to step on, sets each side's share.
        part, into, gate = self.part[going], self.into[going], self.gate[going]
        near = g.keeps_left[into] & (away < QUEUE_REACH)
        p = np.concatenate([part[g.two_way[part]], into[near]])
        on = np.concatenate([self.pos[going][g.two_way[part]], g.mid[gate[near]]])
        to = np.concatenate([g.mid[gate[g.two_way[part]]], (g.floor[into[near], :2] + g.floor[into[near], 2:]) / 2])
        n = np.zeros((len(g.parts), 2)); np.add.at(n, (p, (g.heading(p, on, to) > 0).astype(int)), 1)
        self.streams = n = 0.8 * self.streams + 0.2 * n             # so a gap in one stream does not close its lane
        least = np.minimum(LANE_MIN / g.across, 0.5)[:, None]
        self.share = np.where(n[:, ::-1] < 0.2, 1.0, np.clip(n / np.maximum(n.sum(1, keepdims=True), 0.1), least, 1 - least))
        if self.looks % RETHINK == 0:
            area = (g.floor[:, 2] - g.floor[:, 0]) * (g.floor[:, 3] - g.floor[:, 1])
            crowd = np.clip(np.bincount(self.part, minlength=len(g.parts)) / area, 0.01, 5.39)
            slow = np.where(np.isin(g.kind, ("escalator", "lift")), 1.0, np.clip(weidmann(crowd, 1.0), SLOWEST, 1))
            self.seen = [[g.travel_times(way, np.where(see, slow, 1.0), np.where(g.zone[g.leaving] == z, self.wait, 0.0))
                          for way in (WALK, STEP_FREE, RIDE)] for z, see in enumerate(g.sees)]
        for k in np.flatnonzero((self.id[going] % RETHINK == self.looks % RETHINK) & (g.zone[self.part[going]] >= 0)):
            i, wait = going[k], self.wait.copy()
            wait[step[k]] = ahead[k] / g.flow[step[k]] if away[k] < QUEUE_REACH else wait[step[k]]
            self.gate[i], self.into[i], _ = self._best(self.pos[i], self.part[i], self.goal[i], self.goal_part[i], self.way[i],
                                                       wait=wait, keep=self.gate[i])
        self.looks += 1

    def _neighbours(self):
        old = self._pairs
        pairs = super()._neighbours()
        if pairs is not old:                        # drop pairs on different levels
            v = self.g.levels[self.part]
            self._pairs = pairs = pairs[(v[pairs[:, 0]] & v[pairs[:, 1]]) > 0]
        return pairs

    def _near_walls(self):
        """(wall numbers, people), one entry for each person close to a wall on their level."""
        if self._wall_ref is not self._ref:
            self._wall_ref, W, (x, y) = self._ref, self.g.walls, self.pos.T
            lo, hi = np.minimum(W[:, :2], W[:, 2:]) - 1.4, np.maximum(W[:, :2], W[:, 2:]) + 1.4
            near = (x > lo[:, :1]) & (x < hi[:, :1]) & (y > lo[:, 1:]) & (y < hi[:, 1:])
            self._wall_near = np.nonzero(near & ((self.g.levels[self.part] & self.g.wall_levels[:, None]) > 0))
        w, who = self._wall_near
        shut = np.ones(len(self.g.walls), bool)
        for lift, left in zip(self.g.lifts, self.g.lift_doors(self.t)):
            shut[list(lift["walls"])] = left == 0
        return w[shut[w]], who[shut[w]]

    def _wall_forces(self, f):
        """The same forces as in Simulation, for all walls at once: a station has hundreds."""
        F, (w, who) = self.c.forces, self._near_walls()
        a, s, p = self.g.walls[w, :2], self.g.walls[w, 2:] - self.g.walls[w, :2], self.pos[who]
        u = np.clip(((p - a) * s).sum(1) / (s ** 2).sum(1), 0, 1)
        d = p - a - u[:, None] * s
        dist = np.sqrt((d ** 2).sum(1)) + 1e-9
        c = dist < 1.0
        who, d, dist = who[c], d[c], dist[c]
        nv, ov, v = d / dist[:, None], np.maximum(self.r[who] - dist, 0), self.vel[who]
        tang = v - (v * nv).sum(1)[:, None] * nv
        push = (F.A * np.exp((self.r[who] - dist) / F.B) + F.k * ov)[:, None] * nv - (F.kappa * ov)[:, None] * tang
        for q in (0, 1):
            f[:, q] += np.bincount(who, push[:, q], len(f))

    def _step_on(self, was):
        """One person at a time steps on an escalator, once the last rider is clear; the rest wait at the foot."""
        g = self.g
        for b, foot, up in g.belts:
            on = self.part == b
            new = np.flatnonzero(on & (was != b))
            if len(new):
                far = (self.pos[:, 0] - foot) * up
                new = new[np.argsort(-far[new])]
                back = new[int(far[on & (was == b)].min(initial=9.0) >= ESCALATOR_GAP):]
                self.part[back] = was[back]
                self.pos[back] = np.clip(self.pos[back], g.floor[was[back], :2] + 0.02, g.floor[was[back], 2:] - 0.02)

    def acceleration(self):
        """An escalator carries its riders in single file, whoever pushes. They only wait for someone in the way."""
        a, g = super().acceleration(), self.g
        for b, foot, up in g.belts:
            on = np.flatnonzero(self.part == b)
            if not len(on):
                continue
            on = on[np.argsort(-self.pos[on, 0] * up)]                          # front rider first
            off = self.pos[np.isin(self.part, g.off[b])] - self.pos[on[0]]      # people where they get off
            clear = ESCALATOR_GAP * 0.7
            blocked = ((off[:, 0] * up > 0) & ((off ** 2).sum(1) < clear ** 2)).any()
            held = np.append(blocked, -np.diff(self.pos[on, 0] * up) < clear)
            held = np.logical_and.accumulate(held) if blocked else np.zeros(len(on), bool)
            y = (g.floor[b, 1] + g.floor[b, 3]) / 2
            want = np.column_stack([np.where(held, 0, up * ESCALATOR_SPEED), (y - self.pos[on, 1]) / 0.5])
            a[on] = (want - self.vel[on]) / self.c.dt
        return a

    def _steer(self):
        g, was = self.g, self.part
        self.part, self.pos = g.track(self.pos, was)
        self._step_on(was)
        for i in np.flatnonzero(self.part != was):
            back = self.gate[i] if self.part[i] == self.into[i] else -1        # do not turn round in a doorway
            self.gate[i], self.into[i], _ = self._best(self.pos[i], self.part[i], self.goal[i], self.goal_part[i], self.way[i], back)
        if self.t >= self.looks:
            self._look_around()
        speed = self.v0 * g.share(self.part, self.gate)
        for lift, left in zip(g.lifts, g.lift_doors(self.t)):
            aboard = self.part == lift["part"]
            for j, open_for in zip(lift["joins"], left):
                wants = self.gate == j
                if not open_for:
                    speed[wants & aboard] = 0
                queue = np.flatnonzero(wants & ~aboard)
                away = np.linalg.norm(self.pos[queue] - g.mid[j], axis=1)
                room = LIFT_ROOM - aboard.sum() if open_for > 4 and not (wants & aboard).any() else 0
                order = np.argsort(away)
                held = order[max(room, 0):]
                speed[queue[held[away[held] < 1.5]]] = 0
        return g.route(self.pos, self.goal, self.gate, self.into, self.r, self.part, self.share), speed

    def _enter(self):
        self.tick += 1
        due = np.searchsorted(self.queue[:, 0], self.t, side="right")
        if not due or self.tick % 10:               # ten times a second is enough
            return
        q, size = self.queue[:min(due, 600)], self.c.people.diameter_mean + 0.05
        # Five spots along the door for each person; keep those with room, then fill in order.
        shift = np.array([0, .45, -.45, .9, -.9])
        spots = np.repeat(q[:, None, 2:4], 5, axis=1)
        spots[:, :, 0] += np.where(q[:, 12:13] > 0, 0, shift); spots[:, :, 1] += np.where(q[:, 12:13] > 0, shift, 0)
        r = self.g.floor[q[:, 13].astype(int)][:, None]
        flat = np.clip(spots, r[..., :2] + 0.22, r[..., 2:] - 0.22).reshape(-1, 2)
        ground = self.pos[(self.g.levels[self.part] & GROUND) > 0]      # everyone comes in at ground level
        free = cKDTree(ground).query(flat, distance_upper_bound=size)[0] >= size if len(ground) else np.ones(len(flat), bool)
        pos, idx = [], []
        for c in np.flatnonzero(free):
            i, p = c // 5, flat[c]
            if (idx and idx[-1] == i) or any((p[0] - o[0]) ** 2 + (p[1] - o[1]) ** 2 < size ** 2 for o in pos):
                continue
            pos.append(p); idx.append(i)
        if not idx:
            return
        q, pos = q[idx], np.array(pos)
        self.place(pos, np.zeros((len(pos), 2)), q[:, 1], q[:, 4], q[:, 5], q[:, 6], q[:, 13].astype(int),
                   q[:, 9:11], q[:, 11].astype(int), q[:, 14].astype(int), q[:, 7:9])
        self.queue = np.delete(self.queue, idx, axis=0)

    def _leavers(self):
        return (self.goal_part == self.part) & (((self.goal - self.pos) ** 2).sum(1) < 0.8 ** 2)

    def frame(self):
        return np.column_stack([super().frame(), self.g.levels[self.part]])
