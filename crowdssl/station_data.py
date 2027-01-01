"""Saved station runs -> crowds per square metre, kept in memory as lists of occupied cells.

Most of the station is empty at any moment, so a run takes about 1 MB instead of 250. The floor has three
layers (ground, bridge, subway) seen from above; stairs and lifts are in the layer they lead to. Needs no PyTorch.
"""
import functools, glob, io, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from crowdsim.engine import make_config, make_layout, new_run, random_settings
from crowdsim.station import ESCALATOR_GAP, ESCALATOR_SPEED, LIFT_CYCLE, LIFT_ROOM, LIFT_WAIT, RIDE, STAIR_DOWN, STAIR_UP, STEP_FREE, WALK
from .data import NEVER, PATCH, STEP, config_of

X0, LENGTH, WIDTH = 164, 544, 168       # m. Trains stop inside this stretch, so nobody walks beyond it
LAYER = np.array([-1, 0, 1, 1, 2, 2])   # levels saved with each person -> layer
LAYERS, CELL = 3, 2                     # CELL: m, the squares the models see
FLOW, STAIR_FLOW = 1.2, 0.9             # people/s per metre of opening: the most seen in training runs, either way together
EAST, WEST, SOUTH, NORTH, LINK, LEAVE = range(6)        # ways out of a cell; LINK is a door to another layer
BACK = np.array([WEST, EAST, NORTH, SOUTH, LINK])       # the way back
FIELDS = ("ptr", "cell", "people", "net", "mx", "my", "due", "onset", "seed")


def split_of(seed):
    u = np.random.default_rng([seed, 2]).random()
    return "train" if u < 0.8 else "val" if u < 0.9 else "test"


class Floor:
    """The walkable cells of one size, numbered from 0. at[] holds their place in a (layer, x, y) grid."""
    def __init__(self, size):
        g = make_layout("trichy"); self.size, self.shape = size, (LAYERS, LENGTH // size, WIDTH // size)
        area, kind = np.zeros(self.shape), np.zeros((len(set(g.kind)), *self.shape)); self.kinds = sorted(set(g.kind))
        for r, v, k in zip(g.floor, g.levels, g.kind):
            x, y = (np.clip(np.minimum(np.arange(n) + 1, b / size) - np.maximum(np.arange(n), a / size), 0, 1) * size
                    for n, a, b in ((self.shape[1], r[0] - X0, r[2] - X0), (self.shape[2], r[1], r[3])))
            a = np.outer(x, y); area[LAYER[v]] += a; kind[self.kinds.index(k), LAYER[v]] += a
        self.at = np.flatnonzero(area > 1e-9); self.area = area.ravel()[self.at]
        self.kind = np.array(self.kinds)[kind.reshape(len(kind), -1)[:, self.at].argmax(0)]
        self.number = np.full(area.size, -1); self.number[self.at] = np.arange(len(self.at))
        self.place = np.stack(np.unravel_index(self.at, self.shape), 1)
        self.trees = [(np.flatnonzero(self.place[:, 0] == k), cKDTree(self.place[self.place[:, 0] == k, 1:])) for k in range(LAYERS)]

    def find(self, layer, x, y):
        """Cell of each point; the nearest one for anyone pushed just off the floor, so nobody is lost."""
        i = np.clip(((x - X0) // self.size).astype(int), 0, self.shape[1] - 1)
        j = np.clip((y // self.size).astype(int), 0, self.shape[2] - 1)
        out = self.number[np.ravel_multi_index((layer, i, j), self.shape)]
        for k in np.flatnonzero(out < 0):
            cells, tree = self.trees[layer[k]]; out[k] = cells[tree.query((i[k], j[k]))[1]]
        return out


floor = functools.lru_cache(None)(Floor)


@functools.lru_cache(1)
def fine_to_coarse():
    f, c = floor(1), floor(CELL); layer, i, j = f.place.T
    return c.number[np.ravel_multi_index((layer, i // CELL, j // CELL), c.shape)].astype(np.uint16)


def pack(file):
    """One saved run (path, or file in memory) -> occupied 1 m cells every STEP seconds, and who is due where."""
    with np.load(file) as d:
        meta, n, ptr, T = json.loads(str(d["meta"])), d["nodes"], d["node_ptr"], len(d["times"]) // STEP * STEP
        if meta["layout"] != "trichy":
            raise ValueError("Only station runs can be packed here")
        t = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr)); m = (t % STEP == 0) & (t < T)
        n, t, layer, crush = n[m], t[m] // STEP, LAYER[d["levels"][m]], d["level"] >= 3
    f, T = floor(1), T // STEP
    key, who = np.unique(t * len(f.at) + f.find(layer, n[:, 0], n[:, 1]), return_inverse=True)
    people, net, mx, my = (np.bincount(who, w, len(key)) for w in (None, n[:, 5], n[:, 2], n[:, 3]))
    # Arrivals are redrawn from the run's seed: (model step, cell, 0 off a train or 1 from the street, people).
    cfg = config_of(meta); q = new_run(cfg, "trichy", meta["gap"])._schedule(meta["minutes"] * 60)
    q = q[q[:, 0] < T * STEP]; start = LAYER[make_layout("trichy").levels[q[:, 13].astype(int)]]
    due, count = np.unique(np.stack([q[:, 0] // STEP, f.find(start, q[:, 2], q[:, 3]), q[:, 1] < 0], 1).astype(int), axis=0, return_counts=True)
    return dict(ptr=np.searchsorted(key, np.arange(T + 1) * len(f.at)).astype(np.int32), cell=(key % len(f.at)).astype(np.uint16),
                people=people.astype(np.uint8), net=net.astype(np.int8), mx=mx.astype(np.float16), my=my.astype(np.float16),
                due=np.column_stack([due, count]).astype(np.uint16), onset=np.int64(crush.argmax() if crush.any() else NEVER), seed=np.int64(cfg.seed))


def coarsen(run):
    """1 m cells -> CELL m cells, to save memory and time."""
    up, W, T = fine_to_coarse(), len(floor(CELL).at), len(run["ptr"]) - 1
    t = np.repeat(np.arange(T), np.diff(run["ptr"]))
    key, who = np.unique(t * W + up[run["cell"]], return_inverse=True)
    add = lambda k: np.bincount(who, run[k], len(key)).astype(run[k].dtype)
    due = run["due"].copy(); due[:, 1] = up[due[:, 1]]
    return dict(run, ptr=np.searchsorted(key, np.arange(T + 1) * W).astype(np.int32), cell=(key % W).astype(np.uint16), due=due,
                **{k: add(k) for k in ("people", "net", "mx", "my")})


def to_bytes(runs):
    """Several packed runs as one compressed file in memory."""
    f = io.BytesIO(); np.savez_compressed(f, **{f"{r['seed']}/{k}": r[k] for r in runs for k in FIELDS})
    return f.getvalue()


def from_bytes(data):
    with np.load(io.BytesIO(data)) as d:
        for s in dict.fromkeys(k.split("/")[0] for k in d.files):
            yield {k: d[f"{s}/{k}"] for k in FIELDS}


def saved_runs(folder, workers=4):
    """Every station run saved in a folder, packed."""
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if not files:
        raise SystemExit(f"No runs in {folder}")
    with ProcessPoolExecutor(workers) as ex:
        yield from ex.map(pack, files, chunksize=4)


class Ways:
    """How the cells of a floor connect, and the routes people usually take. Everything follows from the station plan.

    to[i, way]: the cell each way out leads to, or len(cells) if it is shut. width: m open. fits: people/s.
    usual[c, i, way]: of people off a train (c = 0) or in from the street (1) in cell i, the share taking each way.
    """
    def __init__(self):
        self.floor = f = floor(CELL); g, W = make_layout("trichy"), len(f.at)
        self.to, self.width, self.open = np.full((W, 5), W), np.zeros((W, 5)), np.zeros((W, 5), bool)
        layer, rects = LAYER[g.levels], (g.floor - [X0, 0, X0, 0]) / CELL
        # Borders between neighbouring cells of a layer: open where one part crosses, or where a door lies on them.
        for way, axis in ((EAST, 0), (SOUTH, 1)):
            for i, (k, *p) in enumerate(f.place):
                line, lo = p[axis] + 1, p[1 - axis]; r = rects[layer == k]
                if line == f.shape[1 + axis]:
                    continue
                r = r[(r[:, axis] < line - 1e-6) & (r[:, axis + 2] > line + 1e-6)]
                w = np.clip(np.minimum(r[:, 3 - axis], lo + 1) - np.maximum(r[:, 1 - axis], lo), 0, 1).sum()
                for a, b, s in g.joins:
                    if layer[a] == layer[b] == k and s[axis] == s[axis + 2] and abs((s[axis] - X0 * (axis == 0)) / CELL - line) < 1e-6:
                        off = X0 * (axis == 1); w += max(min((s[3 - axis] - off) / CELL, lo + 1) - max((s[1 - axis] - off) / CELL, lo), 0)
                if w > 1e-6:
                    q = list(p); q[axis] += 1; j = f.number[np.ravel_multi_index((k, *q), f.shape)]
                    self.to[i, way], self.to[j, BACK[way]] = j, i
                    self.width[i, way] = self.width[j, BACK[way]] = w * CELL; self.open[i, way] = self.open[j, BACK[way]] = True
        # Doors between layers: the feet of bridge stairs, the heads of subway stairs, and lifts.
        allowed = {(j, a) for j, a, _ in g.steps}; self.belt, self.lift = np.zeros((W, 5), bool), np.zeros((W, 5), bool)
        for n, (a, b, s) in enumerate(g.joins):
            if layer[a] == layer[b]:
                continue
            axis = int(s[0] != s[2]); long = np.arange(s[1 - axis], s[3 - axis] - 1e-9, 0.1) + 0.05
            ends = []
            for p in (a, b):
                side = np.sign(g.floor[p, axis] + g.floor[p, axis + 2] - 2 * s[axis]) * 1e-3
                xy = np.stack([np.full(len(long), s[axis] + side), long], 1)[:, ::1 if axis == 0 else -1]
                ends.append(f.find(np.full(len(long), layer[p]), *xy.T))
            for (i, j), w in zip(*np.unique(np.stack(ends, 1), axis=0, return_counts=True)):
                for u, v, p in ((i, j, a), (j, i, b)):
                    if self.to[u, LINK] not in (W, v):
                        raise ValueError("A cell has doors to two different cells of other layers")
                    self.to[u, LINK] = v; self.width[u, LINK] += w * 0.1; self.open[u, LINK] |= (n, p) in allowed
                    self.belt[u, LINK], self.lift[u, LINK] = ("escalator" in g.kind[[a, b]]), ("lift" in g.kind[[a, b]])
        near = self.to
        for p, _, up in g.belts:                                    # escalators run one way
            k, x0, y0, x1, y1 = layer[p], *rects[p]
            on = (f.place[:, 0] == k) & (f.kind == "escalator") & (f.place[:, 1] + 1 > x0) & (f.place[:, 1] < x1) & (f.place[:, 2] + 1 > y0) & (f.place[:, 2] < y1)
            down = WEST if up > 0 else EAST
            self.open[on, down] = False
            self.open[np.append(on, False)[near[:, down]], down] = False
        self.pace = np.select([f.kind == "stair", f.kind == "escalator"], [(STAIR_UP + STAIR_DOWN) / 2, ESCALATOR_SPEED / 1.3], 1.0)
        self.pace_over = np.minimum(self.pace[:, None], np.append(self.pace, 1.0)[near])
        self.belt[:, :LINK] = ((f.kind == "escalator")[:, None] | np.append(f.kind == "escalator", False)[near])[:, :LINK]
        steep = np.append(f.kind == "stair", False)
        self.fits = np.select([self.belt, self.lift], [ESCALATOR_SPEED / ESCALATOR_GAP, LIFT_ROOM / LIFT_CYCLE],
                              self.width * np.where(steep[:W, None] | steep[near], STAIR_FLOW, FLOW)) * (near < W)
        self.usual, self.door = self._usual(g)

    def _usual(self, g, schedules=8):
        """Send the people of a few made-up schedules along their quickest routes and count who goes where."""
        f, W = self.floor, len(self.floor.at)
        q = np.concatenate([new_run(make_config(random_settings(k), k), "trichy", 3.0)._schedule(600) for k in range(schedules)])
        part = lambda c: LAYER[g.levels[q[:, c].astype(int)]]
        start, goal = f.find(part(13), q[:, 2], q[:, 3]), f.find(part(11), q[:, 9], q[:, 10])
        trips, people = np.unique(np.stack([start, goal, q[:, 1] < 0, q[:, 14]], 1).astype(int), axis=0, return_counts=True)
        count, door = np.zeros((2, W, 6)), np.zeros(W, bool); door[start] = True
        i, way = np.nonzero(self.open); j = self.to[i, way]; flat = way != LINK
        narrow = np.clip(CELL / np.maximum(self.width[i, way], 1e-3), 1, 5)  # people keep off thin strips at the edges
        wobble = np.random.default_rng(0).uniform(0.9, 1.1, len(i))         # so routes across open floor spread out
        for mode in (WALK, STEP_FREE, RIDE):
            steep = np.isin(f.kind, ("stair", "escalator"))
            ok = ~(steep[i] | steep[j]) if mode == STEP_FREE else ~self.lift[i, way]
            pace = np.where(self.belt[i, way] & (mode == RIDE), 1.0, self.pace_over[i, way])
            cost = np.where(flat, CELL / (1.3 * pace) * narrow, 1.0) * wobble + LIFT_WAIT * self.lift[i, way]
            T, n = trips[trips[:, 3] == mode], people[trips[:, 3] == mode]
            goals, to = np.unique(T[:, 1], return_inverse=True)
            _, after = dijkstra(csr_array((cost[ok], (j[ok], i[ok])), shape=(W, W)), indices=goals, return_predecessors=True)
            at, c = T[:, 0].copy(), T[:, 2]
            while len(at):
                home = at == goals[to]; np.add.at(count, (c[home], at[home], LEAVE), n[home])
                nxt = after[to, at]; go = ~home & (nxt >= 0)
                at, c, to, n, nxt = at[go], c[go], to[go], n[go], nxt[go]
                np.add.at(count, (c, at, (self.to[at] == nxt[:, None]).argmax(1)), n); at = nxt
        even = np.pad(self.open / np.maximum(self.open.sum(1, keepdims=True), 1), ((0, 0), (0, 1)))
        count += 0.05 * even                                        # where no route leads, any way is as likely
        return 0.99 * count / np.maximum(count.sum(2, keepdims=True), 1e-9) + 0.01 * even, door


ways = functools.lru_cache(1)(Ways)
