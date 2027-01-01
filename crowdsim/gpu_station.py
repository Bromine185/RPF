"""Runs many station simulations at once on an NVIDIA graphics card. The rules are in gpu_station.cu.

gpu.simulate calls this for the station layout; what it says about seeds and jitter holds here too.
"""
import ctypes
import numpy as np
from .gpu import Result, _defines, _group, _kernels, _Launcher
from .station import (ESCALATOR_GAP, ESCALATOR_SPEED, LANE_MIN, LIFT_CYCLE, LIFT_OPEN, LIFT_ROOM, LIFT_WAIT, QUEUE_REACH, RETHINK,
                      RIDE, SLOWEST, STAIR_DOWN, STAIR_UP, STEP_FREE, SWITCH, WALK)
from .validate import weidmann

REFILL = 10             # steps between refills of the cells; also when people may come in, as in station.py
ONE, GONE, FAR = 2 ** 21, -2 ** 31, 1e30      # as in gpu_station.cu
WINDOW, ENTER_MAX = 600, 128
ERRORS = {1: "too many people on an escalator", 2: "too many people at a lift door"}
KINDS = {"stair": 1, "escalator": 2, "lift": 3}         # all others are 0
PERSON = np.dtype([(k, "f4") for k in "v0 off_x off_y radius due x y goal_x goal_y".split()]
                  + [(k, "i4") for k in "goal_part start way door_y group group_size run".split()])
PART = np.dtype([(k, "f4") for k in "x0 y0 x1 y1".split()]
                + [(k, "i4") for k in "levels kind axis two_way zone belt lift out out_end in in_end near near_end".split()])
JOIN = np.dtype([(k, "f4") for k in "x0 y0 x1 y1 mx my".split()] + [("climb", "i4"), ("door", "i4")])
STEP = np.dtype([(k, "i4") for k in "join from to banned edge edge_end".split()] + [("pace", "f4"), ("flow", "f4")])
BELT = np.dtype([("part", "i4"), ("off", "i4"), ("foot", "f4"), ("up", "f4"), ("y", "f4")])
WALL = np.dtype([(k, "i4") for k in "x0 y0 x1 y1 levels door".split()])


def _table(dtype, /, **columns):
    a = np.zeros(len(next(iter(columns.values()))), dtype)
    for k, v in columns.items():
        a[k] = v
    return a


def _tables(g):
    """The layout as the arrays of struct Map, in its order, and the grid size."""
    n, S = len(g.parts), len(g.steps)
    lists, ranges = [], []
    for many in (g.out, g.into, [np.flatnonzero(row) for row in g.near]):
        ends = len(lists) + np.cumsum([0] + [len(m) for m in many]); lists += [int(v) for m in many for v in m]
        ranges += [ends[:-1], ends[1:]]
    belt, lift, door = np.full(n, -1), np.full(n, -1), np.full(len(g.joins), -1)
    belt[[b for b, _, _ in g.belts]] = np.arange(len(g.belts)); lift[[k["part"] for k in g.lifts]] = np.arange(len(g.lifts))
    door[[j for k in g.lifts for j in k["joins"]]] = np.arange(2 * len(g.lifts))
    parts = _table(PART, **dict(zip(("x0", "y0", "x1", "y1"), g.floor.T)), levels=g.levels, kind=[KINDS.get(k, 0) for k in g.kind],
                   axis=g.axis, two_way=g.two_way.astype(int) + g.keeps_left, zone=g.zone, belt=belt, lift=lift,
                   **dict(zip(("out", "out_end", "in", "in_end", "near", "near_end"), ranges)))
    joins = _table(JOIN, **dict(zip(("x0", "y0", "x1", "y1"), g.segs.T)), mx=g.mid[:, 0], my=g.mid[:, 1], climb=g.climb, door=door)
    s, t = g.after
    first = np.searchsorted(s, np.arange(S + 1))
    J, A, B = np.array(g.steps).T
    steps = _table(STEP, join=J, **{"from": A}, to=B, banned=sum(b.astype(int) << w for w, b in enumerate(g.banned)),
                   edge=first[:-1], edge_end=first[1:], pace=g.pace, flow=g.flow)
    belts = _table(BELT, part=[b for b, _, _ in g.belts], off=[g.off[b][0] for b, _, _ in g.belts], foot=[x for _, x, _ in g.belts],
                   up=[u for _, _, u in g.belts], y=[(g.floor[b, 1] + g.floor[b, 3]) / 2 for b, _, _ in g.belts])
    # Seconds to walk each pair of steps, as in Station.travel_times; steps a way may not use never help.
    over, times = g.leaving[t], []
    for way in (WALK, STEP_FREE, RIDE):
        pace = np.where(g.kind[over] == "escalator", 1.3, g.pace[t]) if way == RIDE else g.pace[t]
        times.append(np.where(g.banned[way][t], FAR, g.apart / pace))
    order = np.argsort(g.times, axis=2, kind="stable")
    # Grid cells of 1 m that touch the floor, and the walls near each.
    NX, NY = (int(v) + 2 for v in g.floor[:, 2:].max(0))
    floor = np.zeros((NX, NY + 1), bool)                    # one more row, so a column's end has a rank too
    for x0, y0, x1, y1 in g.floor:                          # people can be a few cm outside for a moment
        floor[max(int(np.floor(x0 - .1)), 0):int(np.floor(x1 + .1)) + 1, max(int(np.floor(y0 - .1)), 0):int(np.floor(y1 + .1)) + 1] = True
    rank = np.cumsum(floor.ravel()) - floor.ravel()
    cx, cy = np.nonzero(floor)
    lo, hi = np.minimum(g.walls[:, :2], g.walls[:, 2:]), np.maximum(g.walls[:, :2], g.walls[:, 2:])
    away = [np.maximum(np.maximum(lo[:, q] - c[:, None] - 1, c[:, None] - hi[:, q]), 0) for q, c in enumerate((cx, cy))]
    at, wall = np.nonzero(away[0] ** 2 + away[1] ** 2 < 1)
    shuts = np.full(len(g.walls), -1); shuts[[w for k in g.lifts for w in k["walls"]]] = np.arange(2 * len(g.lifts))
    walls = _table(WALL, **dict(zip(("x0", "y0", "x1", "y1"), np.rint(g.walls.T * ONE))), levels=g.wall_levels, door=shuts)
    tables = [parts, joins, steps, belts, walls, np.array(lists, "i4"), rank.astype("i4"), np.searchsorted(at, np.arange(len(cx) + 1)).astype("i4"),
              wall.astype("i4"), t.astype("i4"), np.array(times, "f4"), order.astype("i2"), np.argsort(order, axis=2).astype("i2"),
              np.array(g.sees, "i4")]
    return tables, NX, NY, len(cx)


def _people(sims):
    """One row per person who is inside or will arrive, group members side by side; ids by arrival; ids inside."""
    rows, orders, inside, start = [], [], [], 0
    for r, s in enumerate(sims):
        q, n0, P = s.queue, len(s.pos), s.c.people
        a = np.zeros(n0 + len(q), PERSON)
        a["run"] = r
        for k, now, later in (("v0", s.v0, q[:, 4]), ("off_x", s.off[:, 0], q[:, 7]), ("off_y", s.off[:, 1], q[:, 8]), ("x", 0, q[:, 2]),
                              ("y", 0, q[:, 3]), ("due", 0, q[:, 0]), ("goal_x", s.goal[:, 0], q[:, 9]), ("goal_y", s.goal[:, 1], q[:, 10]),
                              ("goal_part", s.goal_part, q[:, 11]), ("door_y", 0, q[:, 12]), ("start", s.part, q[:, 13]), ("way", s.way, q[:, 14]),
                              ("radius", s.r, np.clip(s.rng.normal(P.diameter_mean, P.diameter_sd, len(q)), 0.25, 0.5) / 2)):
            a[k][:n0], a[k][n0:] = now, later
        a, about, place = _group(a, np.append(s.dir, q[:, 1]), np.append(s.gid, q[:, 5]), np.append(s.gsize, q[:, 6]), start)
        orders.append(start + place[n0:]); inside.append(start + place[:n0])            # the queue is already sorted by time
        rows.append((a, about)); start += len(a)
    return rows, orders, inside


def simulate(sims, duration, scheduled=True, every=None, progress=None):
    """gpu.simulate for new StationSimulations. All share the layout of the first."""
    import torch
    g, c = sims[0].g, sims[0].c
    R, dt, every = len(sims), c.dt, round((every or c.save_every) / c.dt)
    if scheduled:
        for s in sims:
            s.queue = s._schedule(duration)
    rows, orders, inside = _people(sims)
    room = max(sum(len(a) for a, _ in rows), 1)              # slots
    first_id = np.cumsum([0] + [len(a) for a, _ in rows]); total = int(first_id[-1])
    if not hasattr(g, "gpu_tables"):
        g.gpu_tables = _tables(g)
    tables, NX, NY, CELLS = g.gpu_tables
    S, N, BELTS, LIFTS = len(g.steps), len(g.parts), len(g.belts), len(g.lifts)
    floats = {k: f"{float(v)!r}f" for k, v in dict(ESCALATOR_GAP=ESCALATOR_GAP, ESCALATOR_SPEED=ESCALATOR_SPEED, LIFT_CYCLE=LIFT_CYCLE,
              LIFT_OPEN=LIFT_OPEN, LIFT_WAIT=LIFT_WAIT, SWITCH=SWITCH, LANE_MIN=LANE_MIN, STAIR_UP=STAIR_UP, STAIR_DOWN=STAIR_DOWN).items()}
    go = _Launcher(_kernels(_defines(c, REFILL, NX=NX, NY=NY, CELLS=CELLS, STEPS=S, PARTS=N, EDGES=g.after.shape[1], BELTS=BELTS, LIFTS=LIFTS,
                                     LIFT_ROOM=LIFT_ROOM, RETHINK=RETHINK, ENTER_MAX=ENTER_MAX, SLOTS=room, **floats),
                            "gpu_station.cu", "enter", "bin", "place", "track", "steer", "seek", "rethink", "aim", "crew", "move"))

    up = lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda()
    raw = lambda a: up(np.frombuffer(a.tobytes(), np.int32).copy())
    new = lambda n, kind=torch.int32, fill=0: torch.full((n,) if isinstance(n, int) else n, fill, dtype=kind, device="cuda")
    f32 = torch.float32
    held = [raw(t) for t in tables]                          # kept alive: Map only has their addresses
    m = (ctypes.c_void_p * len(held))(*(t.data_ptr() for t in held))
    people, run_of = raw(np.concatenate([a for a, _ in rows])), up(np.repeat(np.arange(R), np.diff(first_id)))
    firsts, keys = up(first_id.astype(np.int32)), raw(np.array([s.rng.integers(2 ** 32) for s in sims], np.uint32))
    # One row per slot, in two copies: moving and refilling read one and write the other.
    P, state = [new((room, 4)) for _ in range(2)], [new((4, room)) for _ in range(2)]           # state: who, part, gate, into
    views = [[*s] for s in state]
    was, look, home, first = new(room), new((room, 4)), new(room, fill=-1), new(R * CELLS + 1)
    last_rider, next_rider = new(R * BELTS, fill=-1), new(R * BELTS, torch.int64)
    n_riders, riders, aboard = new(R * BELTS), new((R * BELTS * 64, 2), f32), new(R * LIFTS)
    getting_off, n_queue, queue = new(R * 2 * LIFTS), new(R * 2 * LIFTS), new(R * 2 * LIFTS * 64, f32)
    hold, error = new(R * (BELTS + 2 * LIFTS), f32, FAR), new(1)
    n_active, entered = new(1), new(R)
    times = up(np.minimum(np.array(g.times), FAR).astype(np.float32)).repeat(R, 1, 1, 1)
    wait, slow, share, streams = new(R * S, f32), new(R * N, f32, 1), new((R, N, 2), f32, 1), new((R, N, 2), f32)
    my_step, my_wait = new(room), new(room, f32)
    key, sorted_key, by = (new(room, torch.int64) for _ in range(3))
    order_size = np.array([len(o) for o in orders]); order_first = np.cumsum(np.append(0, order_size))[:-1]
    window = np.zeros((R, WINDOW), np.int32)
    for r, o in enumerate(orders):
        window[r, :len(o[:WINDOW])] = o[:WINDOW]
    size = np.minimum(order_size, WINDOW)
    order, order_end, order_next, n_window = (up(a.astype(np.int32)) for a in
                                              (np.append(np.concatenate(orders), 0), order_first + order_size, order_first + size, size))
    window = up(window)

    n = sum(map(len, inside))
    if n:
        ids = np.concatenate(inside).astype(np.int32); at = np.concatenate([np.hstack([s.pos, s.vel]) for s in sims])
        P[0][:n, :2] = up(np.rint(at[:, :2] * ONE).astype(np.int32)); P[0].view(f32)[:n, 2:] = up(at[:, 2:].astype(np.float32))
        part = np.concatenate([s.part for s in sims]).astype(np.int32)
        state[0][:, :n] = up(np.stack([ids, part, np.full(n, -2, np.int32), part])); n_active.fill_(n)

    # The layout again, for the look around once a second.
    t = lambda a, kind=torch.int64: torch.as_tensor(np.array(a), dtype=kind, device="cuda")
    segs, mid, floor, axis = t(g.segs, f32), t(g.mid, f32), t(g.floor, f32), t(g.axis)
    second, step_of, two_way, keeps_left = t([q for _, q, _ in g.joins]), t(g.step_of), t(g.two_way, torch.bool), t(g.keeps_left, torch.bool)
    flow, least = t(g.flow, f32), t(np.minimum(LANE_MIN / g.across, 0.5), f32)[:, None]
    area = (g.floor[:, 2] - g.floor[:, 0]) * (g.floor[:, 3] - g.floor[:, 1])
    fixed_pace = np.isin(g.kind, ("escalator", "lift"))

    def look_around(looks):
        """StationSimulation._look_around for all runs. rethink then does the last part of it."""
        who, part, gate, into = (v[:n].long() for v in views[w])
        inside = P[p][:n, 0] != GONE
        going = torch.nonzero(inside & (gate >= 0)).squeeze(1)
        pos, on, to, j = P[p][going, :2] / ONE, part[going], into[going], gate[going]
        pos, run = pos.float(), run_of[who[going]]
        step, seg = step_of[j, (to == second[j]).long()], segs[j]
        away = torch.linalg.vector_norm(torch.minimum(torch.maximum(pos, seg[:, :2]), seg[:, 2:]) - pos, dim=1)
        line, close = run * S + step, away < QUEUE_REACH
        waiting = torch.bincount(line[close], minlength=R * S)
        wait.copy_(waiting / flow.repeat(R))
        by = torch.argsort(line << 32 | away.view(torch.int32).long())          # by opening, nearest first
        behind = torch.bincount(line, minlength=R * S); starts = behind.cumsum(0) - behind
        ahead = torch.empty_like(by); ahead[by] = torch.arange(len(by), device="cuda") - starts[line[by]]
        my_step[going] = step.int(); my_wait[going] = torch.where(close, ahead / flow[step], wait[line])
        # How many go each way along each stair, the bridge and the subway sets each side's share.
        a, b = two_way[on], keeps_left[to] & close
        place = torch.cat([on[a], to[b]]); where = torch.cat([run[a], run[b]]) * N + place
        here, there = torch.cat([pos[a], mid[j[b]]]), torch.cat([mid[j[a]], (floor[to[b], :2] + floor[to[b], 2:]) / 2])
        ax = axis[place][:, None]
        forward = (there.gather(1, ax) > here.gather(1, ax)).squeeze(1).long()
        streams.mul_(0.8).add_(torch.bincount(where * 2 + forward, minlength=R * N * 2).view(R, N, 2), alpha=0.2)
        part_of = streams / streams.sum(2, keepdim=True).clamp(min=0.1)
        share.copy_(torch.where(streams.flip(2) < 0.2, 1.0, torch.minimum(torch.maximum(part_of, least), 1 - least)))
        if looks % RETHINK == 0:
            crowd = torch.bincount(run_of[who[inside]] * N + part[inside], minlength=R * N).cpu().numpy().reshape(R, N) / area
            pace = np.where(fixed_pace, 1.0, np.clip(weidmann(np.clip(crowd, 0.01, 5.39), 1.0), SLOWEST, 1))
            slow.copy_(up(pace.astype(np.float32).ravel()))
            go("seek", -(-R * 3 * S // 128), 128, R * 3 * S, m, slow, wait, times)
        if n:
            go("rethink", blocks, 256, looks, n, m, people, firsts, views[w][0], P[p], *views[w][1:], my_step, my_wait, times, wait)

    def refill():
        """Sort everyone still inside by cell, then by person."""
        nonlocal n, p, w
        limit = min(n + R * ENTER_MAX, room)                 # n does not count those who just came in
        first.zero_()
        go("bin", -(-limit // 256), 256, limit, m, people, n_active, views[w][0], P[p], home, key, first)
        torch.sort(key[:limit], out=(sorted_key[:limit], by[:limit]))
        first.cumsum_(0); n_active.copy_(first[-1:]); n = int(n_active)
        if n:
            go("place", -(-n // 256), 256, n, by, P[p], state[w], P[1 - p], state[1 - w], home)
        p, w = 1 - p, 1 - w

    each_step = {}                                           # ready-made launches for both copies of everything
    for p, w in ((0, 0), (0, 1), (1, 0), (1, 1)):
        who, part, gate, into = views[w]
        each_step[p, w] = (
            go.bind("track", 256, 0, m, people, who, P[p], part, was, last_rider, next_rider),
            go.bind("steer", 256, 0, m, people, who, P[p], part, was, gate, into, last_rider, next_rider, times, wait),
            go.bind("aim", 256, 0, m, people, who, P[p], part, gate, into, share, look, n_riders, riders, aboard, getting_off, n_queue, queue),
            go.bind("crew", 32, 0, m, first, P[p], part, last_rider, next_rider, n_riders, riders, aboard, getting_off, n_queue, queue, hold, error),
            go.bind("move", 256, 0, 0, m, keys, firsts, people, who, home, first, part, gate, look, hold, P[p], P[1 - p]))
    steps, saved, p, w, now, looks = round(duration / dt), [], 0, 0, 0.0, 0
    for k in range(steps):
        if k % every == 0:
            if progress:
                progress(k / steps)
            if int(error):
                raise RuntimeError("Graphics card simulation failed: " + ", ".join(v for b, v in ERRORS.items() if int(error) & b))
            slot = torch.nonzero(P[p][:n, 0] != GONE).squeeze(1); who, i = views[w][0][slot].sort(); slot = slot[i]
            at = torch.cat([(P[p][slot, :2].double() / ONE).float(), P[p].view(f32)[slot, 2:]], 1)
            saved.append((k * dt, who.cpu().numpy(), at.cpu().numpy(), views[w][1][slot].cpu().numpy().astype(np.uint8), entered.cpu().numpy()))
        if k % REFILL == REFILL - 1 and total:
            go("enter", R, 256, k, m, people, order, order_end, order_next, window, n_window, first, P[p], *views[w][1:], views[w][0], home,
               n_active, entered)
        if k == 0 or k % REFILL == REFILL - 1:
            refill()
        blocks = -(-n // 256)
        track, steer, aim, crew, move = each_step[p, w]
        if n:
            track(blocks, n); steer(blocks, n)
        if now >= looks:
            look_around(looks); looks += 1
        if n:
            aim(blocks, n); crew(R, k); move(blocks, k, n)
            p = 1 - p
        now += dt
    if int(error):
        raise RuntimeError("Graphics card simulation failed: " + ", ".join(v for b, v in ERRORS.items() if int(error) & b))
    ends = np.sort(views[w][0][:n][P[p][:n, 0] != GONE].cpu().numpy())
    came, out = entered.cpu().numpy(), []
    cuts = [np.searchsorted(q[1], first_id) for q in saved]
    for r, (a, about) in enumerate(rows):
        due, count = np.sort(sims[r].queue[:, 0]), int(came[r]) + len(inside[r])
        pick = lambda column: np.concatenate([q[column][x[r]:x[r + 1]] for q, x in zip(saved, cuts)])
        out.append(Result(times=np.array([q[0] for q in saved]), waiting=np.array([int(np.searchsorted(due, q[0]) - q[4][r]) for q in saved]),
                          entered=count, left=count - int(np.diff(np.searchsorted(ends, first_id[r:r + 2]))[0]),
                          split=np.cumsum([x[r + 1] - x[r] for x in cuts])[:-1], person=pick(1) - int(first_id[r]), state=pick(2), about=about,
                          levels=g.levels[pick(3)].astype(np.uint8)))
    return out
