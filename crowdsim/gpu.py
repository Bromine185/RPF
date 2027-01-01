"""Runs many simulations at once on an NVIDIA graphics card. The movement rules are in gpu.cu.

Same rules and the same scheduled arrivals per seed as sim.py, but a different source of
random jitter and 32-bit numbers, so a run is not the same crowd as its CPU twin; compare many
runs, not one. The same seed always gives the same GPU run, whatever else is in the batch.
The station has its own rules, in gpu_station.py and gpu_station.cu.
"""
import ctypes, functools, os
from dataclasses import dataclass
import numpy as np
from .sim import Simulation
from .station import StationSimulation

CAP = 32                # people per 1 m cell; the densest crowds seen reach about 16
REFILL_SECONDS = 0.1    # between refills of the cells
WINDOW, ENTER_MAX = 200, 40
ERRORS = {1: f"more than {CAP} people in one square metre", 2: "too many people at an entrance", 4: "too many people entering at once"}
RUN = np.dtype([("length", "f4"), ("width", "f4"), ("periodic", "i4"), ("gates", "i4"), ("walls", "i4"),
                ("nx", "i4"), ("ny", "i4"), ("key", "u4"), ("first", "i4")])
PERSON = np.dtype([("v0", "f4"), ("off_x", "f4"), ("off_y", "f4"), ("radius", "f4"), ("sign", "f4"), ("due", "f4"), ("y", "f4"),
                   ("group", "i4"), ("group_size", "i4"), ("run", "i4")])


@dataclass
class Result:
    """One simulated run. Kept small, because it is handed to another process for labelling."""
    times: np.ndarray
    waiting: np.ndarray         # people waiting outside at each time
    entered: int
    left: int
    split: np.ndarray           # where each new time starts in person and state
    person: np.ndarray
    state: np.ndarray           # x, y, vx, vy
    about: np.ndarray           # per person: direction, group, group size
    levels: np.ndarray = None   # station only: the levels each person is on, like state

    @property
    def frames(self):
        """One array per saved time, with the columns of sim.COLS, and the levels in a station."""
        extra = [] if self.levels is None else [self.levels]
        return np.split(np.column_stack([self.person, self.state.astype(float), self.about[self.person], *extra]), self.split)


def available():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and not torch.version.hip


def compile_kernels(source, file, names):
    """Compile CUDA source with the compiler that comes with PyTorch, so no CUDA toolkit is needed. file: its name, for messages."""
    import torch
    from torch.cuda._utils import _cuda_load_module, _get_nvrtc_library
    torch.cuda.init()
    lib, program, size = _get_nvrtc_library(), ctypes.c_void_p(), ctypes.c_size_t()
    card = torch.cuda.get_device_properties()
    options = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{card.major}{card.minor}".encode())
    failed = lib.nvrtcCreateProgram(ctypes.byref(program), source.encode(), file.encode(), 0, None, None) \
        or lib.nvrtcCompileProgram(program, len(options), options)
    lib.nvrtcGetProgramLogSize(program, ctypes.byref(size)); log = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetProgramLog(program, log)
    if failed:
        raise RuntimeError(f"{file} did not compile:\n" + log.value.decode())
    lib.nvrtcGetPTXSize(program, ctypes.byref(size)); code = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(program, code); lib.nvrtcDestroyProgram(ctypes.byref(program))
    return _cuda_load_module(code.raw, list(names))


def read_source(path):
    with open(path, encoding="utf-8") as f:
        return f'#line 1 "{os.path.basename(path)}"\n' + f.read()


@functools.lru_cache(maxsize=None)
def _kernels(defines, file, *names):
    """The kernels in gpu_rules.cu and one more file."""
    here = os.path.dirname(os.path.abspath(__file__))
    return compile_kernels(defines + "".join(read_source(os.path.join(here, part)) for part in ("gpu_rules.cu", file)), file, names)


def _defines(c, refill, **sizes):
    """The settings as #define lines. LAG is the furthest anyone walks between two refills of the cells."""
    F, P = c.forces, c.people
    values = dict(DT=c.dt, LAG=refill * c.dt * F.max_speed, CUTOFF=F.cutoff, TAU=F.tau, A=F.A, B=F.B, K_BODY=F.k, KAPPA=F.kappa,
                  ANISOTROPY=F.anisotropy, HEADWAY=F.headway, SIDESTEP=F.sidestep, SAME_WAY=F.same_way, TURN=F.turn, COHESION=F.cohesion,
                  COHESION_MAX=F.cohesion_max, NOISE=F.noise, MAX_SPEED=F.max_speed, MASS=P.mass, RADIUS=P.diameter_mean / 2)
    values = {k: f"{float(v)!r}f" for k, v in values.items()} | {"FOLLOW_ONCOMING": int(F.follow_oncoming)} | sizes
    return "".join(f"#define {k} {v}\n" for k, v in values.items())


class _Launcher:
    """Starts kernels with ready-made arguments: there are several launches per time step.

    Whole numbers come first and may change from launch to launch; then come tensors and ctypes objects."""
    def __init__(self, kernels):
        import torch
        from torch.cuda._utils import _check_cuda, _get_gpu_runtime_library
        self.kernels, self.check, self.ready = kernels, _check_cuda, {}
        self.launch, self.stream = _get_gpu_runtime_library().cuLaunchKernel, torch.cuda.current_stream()._as_parameter_

    def bind(self, name, block, *args):
        """A function that starts one kernel, given the number of blocks and new values for the whole numbers."""
        numbers = [a for a in args if isinstance(a, int)]
        values = [ctypes.c_int(a) for a in numbers]
        values += [ctypes.c_void_p(a.data_ptr()) if hasattr(a, "data_ptr") else a for a in args[len(numbers):]]
        pointers, changing = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values)), values[:len(numbers)]
        launch, check, func, stream = self.launch, self.check, self.kernels[name].func, self.stream

        def start(blocks, *new, keep=values):                   # keep: pointers only has the addresses of values
            for value, number in zip(changing, new):
                value.value = number
            check(launch(func, blocks, 1, 1, block, 1, 1, 0, stream, pointers, None))
        return start

    def __call__(self, name, blocks, block, *args):
        numbers = [a for a in args if isinstance(a, int)]
        key = (name, *(a.data_ptr() if hasattr(a, "data_ptr") else id(a) for a in args[len(numbers):]))
        if key not in self.ready:
            self.ready[key] = self.bind(name, block, *args)
        self.ready[key](blocks, *numbers)


def _group(a, sign, gid, size, start):
    """Put group members side by side, numbering people from start on. Returns the rows, (direction, group,
    group size) for each, and the new number of each old row."""
    gid, size, by_group = gid.astype(int), size.astype(int), np.argsort(gid, kind="stable")
    a, about = a[by_group], np.column_stack([sign, gid, size])[by_group]
    _, first, members = np.unique(about[:, 1], return_index=True, return_counts=True)
    a["group"], a["group_size"] = start + np.repeat(first, members), np.repeat(members, members)
    place = np.empty(len(a), int); place[by_group] = np.arange(len(a))
    return a, about, place


def _people(sims):
    """One row per person who is inside or will arrive, group members side by side."""
    rows, orders, ends, start, inside = [], [], [], 0, []
    for r, s in enumerate(sims):
        q, n0 = s.queue, len(s.pos)
        P = s.c.people
        a = np.zeros(n0 + len(q), PERSON)
        a["run"] = r
        a["v0"], a["sign"] = np.append(s.v0, q[:, 3]), np.append(s.dir, q[:, 1])
        a["off_x"], a["off_y"] = np.append(s.off[:, 0], q[:, 6] * q[:, 1]), np.append(s.off[:, 1], q[:, 7])
        a["radius"] = np.append(s.r, np.clip(s.rng.normal(P.diameter_mean, P.diameter_sd, len(q)), 0.25, 0.5) / 2)
        a["due"], a["y"] = np.append(np.zeros(n0), q[:, 0]), np.append(np.zeros(n0), q[:, 2])
        a, about, place = _group(a, a["sign"], np.append(s.gid, q[:, 4]), np.append(s.gsize, q[:, 5]), start)
        for sign in (1, -1):                          # the queue is already sorted by time
            orders.append(start + place[n0:][q[:, 1] == sign]); ends.append(len(orders[-1]))
        inside.append(start + place[:n0])
        rows.append((a, about)); start += len(a)
    return rows, orders, np.array(ends), inside


def simulate(sims, duration, scheduled=True, every=None, progress=None):
    """Run a list of new Simulations with equal settings but any corridor, gap or arrivals, or of new StationSimulations.

    Returns a Result for each.
    """
    import torch
    F, P, dt = sims[0].c.forces, sims[0].c.people, sims[0].c.dt
    if len({type(s) for s in sims}) > 1 or type(sims[0]) not in (Simulation, StationSimulation):
        raise ValueError("Runs simulated together must all be in corridors or all in the station.")
    if any((s.c.forces, s.c.people, s.c.dt) != (F, P, dt) for s in sims):
        raise ValueError("Runs simulated together need the same movement settings.")
    if type(sims[0]) is StationSimulation:
        from . import gpu_station
        return gpu_station.simulate(sims, duration, scheduled, every, progress)
    every = round((every or sims[0].c.save_every) / dt)
    refill = max(1, round(REFILL_SECONDS / dt))
    refill = next(k for k in range(min(refill, every), 0, -1) if every % k == 0)          # save right after a refill
    if scheduled:
        for s in sims:
            s.queue = s._schedule(duration)
    rows, orders, order_size, inside = _people(sims)
    R, geoms = len(sims), [s.g for s in sims]
    if any(g.periodic and (g.length != int(g.length) or g.length < 8) for g in geoms):
        raise ValueError("A looped corridor must be a whole number of metres, at least 8.")
    runs = np.zeros(R, RUN)
    G, W = max(len(g.gates) for g in geoms), max(len(g.walls) for g in geoms)
    gates, walls = np.zeros((R, G, 4), np.float32), np.zeros((R, W, 4), np.float32)
    first = np.cumsum([0] + [len(a) for a, _ in rows])
    for r, (s, g) in enumerate(zip(sims, geoms)):
        runs[r] = (g.length, g.width, g.periodic, len(g.gates), len(g.walls), int(np.ceil(g.length)), int(np.ceil(g.width)),
                   s.rng.integers(2 ** 32), first[r])
        gates[r, :len(g.gates), :3] = g.gates[np.argsort(g.gates[:, 0])]; walls[r, :len(g.walls)] = g.walls
    NX, NY = int(runs["nx"].max()), int(runs["ny"].max())
    cells = R * NX * NY
    go = _Launcher(_kernels(_defines(sims[0].c, refill, NX=NX, NY=NY, CAP=CAP, GATES=G, WALLS=W, ENTER_MAX=ENTER_MAX),
                            "gpu.cu", "assign", "place", "enter", "move"))

    up = lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda()
    raw = lambda a: up(np.frombuffer(a.tobytes(), np.int32).copy())
    new = lambda n, kind=torch.int32, fill=0: torch.full((n,) if isinstance(n, int) else n, fill, dtype=kind, device="cuda")
    everyone, info, gates, walls = raw(np.concatenate([a for a, _ in rows])), raw(runs), up(gates), up(walls)
    slots = max(cells * CAP, sum(map(len, inside)))
    pos, who = [new((slots, 4), torch.float32) for _ in range(2)], [new(slots) for _ in range(2)]
    body, listed, count, home = new(slots, torch.float32), new(cells * CAP), new(cells), new(int(first[-1]) + 1, fill=-1)
    active, n_active, entered, error = new(slots), new(1), new(R), new(1)

    # People already inside start in any slots; the first refill puts them in their cells.
    ids = np.concatenate(inside).astype(np.int32); n = len(ids)
    if n:
        pos[0][:n] = up(np.concatenate([np.hstack([s.pos, s.vel]) for s in sims]).astype(np.float32))
        who[0][:n] = up(ids); home[up(ids).long()] = torch.arange(n, dtype=torch.int32, device="cuda")
        active[:n] = torch.arange(n, dtype=torch.int32, device="cuda"); n_active.fill_(n)
    order_first = np.cumsum(np.append(0, order_size))[:-1]
    window = np.zeros((2 * R, WINDOW), np.int32)
    for q, o in enumerate(orders):
        window[q, :len(o[:WINDOW])] = o[:WINDOW]
    size = np.minimum(order_size, WINDOW)
    order, order_end, order_next = (up(a.astype(np.int32)) for a in (np.append(np.concatenate(orders), 0), order_first + order_size, order_first + size))
    window, n_window = up(window), up(size.astype(np.int32))

    steps, saved = round(duration / dt), []
    p = w = 0
    for k in range(steps):
        if k % refill == 0:
            count.zero_()
            go("assign", -(-(n + 2 * R * ENTER_MAX) // 256), 256, n_active, active, pos[p], who[w], everyone, info, home, count, listed, error)
            n_active.zero_()
            go("place", -(-cells // 256), 256, cells, count, listed, everyone, pos[p], pos[1 - p], body, who[1 - w], home, active, n_active)
            p, w = 1 - p, 1 - w
            n = int(n_active)
            if k % every == 0:
                if progress:
                    progress(k / steps)
                if int(error):
                    raise RuntimeError("Graphics card simulation failed: " + ", ".join(m for b, m in ERRORS.items() if int(error) & b))
                at = active[:n].long(); person, i = who[w][at].sort()
                saved.append((k * dt, person.cpu().numpy(), pos[p][at[i]].cpu().numpy(), entered.cpu().numpy()))
        if len(orders):
            go("enter", 2 * R, 256, k, info, everyone, order, order_end, order_next, window, n_window, pos[p], body, who[w], home, count,
               active, n_active, entered, error)
        go("move", -(-(n + 2 * R * ENTER_MAX) // 256), 256, k, n_active, active, info, gates, walls, everyone, who[w], home, count, body, pos[p], pos[1 - p])
        p = 1 - p
    if int(error):
        raise RuntimeError("Graphics card simulation failed: " + ", ".join(m for b, m in ERRORS.items() if int(error) & b))
    at = active[:int(n_active)].long()
    ends = who[w][at][pos[p][at, 0] < 1e8].cpu().numpy()
    came, out = entered.cpu().numpy(), []
    cuts = [np.searchsorted(person, first) for _, person, _, _ in saved]
    for r, (a, about) in enumerate(rows):
        due = np.sort(sims[r].queue[:, 0]); total = int(came[r]) + len(inside[r])
        out.append(Result(
            times=np.array([t for t, _, _, _ in saved]),
            waiting=np.array([int(np.searchsorted(due, t) - so_far[r]) for t, _, _, so_far in saved]),
            entered=total, left=total - int(((ends >= first[r]) & (ends < first[r + 1])).sum()),
            split=np.cumsum([c[r + 1] - c[r] for c in cuts])[:-1],
            person=np.concatenate([q[1][c[r]:c[r + 1]] for q, c in zip(saved, cuts)]) - first[r],
            state=np.concatenate([q[2][c[r]:c[r + 1]] for q, c in zip(saved, cuts)]),
            about=about))
    return out
