"""Social force simulation (numpy + scipy only)."""
import numpy as np
from scipy.spatial import cKDTree
from .fast import pair_forces
from .release import schedule

COLS = ("id", "x", "y", "vx", "vy", "direction", "group", "group_size")


class Simulation:
    by_heading = False        # True: "oncoming" is judged by heading, for layouts with many routes
    FIELDS = ("pos", "vel", "dir", "v0", "r", "id", "gid", "gsize", "off")

    def __init__(self, geom, cfg, seed=None):
        self.g, self.c = geom, cfg
        self.rng = np.random.default_rng(cfg.seed if seed is None else seed)
        self.t, self.next_id = 0.0, 0
        self.pos = np.zeros((0, 2)); self.vel = np.zeros((0, 2))
        self.dir = np.zeros(0); self.v0 = np.zeros(0); self.r = np.zeros(0)
        self.id = np.zeros(0, int); self.gid = np.zeros(0, int); self.gsize = np.zeros(0, int)
        self.off = np.zeros((0, 2))
        self.queue = np.zeros((0, 8))
        self._pairs = self._ref = self._wall_ref = None
        self.max_overlap = 0.0
        self.exits = []           # (time, direction)

    # ---- people ----
    def add(self, pos, vel, direction, v0, gid, gsize, off=None, r=None):
        n, P = len(pos), self.c.people
        if r is None:
            r = np.clip(self.rng.normal(P.diameter_mean, P.diameter_sd, n), 0.25, 0.5) / 2
        self.pos = np.vstack([self.pos, pos]); self.vel = np.vstack([self.vel, vel])
        self.dir = np.append(self.dir, direction); self.v0 = np.append(self.v0, v0)
        self.r = np.append(self.r, r)
        self.id = np.append(self.id, np.arange(self.next_id, self.next_id + n))
        self.gid = np.append(self.gid, gid).astype(int)
        self.gsize = np.append(self.gsize, np.broadcast_to(gsize, n)).astype(int)
        self.off = np.vstack([self.off, np.zeros((n, 2)) if off is None else off])
        self.next_id += n
        self._pairs = None

    def _keep(self, m):
        for k in self.FIELDS:
            setattr(self, k, getattr(self, k)[m])
        self._pairs = None

    def _enter(self):
        """Let due people in where there is room; the rest wait outside."""
        due = np.searchsorted(self.queue[:, 0], self.t, side="right")
        if not due:
            return
        taken, admitted = np.zeros(len(self.queue), bool), []
        rad = self.c.people.diameter_mean / 2
        for sign in (1, -1):
            edge = 0.02 if sign == 1 else self.g.length - 0.02
            near = self.pos[np.abs(self.pos[:, 0] - edge) < 2 * rad + 0.1]
            who = np.flatnonzero(self.queue[:due, 1] == sign)[:200]
            tries = np.clip(self.queue[who, 2, None] + [0, .4, -.4, .8, -.8], rad + .05, self.g.width - rad - .05)
            space = (2 * rad + .05) ** 2
            free = ((edge - near[:, 0]) ** 2 + (tries[:, :, None] - near[:, 1]) ** 2 > space).all(2)
            entered = []                      # most are blocked by people already inside, so few reach this loop
            for k in np.flatnonzero(free.any(1)):
                for y in tries[k][free[k]]:
                    if all((y - other) ** 2 > space for other in entered):
                        entered.append(y); taken[who[k]] = True
                        admitted.append((who[k], edge, y)); break
        if admitted:
            idx = [a[0] for a in admitted]; q = self.queue[idx]
            pos = np.array([a[1:] for a in admitted])
            speed = q[:, 3].copy()
            if len(self.pos):       # do not run into a slow crowd at full speed
                for k, nb in enumerate(cKDTree(self.pos).query_ball_point(pos, 1.0)):
                    if nb:
                        speed[k] = min(speed[k], np.linalg.norm(self.vel[nb], axis=1).mean() + 0.1)
            off = np.stack([q[:, 6] * q[:, 1], q[:, 7]], 1)
            self.add(pos, np.stack([speed * q[:, 1], 0 * speed], 1), q[:, 1], q[:, 3], q[:, 4], q[:, 5], off)
            self.queue = self.queue[~taken]

    # ---- forces ----
    def _neighbours(self):
        skin = 0.3
        if self._pairs is not None:
            d = self.pos - self._ref
            if self.g.periodic:
                d[:, 0] -= self.g.length * np.round(d[:, 0] / self.g.length)
            if (d ** 2).sum(1).max(initial=0) < (skin / 2) ** 2:
                return self._pairs
        p = self.pos
        if self.g.periodic:
            tree = cKDTree(p, boxsize=[self.g.length, 0])
        else:
            tree = cKDTree(p)
        self._pairs = tree.query_pairs(self.c.forces.cutoff + skin, output_type="ndarray")
        self._ref = p.copy()
        return self._pairs

    def _steer(self):
        """Direction each person wants to walk in, and how fast."""
        return self.g.heading(self.pos, self.dir, self.r), self.v0.copy()

    def _near_walls(self):
        """(wall, people close enough to matter), refreshed with the neighbour list."""
        if self._wall_ref is not self._ref:
            self._wall_ref, self._wall_near = self._ref, []
            for x0, y0, x1, y1 in self.g.walls:
                m = np.flatnonzero((self.pos[:, 0] > min(x0, x1) - 1.4) & (self.pos[:, 0] < max(x0, x1) + 1.4)
                                   & (self.pos[:, 1] > min(y0, y1) - 1.4) & (self.pos[:, 1] < max(y0, y1) + 1.4))
                self._wall_near.append(m)
        return zip(self.g.walls, self._wall_near)

    def _wall_forces(self, f):
        """Add the push of every nearby wall to f."""
        F = self.c.forces
        for (x0, y0, x1, y1), who in self._near_walls():
            if not len(who):
                continue
            s = np.array([x1 - x0, y1 - y0]); L2 = s @ s
            u = np.clip(((self.pos[who] - [x0, y0]) @ s) / L2, 0, 1)
            d = self.pos[who] - ([x0, y0] + u[:, None] * s)
            dist = np.sqrt((d ** 2).sum(1)) + 1e-9
            close = dist < 1.0
            if close.any():
                near, dist = who[close], dist[close]
                nv, ov = d[close] / dist[:, None], np.maximum(self.r[near] - dist, 0)
                v = self.vel[near]; tang = v - (v * nv).sum(1)[:, None] * nv
                f[near] += (F.A * np.exp((self.r[near] - dist) / F.B) + F.k * ov)[:, None] * nv \
                    - (F.kappa * ov)[:, None] * tang

    def acceleration(self):
        F, m, n = self.c.forces, self.c.people.mass, len(self.pos)
        e, want = self._steer()
        f = np.zeros((n, 2))
        pr = self._neighbours()
        self.max_overlap = 0.0
        quick = pair_forces(pr, self.pos, self.vel, e, self.dir, self.r, F, m,
                            self.g.length if self.g.periodic else 0.0, self.by_heading) if len(pr) else None
        if quick:
            f, gap, self.max_overlap = quick
            if F.headway > 0:
                want = np.minimum(want, gap / F.headway)
        elif len(pr):                                   # the same in numpy: slower, easier to read
            i, j = pr[:, 0], pr[:, 1]
            d = self.pos[i] - self.pos[j]
            if self.g.periodic:
                d[:, 0] -= self.g.length * np.round(d[:, 0] / self.g.length)
            dist = np.sqrt((d ** 2).sum(1)) + 1e-9
            ok = dist < F.cutoff
            i, j, d, dist = i[ok], j[ok], d[ok], dist[ok]
            nv = d / dist[:, None]                      # points from j to i
            alike = (e[i] * e[j]).sum(1)
            facing = alike < 0 if self.by_heading else self.dir[i] != self.dir[j]
            other_way = alike < F.same_way if self.by_heading else facing
            rij = (self.r[i] + self.r[j]) * np.where(facing, F.turn, 1.0)
            dv = self.vel[j] - self.vel[i]
            cos_i, cos_j = -(e[i] * nv).sum(1), (e[j] * nv).sum(1)  # 1 = straight ahead
            # Repulsion and contact fade within a few B, so only close pairs matter.
            c = np.flatnonzero(dist < rij + 8 * F.B)
            ci, cj, cn = i[c], j[c], nv[c]
            rep = F.A * np.exp((rij[c] - dist[c]) / F.B)
            ov = np.maximum(rij[c] - dist[c], 0)
            self.max_overlap = ov.max(initial=0)
            tang = dv[c] - (dv[c] * cn).sum(1)[:, None] * cn
            body = (F.k * ov)[:, None] * cn + (F.kappa * ov)[:, None] * tang
            lam = F.anisotropy
            wi, wj = lam + (1 - lam) * (1 + cos_i[c]) / 2, lam + (1 - lam) * (1 + cos_j[c]) / 2
            fi, fj = (rep * wi)[:, None] * cn + body, -(rep * wj)[:, None] * cn - body
            for q in (0, 1):
                f[:, q] = np.bincount(ci, fi[:, q], n) + np.bincount(cj, fj[:, q], n)
            if F.sidestep > 0:
                closing = (dv * nv).sum(1)                    # approach speed, m/s
                for a, cos, sgn in ((i, cos_i, 1.0), (j, cos_j, -1.0)):
                    q = np.flatnonzero((cos > 0.5) & (closing > 0))
                    w, en, nq = a[q], e[a[q]], nv[q] * sgn
                    side = en[:, 0] * nq[:, 1] - en[:, 1] * nq[:, 0]
                    push = F.sidestep * m * closing[q] * np.exp(-np.maximum(dist[q] - rij[q], 0))
                    push *= np.where(side >= 0, 1.0, -1.0)
                    f[:, 0] -= np.bincount(w, en[:, 1] * push, n)
                    f[:, 1] += np.bincount(w, en[:, 0] * push, n)
            if F.headway > 0:
                gap = np.full(n, np.inf)
                for a, cos in ((i, cos_i), (j, cos_j)):
                    ahead = (cos > 0) & (F.follow_oncoming | ~other_way) & (dist * np.sqrt(np.maximum(1 - cos ** 2, 0)) < rij)
                    np.minimum.at(gap, a[ahead], np.maximum(dist - rij, 0)[ahead])
                want = np.minimum(want, gap / F.headway)
        self._wall_forces(f)
        acc = (want[:, None] * e - self.vel) / F.tau + f / m
        if F.cohesion > 0 and (self.gsize > 1).any():
            _, inv, cnt = np.unique(self.gid, return_inverse=True, return_counts=True)
            rel = self.pos - self.off
            mean = np.stack([np.bincount(inv, rel[:, c]) / cnt for c in (0, 1)], 1)
            pull = F.cohesion * (mean[inv] - rel)
            size = np.linalg.norm(pull, axis=1, keepdims=True) + 1e-9
            acc += pull * np.minimum(1, F.cohesion_max / size)
        return acc + self.rng.normal(0, F.noise, (n, 2))

    def _leavers(self):
        gone = ((self.dir > 0) & (self.pos[:, 0] > self.g.length)) | ((self.dir < 0) & (self.pos[:, 0] < 0))
        # Anyone pushed back out of the end they came from also leaves.
        return gone | (self.pos[:, 0] < -0.3) | (self.pos[:, 0] > self.g.length + 0.3)

    def _schedule(self, duration):
        return schedule(self.c, self.g, duration, self.rng)

    def step(self):
        dt = self.c.dt
        if len(self.queue):
            self._enter()
        if len(self.pos):
            self.vel += dt * self.acceleration()
            sp = np.linalg.norm(self.vel, axis=1, keepdims=True)
            self.vel *= np.minimum(1, self.c.forces.max_speed / np.maximum(sp, 1e-9))
            self.pos = self.pos + dt * self.vel
            if self.g.periodic:
                self.pos[:, 0] %= self.g.length
            else:
                gone = self._leavers()
                if gone.any():
                    self.exits += [(self.t, s) for s in self.dir[gone]]
                    self._keep(~gone)
        self.t += dt

    def frame(self):
        return np.column_stack([self.id, self.pos, self.vel, self.dir, self.gid, self.gsize])

    def run(self, duration, scheduled=True, progress=None):
        """Return times, frames (one array per saved step) and people waiting outside."""
        if scheduled:
            self.queue = self._schedule(duration)
        every = round(self.c.save_every / self.c.dt)
        times, frames, waiting = [], [], []
        steps = round(duration / self.c.dt)
        for k in range(steps):
            if k % every == 0:
                if progress:
                    progress(k / steps)
                times.append(self.t); frames.append(self.frame())
                waiting.append(int(np.searchsorted(self.queue[:, 0], self.t)))
            self.step()
        return np.array(times), frames, np.array(waiting)
