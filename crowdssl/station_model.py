"""The JEPA of model.py and the physics-guided world model of world_model.py, for the three-level station.

Both see the same things: who stands where on each layer, who is due at which door, the floor plan, how fast
people can walk on each part of it, and the routes they usually take. The JEPA learns the rest. The world model
also moves people from cell to cell once a second, so nobody can appear, vanish or squeeze through a wall.

Grids are (B, T, 12, X, Y): people, movement along x and y, and people off a train minus people from the street,
each for the ground, the bridge and the subway. Arrivals are (B, steps, 2, cells): off a train, from the street.
"""
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import cuda
from .data import PATCH, SCALE, STEP
from .model import CONTEXT, CrushHead, Encoder, Model, Predictor, channels_last, lean
from .station_data import BACK, CELL, EAST, FLOW, LAYERS, LEAVE, NORTH, SOUTH, WEST, ways
from .world_model import COUNT, FULL, JAM, walking_speed, zero

PLAN = 6 * LAYERS                       # floor area, walking speed, and the usual way to go (x, y) for each kind of person
DUE, QUEUE = 5.0, 10.0                  # people due per patch and step, and queueing per patch, to keep inputs near 1
CROWD = 2 * LAYERS * (PATCH // CELL) ** 2       # summary channels that hold the people
DOOR = 2 * FLOW                         # people/s who can enter a cell from a train or the street
NUDGES = 16                             # per cell: 6 ways out and speed for each kind of person, room, openings
MOST = 0.9                              # share of the people in a cell who can take one way out in a second
FIRMNESS = 3.0                          # the network can make a way out at most e^3 times likelier, or less likely


def grid(values, at, shape):
    """Values per cell (..., cells) -> (..., layers, x, y)."""
    out = values.new_zeros(*values.shape[:-1], int(np.prod(shape)))
    return out.index_copy(-1, at, values).unflatten(-1, shape)


def take(v, i):
    """v[..., i]. Its gradient is several times faster to work out than PyTorch's for v[..., i], and the same."""
    return v.index_select(-1, i.flatten()).unflatten(-1, i.shape)


class Plan(nn.Module):
    """What never changes about the station. Not saved with the weights."""
    def __init__(self):
        super().__init__(); self.links = None
        w = ways(); f = w.floor; self.shape = f.shape; x, y = (n * CELL // PATCH for n in f.shape[1:]); self.patches = x, y
        keep = lambda k, v: self.register_buffer(k, torch.as_tensor(np.asarray(v)), persistent=False)
        real = lambda v: np.asarray(v, np.float32)
        patch = f.place[:, 1] * CELL // PATCH * y + f.place[:, 2] * CELL // PATCH
        keep("at", f.at); keep("patch", patch); keep("used", np.unique(patch)); keep("area", real(f.area))
        keep("door", w.door); keep("door_share", real(w.door / np.maximum(np.bincount(patch, w.door, x * y), 1)[patch]))
        keep("pace", real(w.pace)); keep("usual", real(w.usual)); keep("next", w.to)
        keep("open", np.pad(w.open, ((0, 0), (0, 1)), constant_values=True))
        # People/s through each border, and where the same border is listed for the cell on its other side.
        keep("fits", real(w.fits)); n = len(f.at)
        keep("back", np.where(w.to < n, w.to * 5 + BACK, n * 5))
        u = self.usual; head = torch.stack([u[..., EAST] - u[..., WEST], u[..., SOUTH] - u[..., NORTH]], 1).flatten(0, 1)
        plan = grid(torch.cat([self.area[None] / CELL ** 2, self.pace[None], head]), self.at, self.shape).flatten(0, 1)
        keep("plan", plan); keep("coarse", F.avg_pool2d(plan, PATCH // CELL))
        keep("mask", (torch.bincount(self.patch, minlength=x * y) > 0).float().view(x, y))

    def physics(self):
        """What the CUDA version of the physics needs to know about the station."""
        if self.links is None or self.links[0].device != self.next.device:
            self.links = self.next.int().contiguous(), self.back.int().contiguous()
        return *self.links, self.area, self.pace, self.fits, (("CELL", float(CELL)), ("JAM", JAM), ("FULL", FULL), ("DOOR", DOOR), ("MOST", MOST))

    def due(self, arrive):
        """(B, 2, cells) -> (B, 2, x, y)"""
        return arrive.new_zeros(*arrive.shape[:-1], self.mask.numel()).index_add(-1, self.patch, arrive).unflatten(-1, self.patches)


def half(v):
    """Map filters run in half precision on the graphics card, for speed and memory; the physics never does."""
    return torch.autocast(v.device.type, torch.bfloat16, enabled=v.device.type == "cuda")


# Trainable values, about. 10m: 2.5 times as wide and about 1.5 times as deep, with twice the summary and the same shape.
SIZES = {"1m": dict(dim=32, width=32, depths=(1, 2, 2), project=128, pred_width=96, pred_depth=4),
         "10m": dict(dim=64, width=80, depths=(2, 3, 4), project=256, pred_width=256, pred_depth=6)}


def jepa_parts(size):
    """Encoder and predictor, as in the corridor but for 2 m cells, three layers and the station plan."""
    scale = np.repeat(SCALE * CELL, LAYERS).astype(np.float32); s = SIZES[size]
    e = Encoder(s["dim"], s["width"], scale, PLAN, PATCH // CELL // 2, s["depths"], s["project"]); e.lean = size != "1m"      # else 6 GB is too little
    return e, Predictor(s["dim"], s["pred_width"], s["pred_depth"], told=2 + PLAN)


class StationModel(Model):
    """The JEPA. encode() and rollout() take the same arguments as in the corridor; `floor` is not needed."""
    def __init__(self, size="1m"):
        nn.Module.__init__(self); dim = SIZES[size]["dim"]
        self.out_dim, self.plan = dim, Plan(); self.encoder, self.predictor = jepa_parts(size)
        self.walkable = float(self.plan.mask.mean())
        # A single layer is not enough: it cannot read even the crowd of this moment from a good summary.
        self.people = nn.Sequential(nn.Conv2d(dim, 256, 1), nn.GELU(), nn.Conv2d(256, 256, 1), nn.GELU(), nn.Conv2d(256, LAYERS, 1))

    def occupied(self, g):
        return (F.avg_pool2d(g[:, :, :LAYERS].sum(2), PATCH // CELL) > 0).float()

    def encode(self, g, floor=None):
        """(B, T, 12, X, Y) -> (B, T, dim, x, y)"""
        g, (B, T) = g.flatten(0, 1), g.shape[:2]
        with half(g):
            z = self.encoder(g, self.plan.plan.expand(len(g), -1, -1, -1))
        return (z.float() * self.plan.mask).unflatten(0, (B, T))

    def predict(self, zs, arrive, more=0):
        """zs: the last CONTEXT summaries; arrive: (B, 2, cells). The summary one step later."""
        told = torch.cat([self.plan.due(arrive) / DUE, self.plan.coarse.expand(len(arrive), -1, -1, -1)], 1)
        with half(zs):
            z = lean(self.predictor.step, zs, told, more) if self.encoder.lean else self.predictor.step(zs, told, more)
        return z.float() * self.plan.mask

    def rollout(self, z, arrive, floor=None, steps=None):
        zs = list(z.unbind(1))
        for k in range(steps or arrive.shape[1]):
            zs.append(self.predict(torch.stack(zs[-CONTEXT:], 1), arrive[:, k]))
        return torch.stack(zs[CONTEXT:], 1)

    def separate(self, steps):
        """A head-count network of its own for each of these forecast times, in steps."""
        self.reads = nn.ModuleDict({str(h): copy.deepcopy(self.people) for h in steps})

    def count(self, z, ahead=None):
        """Summaries (B, T, dim, x, y) -> people on each layer of each patch (B, T, 3, x, y). `ahead`: how many steps
        ahead they are, to use the network for that time; without it, the one shared by all times."""
        floor = (self.people if ahead is None else self.reads[str(ahead)])(take(z.flatten(0, 1).flatten(2), self.plan.used)[..., None])[..., 0] * COUNT      # nobody is off the floor
        return floor.new_zeros(*floor.shape[:2], self.plan.mask.numel()).index_copy(2, self.plan.used, floor).unflatten(2, self.plan.patches).unflatten(0, z.shape[:2])


class StationWorldModel(nn.Module):
    """The JEPA senses how the crowd behaves, physics keeps count. A summary holds the hidden state, the people
    in each cell (off a train, from the street), and the queues at the doors. Starts as plain physics."""
    def __init__(self, size="1m", width=64):
        super().__init__(); dim = SIZES[size]["dim"]
        self.dim, self.out_dim = dim, dim + CROWD + 2
        self.jepa = StationModel(size); self.queue = nn.Conv2d(dim, 2, 1); nn.init.constant_(self.queue.bias, -3.0)
        self.crowding = zero(nn.Conv2d(CROWD + 2, self.jepa.predictor.inp.out_channels, 1))
        self.nudge = nn.Sequential(nn.Conv2d(self.out_dim + PLAN, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, width, 1), nn.GELU(),
                                   zero(nn.Conv2d(width, NUDGES * CROWD // 2, 1)), nn.PixelShuffle(PATCH // CELL))
        self.jepa.people.requires_grad_(False)              # not used: the summary holds the count

    @property
    def plan(self):
        return self.jepa.plan

    def count(self, z, ahead=None):
        return z[:, :, self.dim:self.dim + CROWD].unflatten(2, (2, LAYERS, -1)).sum((2, 4)) * COUNT

    def pack(self, h, n, queue):
        """(B, dim, x, y) and people and queues per cell (B, 2, cells) -> (B, out_dim, x, y)"""
        n = F.pixel_unshuffle(grid(n, self.plan.at, self.plan.shape).flatten(1, 2), PATCH // CELL)
        return torch.cat([h, n / COUNT, self.plan.due(queue) / QUEUE], 1)

    def unpack(self, z):
        h, n, queue = z.split([self.dim, CROWD, 2], 1)
        n = take(F.pixel_shuffle(n, PATCH // CELL).unflatten(1, (2, LAYERS)).flatten(2), self.plan.at) * COUNT
        return h, n, take(queue.flatten(2), self.plan.patch) * self.plan.door_share * QUEUE

    def encode(self, g, floor=None):
        h = self.jepa.encode(g); g = g.flatten(0, 1).unflatten(1, (4, LAYERS)).flatten(2)[..., self.plan.at]
        n = torch.stack([g[:, 0] + g[:, 3], g[:, 0] - g[:, 3]], 1) / 2; f = h.flatten(0, 1)
        queue = take(F.softplus(self.queue(f)).flatten(2), self.plan.patch) * self.plan.door_share * QUEUE
        return self.pack(f, n, queue).unflatten(0, h.shape[:2])

    def move(self, n, queue, due, ways, pace, room, through):
        """One second. n, queue, due: (B, 2, cells). ways: (B, 2, cells, 6), the share of people taking each way
        out; pace (B, 2, cells), room and through (B, cells) are corrections, 1 for none."""
        p = self.plan; there = lambda v: take(F.pad(v, (0, 1)), p.next); back = lambda v: take(F.pad(v.flatten(-2), (0, 1)), p.back)
        everyone = n.sum(1); density = everyone / p.area.clamp(min=0.5)
        # People heed the crowd ahead as much as the one around them, so the front of a jam can walk off.
        felt = torch.cat([(density[..., None] + there(density)) / 2, density[..., None]], -1)
        speed = walking_speed(felt) * p.pace[:, None] / CELL
        want = n[..., None] * ways * (speed[:, None] * pace[..., None]).clamp(max=MOST)
        go, leave = want[..., :LEAVE], want[..., LEAVE]
        both = go.sum(1); both = both + back(both)                          # two-way traffic shares an opening
        go = go * (p.fits * (through[..., None] + there(through)) / 2 / (both + 1e-4)).clamp(max=1)[:, None]
        queue = queue + due; enter, come = queue.clamp(max=DOOR), back(go)
        share = (F.relu(FULL * p.area * room - everyone) / (come.sum((1, 3)) + enter.sum(1) + 1e-4)).clamp(max=1)
        gone = (go * there(share)[:, None]).sum(-1)
        return n + (come.sum(-1) + enter) * share[:, None] - gone - leave, queue - enter * share[:, None], leave

    def decide(self, z):
        """The network's corrections for the next step: ways out, pace, room and openings, per cell."""
        p = self.plan
        with half(z):
            k = self.nudge(channels_last(torch.cat([z, p.coarse.expand(len(z), -1, -1, -1)], 1)))
        k = take(k.float().unflatten(1, (NUDGES, LAYERS)).flatten(2), p.at)
        odds = (p.usual + 1e-4).log() + FIRMNESS * torch.tanh(k[:, :12].unflatten(1, (2, 6)).transpose(2, 3) / FIRMNESS)
        k = (2 * torch.tanh(k[:, 12:] / 2)).exp()
        return odds.masked_fill(~p.open, -1e9).softmax(-1), k[:, :2], k[:, 2], k[:, 3]

    def advance(self, n, queue, due, z):
        """STEP seconds of walking, after one look at the summary."""
        plans = self.decide(z)
        if n.is_cuda:                                           # the same, as one piece of CUDA: many times faster
            return cuda.Walk.apply(self.plan.physics(), n, queue, due / STEP, *plans)
        for _ in range(STEP):
            n, queue, _ = self.move(n, queue, due / STEP, *plans)
        return n, queue

    def rollout(self, z, arrive, floor=None, steps=None):
        hs = list(z[:, :, :self.dim].unbind(1)); _, n, queue = self.unpack(z[:, -1]); now, out = z[:, -1], []
        for k in range(steps or arrive.shape[1]):
            with half(now):
                crowding = self.crowding(channels_last(now[:, self.dim:]))
            hs.append(self.jepa.predict(torch.stack(hs[-CONTEXT:], 1), arrive[:, k], crowding))
            step = n, queue, arrive[:, k], torch.cat([hs[-1], now[:, self.dim:]], 1)
            n, queue = self.advance(*step) if n.is_cuda else lean(self.advance, *step)     # our CUDA stores little; PyTorch's version would fill the memory
            now = self.pack(hs[-1], n, queue); out.append(now)
        return torch.stack(out, 1)


class StationCrush(CrushHead):
    """Will a crush start during this step, if none has yet? Chances over many steps add up to one for any time
    ahead, so a later deadline is never less likely. Only patches with floor are asked."""
    def __init__(self, dim):
        super().__init__(dim, floor=PLAN, answers=1); p = Plan(); nn.init.constant_(self.net[2].bias, -5.0)     # crushes are rare
        self.register_buffer("used", p.used, persistent=False); self.register_buffer("coarse", p.coarse, persistent=False)

    def forward(self, z):
        """z: (B, 2 + steps, dim, x, y): the summary when the forecast was made, the one just before these steps, and
        the steps themselves. Returns log odds (B, steps)."""
        z = z.flatten(-2)[..., self.used, None]; B, steps = len(z), z.shape[1] - 2
        z = torch.stack([z[:, :1].expand(-1, steps, -1, -1, -1), z[:, 1:-1], z[:, 2:]], 2).flatten(0, 1)
        return self.worst(z, self.coarse.flatten(-2)[..., self.used, None].expand(len(z), -1, -1, -1)).view(B, steps)
