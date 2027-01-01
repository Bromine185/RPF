"""Physics-guided world model: a JEPA senses how the crowd behaves, and physics keeps count of the people.

The encoder and predictor are those of model.py and start from its self-supervised weights. Their
hidden state only corrects a physical rule, which moves people between 2 m cells once a second:
the number crossing a border is the smallest of how many want to, how many fit through the opening,
and how many fit in the cell beyond. People change only by entering and leaving. Corrections start
at zero, so before training this is plain physics.

encode() and rollout() work like those of model.Model, so training and scoring are the same code.
A summary holds the hidden state, then the people walking right and left, then the queues outside.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .data import PATCH, STEP
from .model import CONTEXT, Model

CELL = 2                    # m
PEOPLE, QUEUES = 8, 2       # summary channels: 4 cells per patch in 2 directions; 2 entrances
COUNT, QUEUE = 10.0, 100.0  # to keep summaries near 1
JAM = 8.0                   # people/m2 at which the simulator's crowds stop
FULL = 9.0                  # people/m2 that fit in a cell
THROUGH = 2.0               # people/s per metre of opening; about 1.9 measured at gaps
SPREAD = 0.03               # share of a cell drifting to each side per second
NUDGES = 7                  # speed and drift per direction, room, opening along and across


def walking_speed(density):
    """Weidmann's rule, with the density at which the simulator's crowds stop."""
    return 1.34 * (1 - torch.exp(-1.913 * (1 / density.clamp(0.05, JAM) - 1 / JAM)))


def openings(floor):
    """floor (B, 100, 12) -> walkable m2 per cell, open metres between cells along and across, and
    the way to walk (B, 2, 50, 6) along and across for people going right and left."""
    pairs = lambda f, axis: f.unflatten(axis, (-1, CELL)).sum(axis + 1)
    area = pairs(pairs(floor, 1), 2)
    along = pairs(torch.minimum(floor[:, 1:-1:2], floor[:, 2::2]), 2)
    across = pairs(torch.minimum(floor[:, :, 1:-1:2], floor[:, :, 2::2]), 1)
    # Everyone heads for the nearest point of the narrowest column, as in the simulator.
    y1 = torch.arange(floor.shape[2], device=floor.device) + 0.5
    width = floor.sum(2); narrow, gate = width.min(1)
    middle = (floor.gather(1, gate[:, None, None].expand(-1, 1, len(y1)))[:, 0] * y1).sum(1) / narrow
    half = (narrow / 2 - 0.4).clamp(min=0)
    x = (torch.arange(area.shape[1], device=floor.device) + 0.5) * CELL
    y = (torch.arange(area.shape[2], device=floor.device) + 0.5) * CELL
    side = torch.maximum(torch.minimum(y[None], (middle + half)[:, None]), (middle - half)[:, None]) - y
    ahead = (gate + 0.5)[:, None] - x
    ahead = torch.stack([ahead, -ahead], 1)[..., None]
    steer = (ahead > 0) & (narrow < width.max(1).values - 1e-3)[:, None, None, None]
    side = side[:, None, None].expand(-1, 2, len(x), -1)
    far = torch.sqrt(ahead ** 2 + side ** 2 + 1e-6)
    return area, along, across, torch.where(steer, ahead / far, 1.0), torch.where(steer, side / far, 0.0)


def zero(layer):
    nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    return layer


class WorldModel(nn.Module):
    def __init__(self, dim=32, width=64):
        super().__init__()
        self.dim, self.out_dim = dim, dim + PEOPLE + QUEUES
        self.jepa = Model(dim)
        self.queue = nn.Linear(2 * dim, 2)
        self.crowding = zero(nn.Conv2d(PEOPLE + QUEUES, self.jepa.predictor.inp.out_channels, 1))
        self.nudge = nn.Sequential(nn.Conv2d(self.out_dim + 1, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, width, 1), nn.GELU(),
                                   zero(nn.Conv2d(width, NUDGES * 4, 1)), nn.PixelShuffle(PATCH // CELL))

    def count(self, z):
        """Summaries, channels last -> people. Nothing to learn: the summary holds them."""
        return z[..., self.dim:self.dim + PEOPLE].float().sum(-1) * COUNT

    def forward(self, g, arrive, floor):
        """Summary now, and at every step ahead. One call, so that the graphics card can record and replay it."""
        z = self.encode(g, floor)
        return z[:, -1], self.rollout(z, arrive, floor, arrive.shape[1])

    def encode(self, g, floor):
        """(B, T, 4, X, Y) and (B, X, Y) -> (B, T, out_dim, x, y)"""
        h = self.jepa.encode(g, floor)
        n = F.avg_pool2d(g[:, :, ::3].flatten(0, 1), CELL) * CELL ** 2
        n = torch.stack([n[:, 0] + n[:, 1], n[:, 0] - n[:, 1]], 1) / 2
        ends = torch.cat([h[..., :3, :].mean((-2, -1)), h[..., -3:, :].mean((-2, -1))], -1)
        return self.pack(h, n.unflatten(0, h.shape[:2]), F.softplus(self.queue(ends)) * QUEUE)

    def pack(self, h, n, queue):
        n = F.pixel_unshuffle(n.flatten(0, -4), PATCH // CELL).unflatten(0, n.shape[:-3]) / COUNT
        return torch.cat([h, n, (queue / QUEUE)[..., None, None].expand(*queue.shape, *h.shape[-2:])], -3)

    def predict(self, h, arrive, floor, crowd):
        """The JEPA's predictor, also told where the people are now."""
        p = self.jepa.predictor
        a = torch.zeros_like(h[:, 0, :1]); a[:, 0, 0] = arrive[:, :1] / 20; a[:, 0, -1] = arrive[:, 1:] / 20
        x = p.inp(torch.cat([h.flatten(1, 2), a, floor], 1)) + self.crowding(crowd)
        for b in p.blocks:
            x = x + b(x)
        return h[:, -1] + p.out(x)

    def move(self, n, queue, due, nudge, place):
        """One second. n: (B, 2, 50, 6) people going right and left; queue, due: (B, 2), left and right entrance."""
        area, along, across, ex, ey = place
        speed, drift, more = nudge[:, 0:2], nudge[:, 2:4], (2 * torch.tanh(nudge[:, 4:] / 2)).exp()
        everyone = n.sum(1)
        # People heed the crowd ahead as much as the one around them, so the front of a jam can walk off.
        density = everyone / area.clamp(min=0.5)
        felt = torch.stack([density + F.pad(density[:, 1:], (0, 0, 0, 1)), density + F.pad(density[:, :-1], (0, 0, 1, 0))], 1) / 2
        pace = walking_speed(felt) * (2 * torch.tanh(speed / 2)).exp() / CELL
        ahead, side = pace * ex, pace * ey + 0.3 * torch.tanh(drift)
        up, down = F.relu(side) + SPREAD, F.relu(-side) + SPREAD
        k = (0.9 / (ahead + up + down)).clamp(max=1) * n                # at most 90% of a cell moves on
        ahead, up, down = ahead * k, up[..., :-1] * k[..., :-1], down[..., 1:] * k[..., 1:]
        r, l = ahead[:, 0, :-1], ahead[:, 1, 1:]
        fits = THROUGH * along * (more[:, 1, :-1] + more[:, 1, 1:]) / 2
        k = (fits / (r + l + 1e-4)).clamp(max=1); r, l = r * k, l * k
        fits = THROUGH * across * (more[:, 2, :, :-1] + more[:, 2, :, 1:]) / 2
        k = (fits / (up + down).sum(1).add(1e-4)).clamp(max=1)[:, None]; up, down = up * k, down * k
        queue = queue + due
        ends = torch.stack([more[:, 1, 0], more[:, 1, -1]], 1)          # (B, 2, 6): room to enter, per cell
        come = torch.minimum(queue[..., None] / ends.shape[-1], 2 * THROUGH * ends)
        enter = torch.stack([F.pad(come[:, 0, None], (0, 0, 0, n.shape[2] - 1)), F.pad(come[:, 1, None], (0, 0, n.shape[2] - 1, 0))], 1)
        # What each cell is offered, and the share it has room for.
        steps = torch.stack([F.pad(r, (0, 0, 1, 0)), F.pad(l, (0, 0, 0, 1))], 1)
        ups, downs = F.pad(up, (1, 0)), F.pad(down, (0, 1))
        offered = (steps + ups + downs + enter).sum(1)
        share = (F.relu(FULL * area * more[:, 0] - everyone) / (offered + 1e-4)).clamp(max=1)[:, None]
        arrived = (steps + ups + downs + enter) * share
        gone = torch.stack([F.pad((steps * share)[:, 0, 1:], (0, 0, 0, 1)), F.pad((steps * share)[:, 1, :-1], (0, 0, 1, 0))], 1) \
            + F.pad((ups * share)[..., 1:], (0, 1)) + F.pad((downs * share)[..., :-1], (1, 0))
        out = torch.stack([F.pad(ahead[:, 0, -1:], (0, 0, n.shape[2] - 1, 0)), F.pad(ahead[:, 1, :1], (0, 0, 0, n.shape[2] - 1))], 1)
        return n + arrived - gone - out, queue - (enter * share).sum((2, 3)), out.sum((2, 3))

    def rollout(self, z, arrive, floor, steps):
        """z: (B, CONTEXT, out_dim, x, y); arrive: (B, steps, 2). Returns (B, steps, out_dim, x, y)."""
        h, crowd = list(z[:, :, :self.dim].unbind(1)), z[:, -1, self.dim:]
        n, queue = F.pixel_shuffle(crowd[:, :PEOPLE], PATCH // CELL) * COUNT, crowd[:, PEOPLE:, 0, 0] * QUEUE
        place, patches, out = openings(floor), F.avg_pool2d(floor[:, None], PATCH), []
        for k in range(steps):
            h.append(self.predict(torch.stack(h[-CONTEXT:], 1), arrive[:, k], patches, crowd))
            nudge = self.nudge(torch.cat([h[-1], crowd, patches], 1))
            for _ in range(STEP):
                n, queue, _ = self.move(n, queue, arrive[:, k] / STEP, nudge, place)
            out.append(self.pack(h[-1], n, queue)); crowd = out[-1][:, self.dim:]
        return torch.stack(out, 1)
