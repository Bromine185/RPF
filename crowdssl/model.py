"""Encoder, predictor and the loss. No contrastive terms, teacher network or stop-gradient."""
import torch
from torch import nn
import torch.nn.functional as F
from .data import PATCH, SCALE

CONTEXT = 4         # past summaries the predictor sees, STEP seconds apart
ROLLOUT = 4         # steps rolled forward in training


class Block(nn.Module):
    """ConvNeXt-style block."""
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 7, padding=3, groups=c), nn.GroupNorm(1, c),
                                 nn.Conv2d(c, 4 * c, 1), nn.GELU(), nn.Conv2d(4 * c, c, 1))

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    """Grid (B, 4, X, Y) -> summary z (B, dim, X/4, Y/4). A floor mask marks walkable cells."""
    def __init__(self, dim=32, width=32):
        super().__init__()
        w = width
        self.register_buffer("scale", torch.tensor(SCALE)[:, None, None])
        self.body = nn.Sequential(
            nn.Conv2d(5, w, 3, padding=1), Block(w),
            nn.Conv2d(w, 2 * w, 2, 2), Block(2 * w), Block(2 * w),
            nn.Conv2d(2 * w, 3 * w, 2, 2), Block(3 * w), Block(3 * w))
        self.project = nn.Sequential(nn.Conv2d(3 * w, 128, 1), nn.BatchNorm2d(128), nn.GELU(), nn.Conv2d(128, dim, 1))

    def forward(self, g, floor=None):
        if floor is None:
            floor = torch.ones_like(g[:, :1])
        return self.project(self.body(torch.cat([g / self.scale, floor], 1)))


class Predictor(nn.Module):
    """Last CONTEXT summaries + arrivals in the next step -> summary one step later."""
    def __init__(self, dim=32, width=96, depth=4):
        super().__init__()
        self.inp = nn.Conv2d(CONTEXT * dim + 1, width, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.GroupNorm(1, width), nn.GELU(), nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(1, width), nn.GELU(), nn.Conv2d(width, width, 3, padding=1)) for _ in range(depth))
        self.out = nn.Conv2d(width, dim, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)   # starts as "nothing changes"

    def forward(self, zs, arrive):
        """zs: (B, CONTEXT, dim, X, Y); arrive: (B, 2), people due at the left and right end."""
        B, C, D, X, Y = zs.shape
        a = zs.new_zeros(B, 1, X, Y)
        a[:, 0, 0] = arrive[:, :1] / 20                  # people enter at the end columns
        a[:, 0, -1] = arrive[:, 1:] / 20
        h = self.inp(torch.cat([zs.reshape(B, C * D, X, Y), a], 1))
        for b in self.blocks:
            h = h + b(h)
        return zs[:, -1] + self.out(h)


class Model(nn.Module):
    def __init__(self, dim=32, width=32, pred_width=96):
        super().__init__()
        self.encoder, self.predictor = Encoder(dim, width), Predictor(dim, pred_width)

    def encode(self, g):
        """(B, T, 4, X, Y) -> (B, T, dim, x, y)"""
        return self.encoder(g.flatten(0, 1)).unflatten(0, g.shape[:2])

    def rollout(self, z, arrive, steps):
        """z: (B, CONTEXT, ...); arrive: (B, steps, 2). Returns (B, steps, ...)."""
        zs = list(z.unbind(1))
        for k in range(steps):
            zs.append(self.predictor(torch.stack(zs[-CONTEXT:], 1), arrive[:, k]))
        return torch.stack(zs[-steps:], 1)


def sigreg(z, weight=None, directions=1024, knots=17):
    """Push z (..., N, dim) towards a standard bell curve; 0 is a perfect match.

    Epps-Pulley test on random 1-D projections, as in LeJEPA (arXiv 2511.08544).
    weight (..., N) is 1 for samples to use and 0 for the rest.
    """
    if weight is None:
        weight = torch.ones_like(z[..., 0])
    u = F.normalize(torch.randn(z.shape[-1], directions, device=z.device), dim=0)
    t = torch.linspace(0, 3, knots, device=z.device)
    bell = torch.exp(-t ** 2 / 2)
    trapezoid = torch.full_like(t, 2 * 3 / (knots - 1)); trapezoid[[0, -1]] /= 2
    x = (z @ u)[..., None] * t                                    # (..., N, directions, knots)
    n = weight.sum(-1).clamp(min=1)
    w = (weight / n[..., None])[..., None, None]
    err = ((x.cos() * w).sum(-3) - bell) ** 2 + (x.sin() * w).sum(-3) ** 2
    return ((err * bell * trapezoid).sum(-1).mean(-1) * n).mean()


def patches_with_people(g):
    """(B, T, 4, X, Y) -> (B, T, x, y), 1 where somebody stands."""
    return (F.avg_pool2d(g[:, :, 0], PATCH) > 0).float()


def ssl_loss(model, g, arrive, lam=0.5, per_window=8, directions=256):
    """g: (B, CONTEXT + ROLLOUT, 4, X, Y); arrive[:, k]: people due between frames k and k + 1."""
    z = model.encode(g)
    pred = model.rollout(z[:, :CONTEXT], arrive[:, CONTEXT - 1:-1], z.shape[1] - CONTEXT)
    error = F.mse_loss(pred, z[:, CONTEXT:])
    # Per time step, on a few random occupied patches of each window: empty patches SHOULD
    # look alike, and neighbouring patches are near-copies.
    B, T, D = z.shape[:3]
    flat, occupied = z.flatten(3).transpose(2, 3), patches_with_people(g).flatten(2)
    pick = torch.rand_like(occupied).topk(per_window, -1).indices
    s = flat.gather(2, pick[..., None].expand(-1, -1, -1, D)).transpose(0, 1).flatten(1, 2)
    w = occupied.gather(2, pick).transpose(0, 1).flatten(1, 2)
    reg = sigreg(s, w, directions)
    return error + lam * reg, error.detach(), reg.detach()
