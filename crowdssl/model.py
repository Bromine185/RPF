"""Encoder, predictor and the loss. No contrastive terms, teacher network or stop-gradient."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from . import cuda
from .data import PATCH, SCALE

CONTEXT = 4         # past summaries the predictor sees, STEP seconds apart
ROLLOUT = 4         # steps rolled forward in training


class Norm(nn.GroupNorm):
    """Stays in half precision where the filters around it do. PyTorch would go to full precision and back, which took half the time."""
    def forward(self, x):
        if x.dtype != torch.bfloat16:
            return super().forward(x)
        with torch.autocast(x.device.type, enabled=False):
            return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


def channels_last(x):
    """The layout our fast layers want, where filters run in half precision on the graphics card."""
    return x.contiguous(memory_format=torch.channels_last) if x.is_cuda and torch.is_autocast_enabled("cuda") else x


def bare(f, x):
    """The filter f without its bias. One cell wide, it is a matrix product, which is a little faster."""
    if f.kernel_size == (1, 1):
        return F.linear(x.permute(0, 2, 3, 1), f.weight.flatten(1)).permute(0, 3, 1, 2)
    return F.conv2d(x, f.weight, None, f.stride, f.padding, groups=f.groups)


class Block(nn.Module):
    """ConvNeXt-style block."""
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 7, padding=3, groups=c), Norm(1, c),
                                 nn.Conv2d(c, 4 * c, 1), nn.GELU(), nn.Conv2d(4 * c, c, 1))

    def forward(self, x):
        if not cuda.fits(x):
            return x + self.net(x)
        wide, norm, up, _, down = self.net                      # the same, without turning the map round or passing over it again for each bias
        h = cuda.NormLayer.apply(bare(wide, x), wide.bias, norm.weight, norm.bias, norm.eps, 0)
        return cuda.AddLayer.apply(x, bare(down, cuda.GeluLayer.apply(bare(up, h), up.bias)), down.bias)


def lean(f, *x):
    """f(*x), worked out again in the backward pass instead of stored: the same result with far less memory, but slower."""
    return checkpoint(f, *x, use_reentrant=False) if torch.is_grad_enabled() else f(*x)


class Encoder(nn.Module):
    """Grid (B, 4, X, Y) -> summary z (B, dim, X/4, Y/4). A floor mask marks walkable cells.

    The station has more channels and 2 m cells: then `shrink` is 1, as a patch is only 2 cells wide."""
    lean = False

    def __init__(self, dim=32, width=32, scale=SCALE, floor=1, shrink=2, depths=(1, 2, 2), project=128):
        super().__init__()
        w = width; blocks = lambda n, c: (Block(c) for _ in range(n))
        self.register_buffer("scale", torch.as_tensor(scale)[:, None, None])
        self.body = nn.Sequential(
            nn.Conv2d(len(scale) + floor, w, 3, padding=1), *blocks(depths[0], w),
            nn.Conv2d(w, 2 * w, 2, 2), *blocks(depths[1], 2 * w),
            nn.Conv2d(2 * w, 3 * w, shrink, shrink), *blocks(depths[2], 3 * w))
        self.project = nn.Sequential(nn.Conv2d(3 * w, project, 1), nn.BatchNorm2d(project), nn.GELU(), nn.Conv2d(project, dim, 1))

    def forward(self, g, floor):
        x = torch.cat([g / self.scale, floor], 1)
        for layer in self.body:
            x = lean(layer, x) if self.lean else layer(x)
        return self.project(x)


class Predictor(nn.Module):
    """Last CONTEXT summaries + arrivals in the next step + floor -> summary one step later."""
    def __init__(self, dim=32, width=96, depth=4, told=2):
        super().__init__()
        self.inp = nn.Conv2d(CONTEXT * dim + told, width, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            Norm(1, width), nn.GELU(), nn.Conv2d(width, width, 3, padding=1),
            Norm(1, width), nn.GELU(), nn.Conv2d(width, width, 3, padding=1)) for _ in range(depth))
        self.out = nn.Conv2d(width, dim, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)   # starts as "nothing changes"

    def forward(self, zs, arrive, floor):
        """zs: (B, CONTEXT, dim, X, Y); arrive: (B, 2), people due at the left and right end; floor: (B, 1, X, Y)"""
        B, C, D, X, Y = zs.shape
        a = zs.new_zeros(B, 1, X, Y)
        a[:, 0, 0] = arrive[:, :1] / 20                  # people enter at the end columns
        a[:, 0, -1] = arrive[:, 1:] / 20
        return self.step(zs, torch.cat([a, floor], 1))

    def step(self, zs, told, more=0):
        """told: maps of who is due and of the floor; more: anything to add to the first layer."""
        h = self.inp(channels_last(torch.cat([zs.flatten(1, 2), told], 1))) + more
        fast = cuda.fits(h)
        for b in self.blocks:
            h = self.fast(b, h) if fast else h + b(h)
        return zs[:, -1] + self.out(h)

    def fast(self, b, h):
        """h + b(h) in fewer passes over the map."""
        n1, _, c1, n2, _, c2 = b
        x = bare(c1, cuda.NormLayer.apply(h, None, n1.weight, n1.bias, n1.eps, 1))
        x = bare(c2, cuda.NormLayer.apply(x, c1.bias, n2.weight, n2.bias, n2.eps, 1))
        return cuda.AddLayer.apply(h, x, c2.bias)


class CrushHead(nn.Module):
    """Summaries now and at both warning times -> two scores: crush starts within 30 s, within 60 s.

    Each patch gets a score and the worst patches decide, because labels say when, not where.
    """
    def __init__(self, dim=32, width=64, floor=1, answers=2):
        super().__init__()
        self.norm = nn.BatchNorm2d(3 * dim)
        self.net = nn.Sequential(nn.Conv2d(3 * dim + floor, width, 1), nn.GELU(), nn.Conv2d(width, answers, 1))

    def forward(self, z, floor):
        """z: (B, 3, dim, x, y); floor: (B, X, Y). Returns (B, 2)."""
        return self.worst(z, F.avg_pool2d(floor[:, None], PATCH))

    def worst(self, z, floor):
        h = self.net(torch.cat([self.norm(z.flatten(1, 2)), floor], 1)).flatten(2)
        return h.logsumexp(-1) - np.log(h.shape[-1])


class Model(nn.Module):
    walkable = 1.0      # share of the patches that have any floor

    def occupied(self, g):
        return patches_with_people(g)

    def __init__(self, dim=32, width=32, pred_width=96):
        super().__init__()
        self.encoder, self.predictor = Encoder(dim, width), Predictor(dim, pred_width)

    def encode(self, g, floor):
        """(B, T, 4, X, Y) and (B, X, Y) -> (B, T, dim, x, y)"""
        f = floor[:, None, None].expand(-1, g.shape[1], -1, -1, -1)
        return self.encoder(g.flatten(0, 1), f.flatten(0, 1)).unflatten(0, g.shape[:2])

    def rollout(self, z, arrive, floor, steps):
        """z: (B, CONTEXT, ...); arrive: (B, steps, 2). Returns (B, steps, ...)."""
        zs, f = list(z.unbind(1)), F.avg_pool2d(floor[:, None], PATCH)
        for k in range(steps):
            zs.append(self.predictor(torch.stack(zs[-CONTEXT:], 1), arrive[:, k], f))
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


def ssl_loss(model, g, arrive, floor, lam=0.5, per_window=8, directions=256):
    """g: (B, CONTEXT + steps, 4, X, Y); arrive[:, k]: people due between frames k and k + 1."""
    z = model.encode(g, floor)
    pred = model.rollout(z[:, :CONTEXT], arrive[:, CONTEXT - 1:-1], floor, z.shape[1] - CONTEXT)
    error = F.mse_loss(pred, z[:, CONTEXT:]) / model.walkable
    # Per time step, on a few random occupied patches of each window: empty patches SHOULD
    # look alike, and neighbouring patches are near-copies.
    B, T, D = z.shape[:3]
    flat, occupied = z.flatten(3).transpose(2, 3), model.occupied(g).flatten(2)
    pick = torch.rand_like(occupied).topk(per_window, -1).indices
    s = flat.gather(2, pick[..., None].expand(-1, -1, -1, D)).transpose(0, 1).flatten(1, 2)
    w = occupied.gather(2, pick).transpose(0, 1).flatten(1, 2)
    reg = sigreg(s, w, directions)
    return error + lam * reg, error.detach(), reg.detach()
