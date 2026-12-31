"""Train and score one variant.   python -m crowdssl.first_round.train --help

ssl         prediction + SIGReg, then a small readout on frozen summaries
supervised  same network trained directly on head counts
untrained   same network, random weights, frozen
"""
import argparse, json, os, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .data import STEP, load_runs, patch_counts
from .evaluate import baselines, horizons, score, starts
from .model import CONTEXT, ROLLOUT, Model, patches_with_people, ssl_loss

TRAIN, VAL, TEST = np.arange(0, 40), np.arange(40, 48), np.arange(48, 64)   # whole runs
OUT = "data/ssl"
COUNT = 10.0                                                    # people per patch, to scale targets


def dataset(out=OUT):
    """Grids of the 64 corridor runs, cached after the first call. The first set of runs is in data/;
    any other set shares a folder with its results."""
    folder, f = "data" if out == OUT else out, os.path.join(out, "grids.npz")
    if not os.path.exists(f):
        paths = [os.path.join(folder, f"corridor-{k:04d}.npz") for k in range(64)]
        gone = [p for p in paths if not os.path.exists(p)]
        if gone:
            raise SystemExit(f"Missing {len(gone)} runs. Make them with: ./crowd sweep --runs 64 --minutes 4")
        os.makedirs(out, exist_ok=True)
        g, a = load_runs(paths); np.savez(f + ".tmp.npz", g=g, a=a); os.replace(f + ".tmp.npz", f)
    d = np.load(f)
    return d["g"], d["a"]


def batch(G, A, runs, n, gen, L=CONTEXT + ROLLOUT):
    """n windows, each mirrored at random along and across the corridor."""
    r = runs[torch.randint(len(runs), (n,), generator=gen)]
    t = torch.randint(0, G.shape[1] - (L - 1) * STEP, (n,), generator=gen)[:, None] + torch.arange(L) * STEP
    g, a = G[r[:, None], t], A[r[:, None], t]
    for axis, flip in ((3, (1, 3)), (4, (2,))):                 # which channels change sign
        m = (torch.rand(n, generator=gen) < .5).to(g.device)
        f = g.flip(axis).clone(); f[:, :, list(flip)] *= -1
        g = torch.where(m[:, None, None, None, None], f, g)
        if axis == 3:
            a = torch.where(m[:, None, None], a.flip(2), a)
    return g, a


@torch.no_grad()
def forecasts(model, G, A, runs, every):
    """Predicted summaries at each horizon: (run, start, horizon, dim, x, y)."""
    model.eval(); s = torch.as_tensor(starts(G.shape[1], every)); out = []; hs = horizons(G.shape[1])
    for r in runs:
        z = torch.cat([model.encode(G[r][None, k:k + 60])[0] for k in range(0, G.shape[1], 60)])
        ctx = torch.stack([z[s - (CONTEXT - 1 - k) * STEP] for k in range(CONTEXT)], 1)
        arr = torch.stack([A[r][s + k * STEP] for k in range(max(hs))], 1)
        out.append(model.rollout(ctx, arr, max(hs))[:, [h - 1 for h in hs]])
    return torch.stack(out)


def readout(Z, Y, Zv, Yv, seed=0, steps=600):
    """Small network from one patch's frozen summary to its head count; keeps the best on validation."""
    torch.manual_seed(seed)
    D = Z.shape[-1]; m, sd = Z.mean(0), Z.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 1)).to(Z.device)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3); best = (1e9, None)
    for k in range(steps):
        i = torch.randint(len(Z), (8192,), device=Z.device)
        loss = F.mse_loss(net((Z[i] - m) / sd)[:, 0], Y[i] / COUNT)
        opt.zero_grad(); loss.backward(); opt.step()
        if k % 50 == 49:
            with torch.no_grad():
                v = float(F.mse_loss(net((Zv - m) / sd)[:, 0], Yv / COUNT))
            if v < best[0]:
                best = v, {q: p.clone() for q, p in net.state_dict().items()}
    net.load_state_dict(best[1])
    return lambda q: net((q - m) / sd)[..., 0] * COUNT


@torch.no_grad()
def health(model, G, runs):
    """Is z collapsed? Overall spread and effective dimensions on occupied patches."""
    model.eval(); g = G[runs][:, ::20]
    z = torch.stack([model.encode(x[None])[0] for x in g])
    z = z.permute(0, 1, 3, 4, 2)[patches_with_people(g) > 0].cpu().double()
    l = torch.linalg.eigvalsh(torch.cov(z.T)).clamp(min=0); p = l / l.sum().clamp(min=1e-30)
    return dict(spread=float(l.mean().sqrt()), effective_dims=float(torch.exp(-(p * (p + 1e-30).log()).sum())))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("ssl", "supervised", "untrained", "baselines"), default="ssl")
    p.add_argument("--lam", type=float, default=0.5); p.add_argument("--dim", type=int, default=32)
    p.add_argument("--steps", type=int, default=600); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labelled", type=int, default=40, help="training runs whose head counts may be used")
    p.add_argument("--split", choices=("val", "test"), default="val", help="use val while choosing settings")
    p.add_argument("--load", help="score these saved weights instead of training")
    p.add_argument("--init", help="start training from these saved weights, to fine-tune")
    p.add_argument("--folder", default=OUT, help="which set of runs to use; results go there too")
    p.add_argument("--rollout", type=int, default=ROLLOUT, help="5 s steps rolled forward in training")
    p.add_argument("--name"); a = p.parse_args(argv)
    name = a.name or f"{a.mode}-lam{a.lam}-dim{a.dim}-lab{a.labelled}-s{a.seed}"
    out = a.folder; G, A = dataset(out); scored = dict(val=VAL, test=TEST)[a.split]
    t0, result = time.time(), dict(args=vars(a))
    if a.mode == "baselines":
        for n, runs in (("all", TRAIN), ("few", TRAIN[:a.labelled])):
            result[n] = baselines(G, A, runs, VAL, scored)
    else:
        dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        C = torch.tensor(patch_counts(G[:, :, 0])).to(dev); G, A = torch.as_tensor(G).to(dev), torch.as_tensor(A).to(dev)
        torch.manual_seed(a.seed); gen = torch.Generator().manual_seed(a.seed)
        model = Model(a.dim).to(dev); head = nn.Conv2d(a.dim, 1, 1).to(dev)
        few = torch.as_tensor(TRAIN[:a.labelled]); runs = few if a.mode == "supervised" else torch.as_tensor(TRAIN)
        steps = 0 if a.mode == "untrained" or a.load else a.steps; log = []
        if a.load or a.init:
            model.load_state_dict(torch.load(a.load or a.init, map_location=dev, weights_only=True))
        params = [*model.parameters(), *(head.parameters() if a.mode == "supervised" else ())]
        opt = torch.optim.AdamW(params, a.lr, weight_decay=1e-2)
        warm = max(1, steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / warm, .5 + .5 * np.cos(np.pi * k / max(steps, 1))))
        for k in range(steps):
            model.train(); g, arr = batch(G, A, runs, a.batch, gen, CONTEXT + a.rollout)
            if a.mode == "ssl":
                loss, e, r = ssl_loss(model, g, arr, a.lam)
            else:
                pred = model.rollout(model.encode(g[:, :CONTEXT]), arr[:, CONTEXT - 1:-1], a.rollout)
                want = F.avg_pool2d(g[:, CONTEXT:, 0], 4) * 16 / COUNT
                loss = F.mse_loss(head(pred.flatten(0, 1))[:, 0], want.flatten(0, 1)); e = loss.detach(); r = e * 0
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            if k % 50 == 0 or k == steps - 1:
                log.append([k, float(e), float(r)]); print(f"{name} {k:5d} prediction {log[-1][1]:.4f} sigreg {log[-1][2]:.2f} {time.time() - t0:.0f}s", flush=True)
        result.update(log=log, health=health(model, G, torch.as_tensor(VAL)), scores={})
        # Readouts see labels from `few` runs only; the network stays frozen.
        s = {e: starts(G.shape[1], e) for e in (3, 1)}
        Z, Zv, Zt = forecasts(model, G, A, few, 3), forecasts(model, G, A, VAL, 3), forecasts(model, G, A, scored, 1)
        for i, h in enumerate(horizons(G.shape[1])):
            fl = lambda z: z[:, :, i].permute(0, 1, 3, 4, 2).flatten(0, 3)
            y = lambda r, e: C[r][:, s[e] + h * STEP]
            f = readout(fl(Z), y(few, 3).flatten(), fl(Zv), y(VAL, 3).flatten())
            with torch.no_grad():
                pred = f(Zt[:, :, i].permute(0, 1, 3, 4, 2))
            result["scores"][h * STEP] = score(pred.cpu().double().numpy(), y(scored, 1).cpu().double().numpy())
        if not a.load:
            torch.save(model.state_dict(), os.path.join(out, name + ".pt"))
        print(name, "health", {k: round(v, 3) for k, v in result["health"].items()})
        print(name, {h: (round(v["r2"], 3), round(v["ap"], 3)) for h, v in result["scores"].items()}, f"{time.time() - t0:.0f}s")
    json.dump(result, open(os.path.join(out, f"{name}-{a.split}.json"), "w"), indent=1)
    return result


if __name__ == "__main__":
    main()
