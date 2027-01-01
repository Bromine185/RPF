"""Train and score one variant.   python -m crowdssl.train --help
Every variant in the comparison:  python -m crowdssl.suite

ssl         prediction + SIGReg on unlabelled runs, then small readouts on frozen summaries
supervised  same network trained directly on head counts and crush starts
untrained   same network, random weights, frozen
"""
import argparse, copy, json, os, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .data import STEP, build, patch_counts
from .evaluate import HORIZONS, WARN, alarm_level, baselines, crush_truth, score_crush, score_people, starts
from .model import CONTEXT, ROLLOUT, CrushHead, Model, patches_with_people, ssl_loss
from .world_model import WorldModel

COUNT = 10.0                                                    # people per patch, to scale targets
TESTS = ("test", "test-new-gap")
VAL_SHARE = 8                                                   # one validation run per 8 labelled ones, at least 8
KEEP = 0.1                                                      # weight of the self-supervised loss in world model training
CHUNK = 64                                                      # runs scored at a time


class Data:
    """All runs on the training device, with whole runs assigned to splits."""
    def __init__(self, folder, out, dev):
        g, self.info = build(folder, out); self.dev = dev
        self.C = np.concatenate([patch_counts(g[k:k + CHUNK].astype(np.float32)) for k in range(0, len(g), CHUNK)])
        self.G = torch.empty(g.shape, dtype=torch.float16, device=dev)
        for k in range(0, len(g), CHUNK):
            self.G[k:k + CHUNK] = torch.tensor(np.array(g[k:k + CHUNK])).to(dev)
        self.A, self.floor = (torch.tensor(self.info[k]).to(dev) for k in ("arrive", "floor"))
        self.onset, self.T = self.info["onset"], g.shape[1]
        self.runs = {s: np.flatnonzero(self.info["split"] == s) for s in ("train", "val", *TESTS)}
        y, ok = crush_truth(self.onset, np.arange(self.T), self.T)
        self.crush, self.asked = (torch.tensor(q.astype(np.float32)).to(dev) for q in (y, ok))

    def labelled(self, n):
        """The n training runs with labels, and a validation set of matching size."""
        n = n or len(self.runs["train"])
        return self.runs["train"][:n], self.runs["val"][:max(8, n // VAL_SHARE)]

    def batch(self, runs, n, length, gen, flip=True):
        """n windows, each mirrored at random along and across the corridor."""
        r = torch.as_tensor(runs)[torch.randint(len(runs), (n,), generator=gen)]
        t0 = torch.randint(0, self.T - length + 1, (n,), generator=gen); t = t0[:, None] + torch.arange(length)
        now = t0 + CONTEXT - 1
        rd, td, nd = r.to(self.dev), t.to(self.dev), now.to(self.dev)
        g, a, f = self.G[rd[:, None], td].float(), self.A[rd[:, None], td], self.floor[rd]
        for axis, signs in ((3, (1, 3)), (4, (2,))) if flip else ():    # which channels change sign
            m = (torch.rand(n, generator=gen) < .5).to(self.dev)
            q = g.flip(axis).clone(); q[:, :, list(signs)] *= -1
            g = torch.where(m[:, None, None, None, None], q, g)
            f = torch.where(m[:, None, None], f.flip(axis - 2), f)
            if axis == 3:
                a = torch.where(m[:, None, None], a.flip(2), a)
        return g, a, f, self.crush[rd, nd], self.asked[rd, nd]


def ask(z):
    """The three summaries the crush head reads, from (summary now, rolled-out summaries)."""
    return torch.stack([z[0], *(z[1][:, w - 1] for w in WARN)], 1)


def crush_loss(p, y, ok):
    return (F.binary_cross_entropy_with_logits(p, y, reduction="none") * ok).sum() / ok.sum().clamp(min=1)


def supervised_loss(model, head, crush, b):
    """Head counts at every step up to 60 s, and whether a crush starts."""
    g, a, f, y, ok = b; H = max(HORIZONS)
    want = F.avg_pool2d(g[:, CONTEXT:, 0], 4) * 16 / COUNT
    if isinstance(model, WorldModel):
        now, pred = model(g[:, :CONTEXT], a[:, CONTEXT - 1:-1], f)
        people = model.count(pred.movedim(2, -1)) / COUNT
    else:
        z = model.encode(g[:, :CONTEXT], f); now = z[:, -1]
        pred = model.rollout(z, a[:, CONTEXT - 1:-1], f, H)
        people = head(pred.flatten(0, 1))[:, 0].unflatten(0, pred.shape[:2])
    return F.mse_loss(people, want), crush_loss(crush(ask((now, pred)), f), y, ok)


@torch.no_grad()
def forecasts(model, D, runs, s):
    """Summaries now and at each horizon: (run, start, 1 + horizons, dim, x, y), half precision."""
    model.eval(); s = torch.as_tensor(s); out = []
    for r in runs:
        r = int(r); f = D.floor[r][None]
        z = model.encode(D.G[r][None].float(), f)[0]
        ctx = torch.stack([z[s - (CONTEXT - 1 - k)] for k in range(CONTEXT)], 1)
        due = torch.stack([D.A[r][s + k] for k in range(max(HORIZONS))], 1)
        p = model.rollout(ctx, due, f.expand(len(s), -1, -1), max(HORIZONS))[:, [h - 1 for h in HORIZONS]]
        out.append(torch.cat([ctx[:, -1:], p], 1).half())
    return torch.stack(out)


def fit(net, params, loss, check, steps, lr=3e-3, decay=1e-3):
    """Train, keeping the weights that do best on the labelled validation runs."""
    opt = torch.optim.AdamW(params, lr, weight_decay=decay); best = (float("inf"), None)
    for k in range(steps):
        net.train(); l = loss(); opt.zero_grad(); l.backward(); opt.step()
        if k % 50 == 49:
            net.eval()
            with torch.no_grad():
                v = float(check())
            if v < best[0]:
                best = v, copy.deepcopy(net.state_dict())
    net.load_state_dict(best[1]); net.eval()
    return net


def read_people(Z, Y, Zv, Yv, seed=0, steps=600):
    """One patch's frozen summary -> its head count. Z: (N, dim)."""
    torch.manual_seed(seed); i = torch.randint(len(Z), (min(len(Z), 200_000),), device=Z.device)
    m, sd = Z[i].float().mean(0), Z[i].float().std(0) + 1e-6
    net = nn.Sequential(nn.Linear(Z.shape[-1], 64), nn.GELU(), nn.Linear(64, 1)).to(Z.device)
    f = lambda z: net((z.float() - m) / sd)[..., 0]
    def loss():
        i = torch.randint(len(Z), (8192,), device=Z.device)
        return F.mse_loss(f(Z[i]), Y[i] / COUNT)
    fit(net, net.parameters(), loss, lambda: F.mse_loss(f(Zv), Yv / COUNT), steps)
    return lambda z: f(z) * COUNT


def read_crush(D, Z, runs, s, Zv, val, sv, seed=0, steps=1000):
    """Frozen summaries -> 'a crush starts within 30 or 60 s'."""
    torch.manual_seed(seed); head = CrushHead(Z.shape[3]).to(D.dev); pick = [0, *(1 + HORIZONS.index(w) for w in WARN)]
    def rows(Z, runs, s):
        r, q = (x.ravel() for x in np.meshgrid(np.arange(len(runs)), np.arange(len(s)), indexing="ij"))
        a, b = torch.as_tensor(runs[r]).to(D.dev), torch.as_tensor(s[q]).to(D.dev)
        return Z.flatten(0, 1)[:, pick], D.floor[a], D.crush[a, b], D.asked[a, b]
    X, V = rows(Z, runs, s), rows(Zv, val, sv); use, have = X[3].any(1).nonzero()[:, 0], V[3].any(1).nonzero()[:, 0]
    def loss():
        i = use[torch.randint(len(use), (512,), device=D.dev)]
        return crush_loss(head(X[0][i].float(), X[1][i]), X[2][i], X[3][i])
    def check():
        p = torch.cat([head(V[0][i].float(), V[1][i]) for i in have.split(2048)])
        return crush_loss(p, V[2][have], V[3][have])
    fit(head, head.parameters(), loss, check, steps, lr=1e-3, decay=1e-2)
    @torch.no_grad()
    def answer(Z, runs):
        return torch.stack([head(z[:, pick].float(), D.floor[int(r)].expand(len(z), -1, -1))[:, 1] for z, r in zip(Z, runs)]).cpu().numpy()
    return answer


@torch.no_grad()
def health(model, D, runs):
    """Is z collapsed? Overall spread and effective dimensions on occupied patches."""
    model.eval(); out = []
    for r in runs[:64]:
        g = D.G[int(r)][None, ::4].float(); z = model.encode(g, D.floor[int(r)][None])
        out.append(z.permute(0, 1, 3, 4, 2)[patches_with_people(g) > 0].cpu().double())
    l = torch.linalg.eigvalsh(torch.cov(torch.cat(out).T)).clamp(min=0); p = l / l.sum().clamp(min=1e-30)
    return dict(spread=float(l.mean().sqrt()), effective_dims=float(torch.exp(-(p * (p + 1e-30).log()).sum())))


def evaluate(model, D, labelled, splits):
    """Fit both readouts on the labelled runs only; the network stays frozen."""
    few, val = D.labelled(labelled); all_ = starts(D.T); s = starts(D.T, 4) if len(few) > 500 else all_
    Z, Zv = forecasts(model, D, few, s), forecasts(model, D, val, all_); C = D.C
    flat = lambda z, i: z[:, :, i + 1].permute(0, 1, 3, 4, 2).flatten(0, 3)
    y = lambda r, s, h: torch.tensor(C[r][:, s + h, 0].reshape(-1)).to(D.dev)
    people = [model.count] * len(HORIZONS) if isinstance(model, WorldModel) else [read_people(flat(Z, i), y(few, s, h), flat(Zv, i), y(val, all_, h)) for i, h in enumerate(HORIZONS)]
    crush = read_crush(D, Z, few, s, Zv, val, all_); limit = alarm_level(crush(Zv, val), D.onset[val], all_, D.T)
    del Z; out = {}
    for k in splits:
        r = D.runs[k]; parts = [forecasts(model, D, q, all_) for q in np.array_split(r, max(1, len(r) // CHUNK))]
        out[k] = dict(people={})
        with torch.no_grad():
            for i, h in enumerate(HORIZONS):
                p = torch.cat([people[i](z[:, :, i + 1].permute(0, 1, 3, 4, 2)) for z in parts]).cpu().numpy()
                out[k]["people"][h * STEP] = score_people(p, C[r][:, all_ + h, 0])
        p = np.concatenate([crush(z, q) for z, q in zip(parts, np.array_split(r, len(parts)))])
        out[k].update(crush=score_crush(p, D.onset[r], all_, D.T, limit), crush_scores=p.tolist())
    return out


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("ssl", "supervised", "untrained", "baselines"), default="ssl")
    p.add_argument("--model", choices=("jepa", "world"), default="jepa", help="world: with physics, for supervised mode")
    p.add_argument("--lam", type=float, default=0.5); p.add_argument("--dim", type=int, default=32)
    p.add_argument("--rollout", type=int, default=ROLLOUT, help="steps rolled forward in self-supervised training")
    p.add_argument("--steps", type=int, default=3000); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labelled", type=int, default=0, help="training runs whose labels may be used; 0 means all")
    p.add_argument("--split", choices=("val", "test"), default="val", help="use val while choosing settings")
    p.add_argument("--load", help="score these saved weights instead of training")
    p.add_argument("--init", help="start training from these saved weights, to fine-tune")
    p.add_argument("--runs", default="data/train-v2"); p.add_argument("--out", default="data/ssl-v2")
    p.add_argument("--name")
    return p


def run(a, D=None):
    name = a.name or f"{a.mode}-lam{a.lam}-dim{a.dim}-lab{a.labelled}-s{a.seed}"
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    D = D or Data(a.runs, a.out, dev); splits = ("val",) if a.split == "val" else TESTS
    few, val = D.labelled(a.labelled)
    t0, result = time.time(), dict(args=vars(a), runs={k: len(v) for k, v in D.runs.items()}, labelled=len(few), labelled_val=len(val))
    if a.mode == "baselines":
        result["methods"] = baselines(D.C, D.info, few, val, {k: D.runs[k] for k in splits})
    else:
        torch.manual_seed(a.seed); gen = torch.Generator().manual_seed(a.seed); log = []
        world = a.model == "world"; model = (WorldModel if world else Model)(a.dim).to(dev); sup = a.mode == "supervised"
        head, crush = nn.Conv2d(a.dim, 1, 1).to(dev), CrushHead(model.out_dim if world else a.dim).to(dev)
        steps = 0 if a.mode == "untrained" or a.load else a.steps
        if a.load or a.init:
            (model.jepa if world and a.init else model).load_state_dict(torch.load(a.load or a.init, map_location=dev, weights_only=True))
        nets = nn.ModuleList([model, head, crush] if sup else [model])
        opt = torch.optim.AdamW(nets.parameters(), a.lr, weight_decay=1e-2); warm = max(1, steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / warm, .5 + .5 * np.cos(np.pi * k / max(steps, 1))))
        length, best = CONTEXT + (max(HORIZONS) if sup else a.rollout), (float("inf"), None)
        if sup:                                                 # labelled validation windows, always the same ones
            vg = torch.Generator().manual_seed(1); checks = [D.batch(val, 64, length, vg, flip=False) for _ in range(12)]
        if world and sup and dev == "cuda":                     # replay the recorded forecast: 6 times faster
            b = D.batch(few, a.batch, length, gen); torch.cuda.make_graphed_callables(model, (b[0][:, :CONTEXT], b[1][:, CONTEXT - 1:-1], b[2]))
        for k in range(steps):
            nets.train(); b = D.batch(few if sup else D.runs["train"], a.batch, length, gen)
            if sup:
                e, r = supervised_loss(model, head, crush, b); loss = e + r
                if world:                                       # keep learning from unlabelled runs too
                    u = D.batch(D.runs["train"], a.batch, CONTEXT + a.rollout, gen)
                    loss = loss + KEEP * ssl_loss(model.jepa, u[0], u[1], u[2], a.lam)[0]
            else:
                loss, e, r = ssl_loss(model, b[0], b[1], b[2], a.lam)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(nets.parameters(), 1.0); opt.step(); sched.step()
            if sup and (k % 100 == 99 or k == steps - 1):       # keep the best weights, so few labels do not just overfit
                nets.eval()
                with torch.no_grad():
                    v = float(sum(sum(supervised_loss(model, head, crush, c)) for c in checks)) / len(checks)
                if v < best[0]:
                    best = v, copy.deepcopy(nets.state_dict()); result["best_step"] = k + 1
            if k % 100 == 0 or k == steps - 1:
                log.append([k, float(e.detach()), float(r.detach())])
                print(f"{name} {k:5d} {'people' if sup else 'prediction'} {log[-1][1]:.4f} {'crush' if sup else 'sigreg'} {log[-1][2]:.3f} {time.time() - t0:.0f}s", flush=True)
        if best[1]:
            nets.load_state_dict(best[1])
        result.update(log=log, health=health(model, D, D.runs["val"]))
        if not a.load:
            torch.save(model.state_dict(), os.path.join(a.out, name + ".pt"))
        result["scores"] = evaluate(model, D, a.labelled, splits)
        print(name, "health", {k: round(v, 3) for k, v in result["health"].items()})
        for k, v in result["scores"].items():
            print(f"{name} {k}: people", {h: round(q["r2"], 3) for h, q in v["people"].items()}, "crush",
                  {q: round(x, 3) for q, x in v["crush"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    path = os.path.join(a.out, f"{name}-{a.split}.json")
    json.dump(result, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return result


if __name__ == "__main__":
    run(options().parse_args())
