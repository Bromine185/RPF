"""Train the JEPA and the physics-guided world model on Trichy station runs, and score both on the test runs.

python -m crowdssl.station_train --runs data/<folder of station runs>
python -m crowdssl.station_train --runs data/<folder> --trial      time a few steps, save nothing

Four stages: the JEPA learns from unlabelled runs, then it and the world model are trained from those weights on head
counts and crush starts. The JEPA's network is also trained on labels alone, to show what pre-training adds. Safe to stop and start again. Runs stay in memory; only weights and scores are saved.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .data import NEVER, PATCH, STEP
from .evaluate import HORIZONS, WARN, alarm_level, crush_truth, score_crush, starts
from .model import CONTEXT, ROLLOUT, ssl_loss
from .report import crush_gain, people_gain
from .station_data import CELL, LAYERS, coarsen, floor, saved_runs, split_of
from .station_model import StationCrush, StationModel, StationWorldModel
from .train import KEEP, ask, crush_loss
from .world_model import COUNT

STAGES = dict(ssl="JEPA, learning without labels", tune="JEPA, fine-tuned", sup="Same network, labels only", world="Physics-guided world model")
PRETRAINED = "tune", "world"            # stages that start from the weights of ssl
SPLITS, FAR = ("train", "val", "test"), max(HORIZONS)
CHECK = 250                             # steps between checks on validation runs, and between saves


class Runs:
    """Packed runs in memory. Grids are only filled in on the training device, a batch at a time."""
    def __init__(self, runs, dev):
        self.dev, self.floor, self.list = dev, floor(CELL), [coarsen(r) for r in runs]
        if not self.list:
            raise SystemExit("No runs to train on")
        self.T = len(self.list[0]["ptr"]) - 1; self.at = torch.tensor(self.floor.at, device=dev)
        if any(len(r["ptr"]) - 1 != self.T for r in self.list):
            raise SystemExit("All runs must be equally long")
        split = np.array([split_of(int(r["seed"])) for r in self.list])
        self.runs = {k: np.flatnonzero(split == k) for k in SPLITS}
        self.onset = np.array([int(r["onset"]) for r in self.list])
        y, ok = crush_truth(self.onset, np.arange(self.T), self.T)
        self.crush, self.asked = (torch.tensor(q.astype(np.float32), device=dev) for q in (y, ok))

    def windows(self, runs, first, length):
        """(B, length, 12, X, Y) grids and (B, length, 2, cells) arrivals; arrive[:, k]: due between frames k and k + 1."""
        B, W, where, values, due = len(runs), len(self.floor.at), [], [], []
        for b, (r, t) in enumerate(zip(runs, first)):
            r = self.list[r]; i = slice(r["ptr"][t], r["ptr"][t + length])
            frame = np.repeat(np.arange(b * length, (b + 1) * length), np.diff(r["ptr"][t:t + length + 1]))
            where.append(np.stack([frame, r["cell"][i]])); values.append(np.stack([r[k][i].astype(np.float32) for k in ("people", "mx", "my", "net")]))
            d = r["due"].astype(np.int64); d = d[(d[:, 0] >= t) & (d[:, 0] < t + length)]
            due.append(np.stack([((b * length + d[:, 0] - t) * 2 + d[:, 2]) * W + d[:, 1], d[:, 3]]))
        send = lambda v: torch.from_numpy(np.concatenate(v, 1)).to(self.dev)
        (f, c), v, d = send(where), send(values), send(due)
        g = torch.zeros(B * length, 4, int(np.prod(self.floor.shape)), device=self.dev); g[f, :, self.at[c]] = v.T
        a = torch.zeros(B * length * 2 * W, device=self.dev); a[d[0]] = d[1].float()
        return g.view(B, length, 4 * LAYERS, *self.floor.shape[1:]), a.view(B, length, 2, W)

    def batch(self, split, n, length, rng):
        r, t = rng.choice(self.runs[split], n), rng.integers(0, self.T - length + 1, n)
        now = t + CONTEXT - 1
        return *self.windows(r, t, length), self.crush[r, now], self.asked[r, now]


def people_in(g):
    """Grids -> people on each layer of each patch."""
    k = PATCH // CELL
    return F.avg_pool2d(g[:, :, :LAYERS].flatten(0, 1), k).unflatten(0, g.shape[:2]) * k ** 2


def losses(model, crush, b):
    """Head counts at every step up to 60 s, and whether a crush starts."""
    g, a, y, ok = b; z = model.encode(g[:, :CONTEXT]); pred = model.rollout(z, a[:, CONTEXT - 1:-1])
    wrong = F.mse_loss(model.count(pred) / COUNT, people_in(g[:, CONTEXT:]) / COUNT) / (model.jepa if hasattr(model, "jepa") else model).walkable
    return wrong, crush_loss(crush(ask((z[:, -1], pred))), y, ok)


@torch.no_grad()
def forecast(model, crush, D, r, together=8):
    """One run from every start: people seen (start, 1 + horizons, 3, x, y), forecasts, and the 60 s crush score."""
    g, a = D.windows([r], [0], D.T); s = torch.as_tensor(starts(D.T), device=D.dev)
    z = torch.cat([model.encode(q) for q in g.split(20, 1)], 1)[0]; seen, out, score = people_in(g)[0], [], []
    for q in s.split(together):
        p = model.rollout(z[q[:, None] + torch.arange(1 - CONTEXT, 1, device=D.dev)], a[0][q[:, None] + torch.arange(FAR, device=D.dev)])
        out.append(model.count(p[:, [h - 1 for h in HORIZONS]])); score.append(crush(ask((z[q], p)))[:, 1])
    return torch.stack([seen[s + h] for h in (0, *HORIZONS)], 1), torch.cat(out), torch.cat(score).cpu().numpy()


def score(model, crush, D):
    """Scores on the test runs; the alarm level is set on the validation runs. Also for 'nothing changes'."""
    model.eval(); crush.eval(); s = starts(D.T); val, test = D.runs["val"], D.runs["test"]
    limit = alarm_level(np.stack([forecast(model, crush, D, r)[2] for r in val]), D.onset[val], s, D.T)
    error, still, total, square, p = [], [], [], [], []
    for r in test:
        seen, pred, q = forecast(model, crush, D, r); want = seen[:, 1:].double(); p.append(q); by = lambda v: v.sum((0, 2, 3, 4)).tolist()
        error.append(by((pred - want) ** 2)); still.append(by((seen[:, :1] - want) ** 2)); total.append(by(want)); square.append(by(want ** 2))
    error, still, total, square = map(np.array, (error, still, total, square))
    n = len(s) * LAYERS * float((model.jepa if hasattr(model, "jepa") else model).plan.mask.sum())       # patches with floor, per run
    mean = total.sum(0) / (n * len(test)); spread = square - 2 * mean * total + n * mean ** 2
    people = lambda e: {str(h * STEP): dict(r2=float(1 - e[:, i].sum() / spread[:, i].sum()), run_error=e[:, i].tolist(), run_spread=spread[:, i].tolist())
                        for i, h in enumerate(HORIZONS)}
    return dict(people=people(error), crush=score_crush(np.stack(p), D.onset[test], s, D.T, limit), crush_scores=np.stack(p).tolist()), people(still)


def make(stage, dev):
    model = (StationWorldModel if stage == "world" else StationModel)().to(dev)
    return model, StationCrush(model.out_dim).to(dev)


def train(stage, a, D, trial=0):
    """One stage. Returns (model, crush head), or the time and memory of `trial` steps."""
    path, sup = os.path.join(a.out, f"{stage}-s{a.seed}"), stage != "ssl"
    if D.dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(a.seed); model, crush = make(stage, D.dev); jepa = model.jepa if stage == "world" else model
    if stage in PRETRAINED and not trial:
        jepa.load_state_dict(torch.load(os.path.join(a.out, f"ssl-s{a.seed}.pt"), map_location=D.dev, weights_only=True)["model"])
    nets = nn.ModuleList([model, crush]); learn = [p for p in nets.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(learn, a.lr, weight_decay=1e-2); warm = max(1, a.steps // 20)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / warm, .5 + .5 * math.cos(math.pi * k / a.steps)))
    best, begin, half = (float("inf"), None, 0), 0, path + "-part.pt"
    if os.path.exists(half) and not trial:
        q = torch.load(half, map_location=D.dev, weights_only=True)
        nets.load_state_dict(q["nets"]); opt.load_state_dict(q["opt"]); plan.load_state_dict(q["plan"]); best, begin = q["best"], q["step"]
    unsup = lambda b: ssl_loss(jepa, b[0], b[1], None, a.lam, per_window=256 // a.batch)
    length, t0, took = CONTEXT + (FAR if sup else ROLLOUT), time.time(), []
    for k in range(begin, trial or a.steps):
        nets.train(); t1 = time.time(); rng = np.random.default_rng([a.seed, k]); torch.manual_seed(a.seed * 10 ** 6 + k)   # so a resumed run is the same run
        b = D.batch("train", a.batch, length, rng)
        if sup:
            first, second = losses(model, crush, b); loss = first + second
        else:
            loss, first, second = unsup(b)
        opt.zero_grad(); loss.backward()
        if stage == "world":                                        # keep learning from unlabelled runs too; apart, to save memory
            (KEEP * unsup(D.batch("train", a.batch, CONTEXT + ROLLOUT, rng))[0]).backward()
        nn.utils.clip_grad_norm_(learn, 1.0); opt.step(); plan.step()
        if trial:
            float(first.detach()); took.append(time.time() - t1); continue
        if k % 50 == 0 or k == a.steps - 1:
            print(f"{STAGES[stage]}: step {k} of {a.steps}, {'people' if sup else 'prediction'} {float(first):.4f}, {'crush' if sup else 'spread'} "
                  f"{float(second):.3f}, {(time.time() - t0) / (k - begin + 1):.2f} s a step", flush=True)
        if k % CHECK == CHECK - 1 or k == a.steps - 1:
            if sup:                                                 # keep the best weights, always judged on the same windows
                nets.eval(); fixed = np.random.default_rng(1)
                with torch.no_grad():
                    v = float(sum(sum(losses(model, crush, D.batch("val", a.batch, length, fixed))) for _ in range(a.checks))) / a.checks
                if v < best[0]:
                    best = v, copy.deepcopy(nets.state_dict()), k + 1
            save(dict(nets=nets.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), best=best, step=k + 1), half)
    if trial:
        return float(np.median(took[trial // 2:])), torch.cuda.max_memory_allocated() / 1e9 if D.dev == "cuda" else 0.0
    if sup:
        nets.load_state_dict(best[1])
    save(dict(model=model.state_dict(), crush=crush.state_dict(), best_step=best[2]), path + ".pt")
    os.remove(half)
    return model, crush


def save(what, path):
    torch.save(what, path + ".tmp"); os.replace(path + ".tmp", path)


def table(out, D):
    """All models side by side, with 90% ranges for the differences."""
    S = {k: json.load(open(os.path.join(out, k))) for k in sorted(os.listdir(out)) if k.endswith("-test.json")}
    got = {m: [v["scores"] for k, v in S.items() if k.startswith(m)] for m in ("tune", "sup", "world")}; test = D.runs["test"]
    print(f"\n{len(test)} test runs, {(D.onset[test] < NEVER).sum()} reach a crush\n")
    print("| Forecast | " + " | ".join(f"{h * STEP} s" for h in HORIZONS) + " | Crush warning score | Crushes warned of 30 to 60 s ahead | False alarms |\n|" + "---|" * 8)
    still = next(iter(S.values()))["nothing changes"]
    print("| Nothing changes | " + " | ".join(f"{still[str(h * STEP)]['r2']:.3f}" for h in HORIZONS) + " | | | |")
    for m, q in got.items():
        if q:
            mean = lambda f: np.mean([f(s["test"]) for s in q])
            print(f"| {STAGES[m]} | " + " | ".join(f"{mean(lambda s: s['people'][str(h * STEP)]['r2']):.3f}" for h in HORIZONS) +
                  f" | {mean(lambda s: s['crush']['ap']):.2f} | {100 * mean(lambda s: s['crush']['caught']):.0f}% of {q[0]['test']['crush']['crushes']} | {100 * mean(lambda s: s['crush']['false_alarms']):.1f}% |")
    print("\nDifferences, with 90% ranges over test runs")
    for x, y in (("world", "tune"), ("tune", "sup"), ("world", "sup")):
        if got[x] and got[y]:
            print(f"  {STAGES[x]} - {STAGES[y]}: " + "crush warning score {:+.3f} [{:+.3f}, {:+.3f}], people at 60 s {:+.4f} [{:+.4f}, {:+.4f}]".format(
                *crush_gain(got[x], got[y], "test", D.onset[test], D.T), *people_gain(got[x], got[y], "test", "60")))


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", help="folder of saved station runs"); p.add_argument("--out", default="data/ssl-station")
    p.add_argument("--steps", type=int, default=3000, help="per stage"); p.add_argument("--batch", type=int, default=4, help="windows per step")
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--lam", type=float, default=0.5); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checks", type=int, default=32, help="validation batches per check")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), help="ssl: JEPA pre-training, which tune and world need; tune: JEPA fine-tuning; sup: the same network on labels alone; world: world model")
    p.add_argument("--trial", action="store_true", help="time a few steps of each stage and save nothing")
    return p


def main(argv=None, runs=None):
    """runs: packed runs from anywhere (see station_data.pack); by default those saved in --runs."""
    a = options().parse_args(argv); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if runs is None and not a.runs:
        raise SystemExit("Say where the runs are: --runs data/<folder>")
    D = Runs(saved_runs(a.runs) if runs is None else runs, dev)
    print(", ".join(f"{len(v)} {k}" for k, v in D.runs.items()) + f" runs in memory, {sum(v.nbytes for r in D.list for v in r.values()) / 1e9:.2f} GB, training on {dev}", flush=True)
    if a.trial:
        each = {s: train(s, a, D, trial=20) for s in a.stages}
        for s, (sec, gb) in each.items():
            print(f"{STAGES[s]}: {sec:.2f} s a step, {gb:.1f} GB on the graphics card, {sec * a.steps / 3600:.1f} h for {a.steps} steps")
        return each
    if any(not len(v) for v in D.runs.values()):
        raise SystemExit("Training needs runs in all of train, val and test; make more")
    if "ssl" not in a.stages and set(PRETRAINED) & set(a.stages) and not os.path.exists(os.path.join(a.out, f"ssl-s{a.seed}.pt")):
        raise SystemExit("The JEPA pre-training comes first: add ssl to --stages")
    os.makedirs(a.out, exist_ok=True)
    for stage in [s for s in STAGES if s in a.stages]:
        path = os.path.join(a.out, f"{stage}-s{a.seed}")
        if not os.path.exists(path + ".pt"):
            train(stage, a, D)
        if stage != "ssl" and not os.path.exists(path + "-test.json"):
            model, crush = make(stage, dev); q = torch.load(path + ".pt", map_location=dev, weights_only=True)
            model.load_state_dict(q["model"]); crush.load_state_dict(q["crush"]); scores, still = score(model, crush, D)
            with open(path + "-test.json.tmp", "w") as f:
                json.dump({"args": vars(a), "best_step": q["best_step"], "scores": dict(test=scores), "nothing changes": still}, f)
            os.replace(path + "-test.json.tmp", path + "-test.json")
    if any(f.endswith("-test.json") for f in os.listdir(a.out)):
        table(a.out, D)


if __name__ == "__main__":
    main()
