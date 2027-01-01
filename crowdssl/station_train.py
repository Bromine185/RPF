"""Train the JEPA and the physics-guided world model on Trichy station runs, and score both on the test runs.

python -m crowdssl.station_train --runs data/<folder of station runs>
python -m crowdssl.station_train --runs data/<folder> --trial      time a few steps, save nothing

Four stages: the JEPA learns from unlabelled runs, then it and the world model are trained from those weights on head
counts and crush starts. The JEPA's network is also trained on labels alone, to show what pre-training adds. Both then
learn to read off head counts once more, with a network for each forecast time and the rest frozen. Safe to stop and start again. Runs stay in memory; only weights and scores are saved.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .data import NEVER, PATCH, STEP
from .evaluate import SETTLE, alarm_level, score_crush, starts
from .model import CONTEXT, ROLLOUT, ssl_loss
from .report import crush_gain, people_gain
from .station_data import CELL, LAYERS, coarsen, floor, saved_runs, split_of
from .station_model import SIZES, StationCrush, StationModel, StationWorldModel
from .train import KEEP
from .world_model import COUNT

STAGES = dict(ssl="JEPA, learning without labels", tune="JEPA, fine-tuned", sup="Same network, labels only", world="Physics-guided world model")
PRETRAINED = "tune", "world"            # stages that start from the weights of ssl
READS = "tune", "sup"                   # stages that read head counts off a summary, with a network for each forecast time
SPLITS = "train", "val", "test"
MINUTES = tuple(12 * m for m in range(1, 9))            # model steps in 1 to 8 minutes
HORIZONS, WARN = (1, 2, 6, *MINUTES), (6, *MINUTES)     # head counts from 5 s ahead, crush warnings from 30 s
FAR, SEGMENT = max(HORIZONS), 12                        # steps forecast, and steps trained through at a time
CHECK = 250                             # steps between checks on validation runs, and between saves
READ_RUNS, READ_STEPS = 100, 5000       # training runs and steps used to train the JEPA's head counts on their own; a fifth of the steps for each time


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
        self.onset = np.array([int(r["onset"]) for r in self.list]); self.score_only()

    def score_only(self, val=None, test=None):
        """Score on the first so many validation and test runs; all by default. Returns the ending of the score files:
        scores from different runs are kept apart and never compared."""
        n = {k: min(v or len(self.runs[k]), len(self.runs[k])) for k, v in (("val", val), ("test", test))}
        self.scored = {k: self.runs[k][:v] for k, v in n.items()}
        return "-test.json" if all(v == len(self.runs[k]) for k, v in n.items()) else f"-test-{n['val']}val-{n['test']}test.json"

    def grids(self, runs, first, length):
        """(B, length, 12, X, Y)"""
        B, where, values = len(runs), [], []
        for b, (r, t) in enumerate(zip(runs, first)):
            r = self.list[r]; i = slice(r["ptr"][t], r["ptr"][t + length])
            frame = np.repeat(np.arange(b * length, (b + 1) * length), np.diff(r["ptr"][t:t + length + 1]))
            where.append(np.stack([frame, r["cell"][i]])); values.append(np.stack([r[k][i].astype(np.float32) for k in ("people", "mx", "my", "net")]))
        (f, c), v = self.send(where), self.send(values)
        g = torch.zeros(B * length, 4, int(np.prod(self.floor.shape)), device=self.dev); g[f, :, self.at[c]] = v.T
        return g.view(B, length, 4 * LAYERS, *self.floor.shape[1:])

    def arrivals(self, runs, first, length):
        """(B, length, 2, cells); [:, k]: people due between frames k and k + 1."""
        B, W, due = len(runs), len(self.floor.at), []
        for b, (r, t) in enumerate(zip(runs, first)):
            d = self.list[r]["due"].astype(np.int64); d = d[(d[:, 0] >= t) & (d[:, 0] < t + length)]
            due.append(np.stack([((b * length + d[:, 0] - t) * 2 + d[:, 2]) * W + d[:, 1], d[:, 3]]))
        d = self.send(due); a = torch.zeros(B * length * 2 * W, device=self.dev)
        return a.index_add(0, d[0], d[1].float()).view(B, length, 2, W)     # add: one cell can be listed more than once

    def send(self, parts):
        return torch.from_numpy(np.concatenate(parts, 1)).to(self.dev)

    def pick(self, split, n, length, rng):
        return rng.choice(self.runs[split], n), rng.integers(0, self.T - length + 1, n)

    def unlabelled(self, n, rng):
        """Grids and arrivals for pre-training."""
        w = *self.pick("train", n, CONTEXT + ROLLOUT, rng), CONTEXT + ROLLOUT
        return self.grids(*w), self.arrivals(*w)

    def labelled(self, split, n, rng):
        """What is seen, who is due, how many steps to skip, then the truth for the SEGMENT steps after those: grids, and
        whether a crush starts in each step and if that counts. Half the batches skip nothing, so near forecasts stay good."""
        most = min(FAR, self.T - CONTEXT) - SEGMENT
        skip = int(rng.integers(1, most + 1)) if most > 0 and rng.random() < 0.5 else 0
        r, t = self.pick(split, n, CONTEXT + skip + SEGMENT, rng); now = t + CONTEXT - 1
        end = (now[:, None] + skip + 1 + np.arange(SEGMENT)) * STEP; onset = self.onset[r][:, None]
        y, ok = (onset > end - STEP) & (onset <= end), (onset > end - STEP) & (end <= self.T * STEP - SETTLE)
        y, ok = (torch.from_numpy(q.astype(np.float32)).to(self.dev) for q in (y, ok))
        return self.grids(r, t, CONTEXT), self.arrivals(r, now, skip + SEGMENT), skip, self.grids(r, now + 1 + skip, SEGMENT), y, ok


def people_in(g):
    """Grids -> people on each layer of each patch."""
    k = PATCH // CELL
    return F.avg_pool2d(g[:, :, :LAYERS].flatten(0, 1), k).unflatten(0, g.shape[:2]) * k ** 2


def losses(model, crush, b):
    """Head counts over SEGMENT steps, and whether a crush starts in any of them.

    Forecasts far ahead start from the model's own earlier forecast, which is not trained through: that would take
    eight times the time and memory. It learns to go on well from wherever its forecasts have got to."""
    seen, due, skip, want, y, ok = b; z = model.encode(seen); now = z[:, -1]
    if skip:
        with torch.no_grad():
            z = ahead(model, z, due[:, :skip])
    pred = model.rollout(z, due[:, skip:])
    wrong = F.mse_loss(model.count(pred) / COUNT, people_in(want) / COUNT) / (model.jepa if hasattr(model, "jepa") else model).walkable
    odds = crush(torch.cat([now[:, None], z[:, -1:], pred], 1))
    missed = F.binary_cross_entropy_with_logits(odds, y, reduction="none") * ok
    return wrong, missed.sum() / ok.any(1).sum().clamp(min=1)


def ahead(model, z, due):
    """The last CONTEXT summaries after rolling forward, a segment at a time to save memory."""
    for a in due.split(SEGMENT, 1):
        z = torch.cat([z, model.rollout(z, a)], 1)[:, -CONTEXT:]
    return z


def moments(T, h):
    """Frames from which forecasts of h steps are scored: all of them up to 60 s ahead, every fourth beyond, to save time."""
    s = starts(T)
    return s if h <= SEGMENT else s[::4]


def possible(T):
    """Which of HORIZONS and WARN the runs are long enough to score."""
    return [h for h in HORIZONS if (moments(T, h) + h < T).any()], [w for w in WARN if (moments(T, w) * STEP + w * STEP <= T * STEP - SETTLE).any()]


@torch.no_grad()
def forecast(model, crush, D, r, together=4):
    """One run. People seen in every frame (T, 3, x, y); forecasts {h: (moment, 3, x, y)} for moments with a true answer;
    and the chance that a crush starts within w steps {w: (moment,)}."""
    g, a = D.grids([r], [0], D.T), D.arrivals([r], [0], D.T)[0]; z = torch.cat([model.encode(q) for q in g.split(20, 1)], 1)[0]
    a = torch.cat([a, a.new_zeros(SEGMENT, *a.shape[1:])]); step = lambda n: torch.arange(n, device=D.dev)
    hs, ws = possible(D.T); people, risk = {h: [] for h in hs}, {w: [] for w in ws}; s, rare = starts(D.T), set(moments(D.T, FAR))
    for far, group in ((FAR, [t for t in s if t in rare]), (SEGMENT, [t for t in s if t not in rare])):
        for q in torch.as_tensor(np.array(group), device=D.dev).split(together):
            if not len(q):
                continue
            last = z[q[:, None] + step(CONTEXT) + 1 - CONTEXT]; now, safe = last[:, -1:], 0.0
            for k in range(0, far, SEGMENT):
                # Rows past the end of the run go on with nobody due; nothing is scored there.
                p = model.rollout(last, a[(q[:, None] + k + step(SEGMENT)).clamp(max=len(a) - 1)])
                safe = safe + F.logsigmoid(-crush(torch.cat([now, last[:, -1:], p], 1))).cumsum(1)
                for h in hs:
                    if k < h <= k + SEGMENT:
                        fine = q + h < D.T; people[h].append((q[fine], model.count(p[fine, h - k - 1:h - k], h)[:, 0]))
                for w in ws:
                    if k < w <= k + SEGMENT:
                        risk[w].append((q, 1 - safe[:, w - k - 1].exp()))
                last = torch.cat([last, p], 1)[:, -CONTEXT:]; safe = safe[:, -1:]
                if k + int(q.min()) + SEGMENT >= D.T:
                    break
    def sort(parts):
        q, v = (torch.cat(x) for x in zip(*parts)); o = q.argsort(); return q[o], v[o]
    people = {h: sort(v) for h, v in people.items()}; out = {}
    for w, v in risk.items():                                       # moments too late for w keep 0; they do not count
        q, v = sort(v); full = np.zeros(D.T); full[q.cpu().numpy()] = v.double().cpu().numpy(); out[w] = full[moments(D.T, w)]
    return people_in(g)[0], people, out


def score(model, crush, D):
    """Scores on the test runs; alarm levels are set on the validation runs. Also for 'nothing changes'."""
    model.eval(); crush.eval(); val, test = D.scored["val"], D.scored["test"]; hs, ws = possible(D.T)
    risk = [forecast(model, crush, D, r)[2] for r in val]
    limit = {w: alarm_level(np.stack([q[w] for q in risk]), D.onset[val], moments(D.T, w), D.T, (w,)) for w in ws}
    add = {h: [] for h in hs}; risk = []                            # per run: both errors, then sum, sum of squares and number of the truth
    for r in test:
        seen, pred, q = forecast(model, crush, D, r); risk.append(q)
        for h, (t, p) in pred.items():
            want = seen[t + h].double()
            add[h].append([float(v) for v in (((p - want) ** 2).sum(), ((seen[t] - want) ** 2).sum(), want.sum(), (want ** 2).sum())] + [len(t)])
    floor = LAYERS * float((model.jepa if hasattr(model, "jepa") else model).plan.mask.sum()); people, still = {}, {}
    for h, v in add.items():
        e, same, total, square, n = np.array(v).T; n = n * floor; mean = total.sum() / n.sum(); spread = square - 2 * mean * total + n * mean ** 2
        for out, x in ((people, e), (still, same)):
            out[str(h * STEP)] = dict(r2=float(1 - x.sum() / spread.sum()), run_error=x.tolist(), run_spread=spread.tolist())
    risk = {w: np.stack([q[w] for q in risk]) for w in ws}
    return dict(people=people, crush={str(w * STEP): score_crush(p, D.onset[test], moments(D.T, w), D.T, limit[w], (w,)) for w, p in risk.items()},
                crush_scores={str(w * STEP): p.tolist() for w, p in risk.items()}), still


def make(stage, dev, size="1m"):
    model = (StationWorldModel if stage == "world" else StationModel)(size).to(dev, memory_format=torch.channels_last)        # the layout the card's filters use
    return model, StationCrush(model.out_dim).to(dev)


def train(stage, a, D, trial=0):
    """One stage. Returns (model, crush head), or the time and memory of `trial` steps."""
    path, sup = os.path.join(a.out, f"{stage}-s{a.seed}"), stage != "ssl"
    if D.dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(a.seed); model, crush = make(stage, D.dev, a.size); jepa = model.jepa if stage == "world" else model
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
    t0, took = time.time(), []
    for k in range(begin, trial or a.steps):
        nets.train(); t1 = time.time(); rng = np.random.default_rng([a.seed, k]); torch.manual_seed(a.seed * 10 ** 6 + k)   # so a resumed run is the same run
        if sup:
            first, second = losses(model, crush, D.labelled("train", a.batch, rng)); loss = first + second
        else:
            loss, first, second = unsup(D.unlabelled(a.batch, rng))
        opt.zero_grad(); loss.backward()
        if stage == "world":                                        # keep learning from unlabelled runs too; apart, to save memory
            (KEEP * unsup(D.unlabelled(a.batch, rng))[0]).backward()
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
                    v = float(sum(sum(losses(model, crush, D.labelled("val", a.batch, fixed))) for _ in range(a.checks))) / a.checks
                if v < best[0]:
                    best = v, copy.deepcopy(nets.state_dict()), k + 1
            save(dict(nets=nets.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), best=best, step=k + 1), half)
    if trial:
        return float(np.mean(took[4:])), torch.cuda.max_memory_allocated() / 1e9 if D.dev == "cuda" else 0.0
    if sup:
        nets.load_state_dict(best[1])
    if stage in READS:
        learn_counts(model, D, a.seed)
    save(dict(model=model.state_dict(), crush=crush.state_dict(), best_step=best[2]), path + ".pt")
    os.remove(half)
    return model, crush


def learn_counts(model, D, seed):
    """Train the JEPA's head counts again, alone, on finished forecasts from 5 s to 8 minutes ahead. Beside the crush loss,
    which pulls several times harder, they learn badly. Nothing else changes, so neither do crush warnings.

    First one network learns from all forecast times, then each time gets a copy that goes on with that time only."""
    model.eval(); torch.manual_seed(seed); rng, used, X, Y = np.random.default_rng([seed, 1]), model.plan.used, {}, {}
    step = lambda n: torch.arange(n, device=D.dev); on_floor = lambda v: v.flatten(2)[..., used].movedim(1, 2).flatten(0, 1).float()
    s = starts(D.T); hs = [h for h in HORIZONS if h < D.T - s[0]]; early = s[s < D.T - max(hs)]
    with torch.no_grad():
        for r in rng.permutation(D.runs["train"])[:READ_RUNS]:
            g, a = D.grids([r], [0], D.T), D.arrivals([r], [0], D.T)[0]; z = torch.cat([model.encode(q) for q in g.split(20, 1)], 1)[0]
            a, want = torch.cat([a, a.new_zeros(FAR, *a.shape[1:])]), people_in(g)[0] / COUNT
            for t in (early, s):                                    # the farthest forecasts can only be checked from early moments
                t = torch.as_tensor(rng.choice(t, min(4, len(t)), replace=False), device=D.dev)
                p = model.rollout(z[t[:, None] + step(CONTEXT) + 1 - CONTEXT], a[t[:, None] + step(max(hs))])
                for h in hs:
                    fine = t + h < D.T
                    if fine.any():
                        x, y = on_floor(p[fine, h - 1]), on_floor(want[t[fine] + h]); i = torch.randint(len(x), (1000,), device=D.dev)
                        X.setdefault(h, []).append(x[i]); Y.setdefault(h, []).append(y[i])
    X, Y = ({h: torch.cat(v) for h, v in q.items()} for q in (X, Y)); every = torch.cat(list(X.values())); mean, size = every.mean(0), every.std(0) + 1e-6

    def fit(net, x, y, steps, lr):
        opt = torch.optim.Adam(net.parameters(), lr); plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(len(x), (8192,), device=D.dev); loss = F.mse_loss(net(((x[i] - mean) / size)[..., None, None])[..., 0, 0], y[i])
            opt.zero_grad(); loss.backward(); opt.step(); plan.step()

    for m in model.people:
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    fit(model.people, every, torch.cat(list(Y.values())), READ_STEPS, 2e-3); model.separate(HORIZONS)
    for h in hs:
        fit(model.reads[str(h)], X[h], Y[h], READ_STEPS // 5, 5e-4)
    with torch.no_grad():                                           # the first layer takes over the scaling
        for net in (model.people, *model.reads.values()):
            first = net[0]; first.weight /= size[:, None, None]; first.bias -= first.weight[..., 0, 0] @ mean


def save(what, path):
    torch.save(what, path + ".tmp"); os.replace(path + ".tmp", path)


def table(out, D, ending="-test.json"):
    """All models side by side, with 90% ranges for the differences."""
    S = {k: json.load(open(os.path.join(out, k))) for k in sorted(os.listdir(out)) if k.endswith(ending)}
    got = {m: [v["scores"] for k, v in S.items() if k.startswith(m)] for m in ("tune", "sup", "world")}; got = {m: q for m, q in got.items() if q}
    test, (hs, ws) = D.scored["test"], possible(D.T); time_ = lambda h: f"{h * STEP} s" if h < 12 else f"{h * STEP // 60} min"
    def rows(title, steps, cells):
        print(f"\n{title}\n\n| Forecast | " + " | ".join(map(time_, steps)) + " |\n|" + "---|" * (len(steps) + 1))
        for name, f in cells:
            print(f"| {name} | " + " | ".join(f(str(h * STEP)) for h in steps) + " |")
    each = lambda f, form: [(STAGES[m], lambda h, q=q: form.format(np.mean([f(s["test"], h) for s in q]))) for m, q in got.items()]
    print(f"\n{len(test)} test runs, {(D.onset[test] < NEVER).sum()} reach a crush")
    still, one = next(iter(S.values()))["nothing changes"], next(iter(got.values()))[0]["test"]["crush"]
    rows("People per patch, share of variation explained", hs, [("Nothing changes", lambda h: f"{still[h]['r2']:.3f}"), *each(lambda s, h: s["people"][h]["r2"], "{:.3f}")])
    rows("Will a crush start within this time? Average precision", ws, [("Knowing nothing", lambda h: f"{one[h]['chance']:.2f}"), *each(lambda s, h: s["crush"][h]["ap"], "{:.2f}")])
    rows("Crushes warned of, from half as far ahead", ws, [("Crushes scored", lambda h: str(one[h]["crushes"])), *each(lambda s, h: 100 * s["crush"][h]["caught"], "{:.0f}%")])
    rows("False alarms, share of quiet moments", ws, each(lambda s, h: 100 * s["crush"][h]["false_alarms"], "{:.1f}%"))
    for x, y in (("world", "tune"), ("tune", "sup"), ("world", "sup")):
        if x in got and y in got:
            at = lambda q, w: [dict(test=dict(crush_scores=s["test"]["crush_scores"][str(w * STEP)])) for s in q]; form = "{:+.3f} [{:+.3f}, {:+.3f}]"
            rows(f"{STAGES[x]} - {STAGES[y]}, with 90% ranges over test runs", [h for h in hs if h in ws], [
                ("People", lambda h: form.format(*people_gain(got[x], got[y], "test", h))),
                ("Crush precision", lambda h: form.format(*crush_gain(at(got[x], int(h) // STEP), at(got[y], int(h) // STEP), "test", D.onset[test], D.T,
                                                                      frames=moments(D.T, int(h) // STEP), warn=(int(h) // STEP,))))])


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", help="folder of saved station runs"); p.add_argument("--out", default="data/ssl-station")
    p.add_argument("--steps", type=int, default=3000, help="per stage"); p.add_argument("--batch", type=int, default=4, help="windows per step")
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--lam", type=float, default=0.5); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checks", type=int, default=32, help="validation batches per check")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), help="ssl: JEPA pre-training, which tune and world need; tune: JEPA fine-tuning; sup: the same network on labels alone; world: world model")
    p.add_argument("--val-runs", type=int, help="score with only the first so many validation runs, which set the alarm level; default all")
    p.add_argument("--test-runs", type=int, help="score on only the first so many test runs; default all")
    p.add_argument("--no-score", action="store_true", help="only train. Run again without it to score what is trained")
    p.add_argument("--size", choices=SIZES, default="1m", help="trainable values; anything but 1m is saved in a folder of its own, --out with the size added")
    p.add_argument("--trial", action="store_true", help="time a few steps of each stage and save nothing")
    return p


def main(argv=None, runs=None):
    """runs: packed runs from anywhere (see station_data.pack); by default those saved in --runs."""
    a = options().parse_args(argv)
    if any(n is not None and n < 1 for n in (a.val_runs, a.test_runs)):
        raise SystemExit("--val-runs and --test-runs must be at least 1; to skip scoring, use --no-score")
    a.out += "" if a.size == "1m" else "-" + a.size; dev = "cuda" if torch.cuda.is_available() else "cpu"
    if runs is None and not a.runs:
        raise SystemExit("Say where the runs are: --runs data/<folder>")
    D = Runs(saved_runs(a.runs) if runs is None else runs, dev)
    print(", ".join(f"{len(v)} {k}" for k, v in D.runs.items()) + f" runs in memory, {sum(v.nbytes for r in D.list for v in r.values()) / 1e9:.2f} GB, training on {dev}", flush=True)
    if a.trial:
        each = {s: train(s, a, D, trial=30) for s in a.stages}
        for s, (sec, gb) in each.items():
            print(f"{STAGES[s]}: {sec:.2f} s a step, {gb:.1f} GB on the graphics card, {sec * a.steps / 3600:.1f} h for {a.steps} steps")
        return each
    if any(not len(v) for v in D.runs.values()):
        raise SystemExit("Training needs runs in all of train, val and test; make more")
    if "ssl" not in a.stages and set(PRETRAINED) & set(a.stages) and not os.path.exists(os.path.join(a.out, f"ssl-s{a.seed}.pt")):
        raise SystemExit("The JEPA pre-training comes first: add ssl to --stages")
    os.makedirs(a.out, exist_ok=True); ending = D.score_only(a.val_runs, a.test_runs)
    for stage in [s for s in STAGES if s in a.stages]:
        path = os.path.join(a.out, f"{stage}-s{a.seed}")
        if not os.path.exists(path + ".pt"):
            train(stage, a, D)
        if stage != "ssl" and not a.no_score and not os.path.exists(path + ending):
            model, crush = make(stage, dev, a.size); q = torch.load(path + ".pt", map_location=dev, weights_only=True)
            if stage in READS:
                model.separate(HORIZONS)
            model.load_state_dict(q["model"]); crush.load_state_dict(q["crush"]); scores, still = score(model, crush, D)
            with open(path + ending + ".tmp", "w") as f:
                json.dump({"args": vars(a), "best_step": q["best_step"], "scores": dict(test=scores), "nothing changes": still}, f)
            os.replace(path + ending + ".tmp", path + ending)
    if not a.no_score and any(f.endswith(ending) for f in os.listdir(a.out)):
        table(a.out, D, ending)


if __name__ == "__main__":
    main()
