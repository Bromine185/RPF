"""GRU and TCN forecasters: read the last CONTEXT frames, then step into the future.

Each future step is 5 s and is given only the scheduled arrivals. The output is the
change in head count from now, for every 4 m patch.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .data import SCALE, STEP
from .evaluate import horizons, score, starts
from .model import CONTEXT
from .train import COUNT, VAL, batch

GRID = (25, 3)                          # patches along and across the corridor
PATCHES = 25 * 3
FRAME = 4 * PATCHES                     # channels x patches in one frame
STEP_INPUT = FRAME + 3                  # a frame, arrivals at both ends, and a "this is the future" mark
TRAIN_STEPS, BATCH, CHECK_EVERY = 3000, 64, 100
INPUT_DROPOUT = 0.2


class Gru(nn.Module):
    def __init__(self, width=256, dropout=0.4):
        super().__init__()
        self.inp = nn.Linear(STEP_INPUT, width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, PATCHES))

    def forward(self, x):
        return self.out(self.gru(F.gelu(self.inp(x)))[0])


class CausalBlock(nn.Module):
    """Two convolutions that only look back, plus a shortcut."""
    def __init__(self, width, dilation):
        super().__init__()
        self.pad = (2 * dilation, 0)
        self.drop = nn.Dropout(0.1)
        self.first = nn.Conv1d(width, width, 3, dilation=dilation)
        self.second = nn.Conv1d(width, width, 3, dilation=dilation)

    def forward(self, x):
        y = self.drop(F.gelu(self.first(F.pad(x, self.pad))))
        return x + self.drop(F.gelu(self.second(F.pad(y, self.pad))))


class Tcn(nn.Module):
    def __init__(self, width=192, dropout=0.4):
        super().__init__()
        self.inp = nn.Linear(STEP_INPUT, width)
        self.body = nn.Sequential(*(CausalBlock(width, d) for d in (1, 2, 4, 8, 16)))   # sees back 125 steps
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, PATCHES))

    def forward(self, x):
        return self.out(self.body(F.gelu(self.inp(x)).transpose(1, 2)).transpose(1, 2))


class WithDirectPath(nn.Module):
    """Adds a linear path from the last two known frames to every future step. Without it
    all positions must squeeze through the network's memory, and near forecasts suffer."""
    def __init__(self, network, future_steps):
        super().__init__()
        self.network, self.future_steps = network, future_steps
        self.direct = nn.Linear(2 * FRAME, PATCHES * future_steps)
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.direct.bias)

    def forward(self, x):
        now, before = x[:, CONTEXT - 1, :FRAME], x[:, CONTEXT - 2, :FRAME]
        direct = self.direct(torch.cat([now, now - before], 1)).unflatten(1, (self.future_steps, PATCHES))
        return self.network(x) + F.pad(direct, (0, 0, CONTEXT, 0))


class SequenceForecaster(nn.Module):
    """forward(context, arrivals): (B, CONTEXT, 4, 25, 3), (B, steps, 2) -> people per patch (B, steps, 25, 3)."""
    def __init__(self, network, future_steps):
        super().__init__()
        self.model = WithDirectPath(network, future_steps)

    def forward(self, context, arrivals):
        B, steps = arrivals.shape[:2]
        scale = context.new_tensor(SCALE)[:, None, None] * 16
        x = context.new_zeros(B, CONTEXT + steps, STEP_INPUT)
        x[:, :CONTEXT, :FRAME] = F.dropout((context / scale).flatten(2), INPUT_DROPOUT, self.training)
        x[:, CONTEXT:, FRAME:FRAME + 2] = arrivals / 20
        x[:, CONTEXT:, -1] = 1
        return context[:, -1:, 0] + COUNT * self.model(x)[:, CONTEXT:].unflatten(2, GRID)


@torch.no_grad()
def forecast_runs(model, patches, arrivals, runs, every):
    """Forecast and true head counts: (run, start, horizon, 25, 3) each."""
    model.eval()
    T = patches.shape[1]
    steps, seconds = horizons(T), torch.as_tensor(starts(T, every))
    predicted, truth = [], []
    for r in runs:
        context = torch.stack([patches[r][seconds - (CONTEXT - 1 - k) * STEP] for k in range(CONTEXT)], 1)
        due = torch.stack([arrivals[r][seconds + k * STEP] for k in range(max(steps))], 1)
        predicted.append(model(context, due)[:, [h - 1 for h in steps]])
        truth.append(torch.stack([patches[r][seconds + h * STEP, 0] for h in steps], 1))
    return torch.stack(predicted), torch.stack(truth)


def train_and_score(build, patches, arrivals, train_runs, scored_runs, seed, replay=False):
    """Train on every future step at once, keep the version that is best on the validation
    runs, and return its scores as {seconds ahead: score}.

    build(future_steps) makes a model called as model(context, arrivals). replay records the
    model's GPU work once and replays it, which is about 4 times faster for models made of
    many small operations. It needs every tensor the model uses to be on the GPU.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    patches, arrivals = torch.as_tensor(patches).to(device), torch.as_tensor(arrivals).to(device)
    train_runs = torch.as_tensor(train_runs)
    steps = horizons(patches.shape[1])
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = build(max(steps)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAIN_STEPS)
    if replay and device == "cuda":
        example = patches.new_zeros(BATCH, CONTEXT, 4, *GRID), arrivals.new_zeros(BATCH, max(steps), 2)
        torch.cuda.make_graphed_callables(model, example)       # used in training only; scoring runs normally
    best_error, best_weights = np.inf, None
    for step in range(1, TRAIN_STEPS + 1):
        model.train()
        g, due = batch(patches, arrivals, train_runs, BATCH, generator, CONTEXT + max(steps))
        predicted = model(g[:, :CONTEXT], due[:, CONTEXT - 1:-1])
        loss = F.mse_loss(predicted / COUNT, g[:, CONTEXT:, 0] / COUNT)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % CHECK_EVERY == 0:
            error = float(F.mse_loss(*forecast_runs(model, patches, arrivals, VAL, 3)))
            if error < best_error:
                best_error, best_weights = error, {k: w.clone() for k, w in model.state_dict().items()}
    model.load_state_dict(best_weights)
    predicted, truth = (v.cpu().double().numpy() for v in forecast_runs(model, patches, arrivals, scored_runs, 1))
    return {h * STEP: score(predicted[:, :, i], truth[:, :, i]) for i, h in enumerate(steps)}
