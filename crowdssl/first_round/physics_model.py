"""Physics-guided forecaster: the network only decides how people move, never how many there are.

Every 5 s step moves people between neighbouring patches, out of the far end, and in from a
queue outside each entrance. So the head count changes only by inflow minus outflow, exactly,
and can never be negative. People walking right and left are tracked separately. Moves start
from the measured rule that people walk slower in denser crowds; the network learns corrections.

The queue matters: when an entrance is full, scheduled people wait outside. No forecaster is
told its length, so this one estimates it from the frames it sees.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .data import PATCH, SCALE, STEP
from .model import CONTEXT
from .train import COUNT

BACK, AHEAD = 1, 3                      # patches a person may move in 5 s: 4 m back to 12 m ahead
MOVES = (BACK + 1 + AHEAD) * 3          # and one patch to either side
SPREAD = 0.6                            # patches; how far people typically stray from the average walk
USUAL_ROOM = 4                          # people let in per patch, direction and step before learning
ENTRY = 3                               # patch columns that people entering may reach within a step


def walking_speed(density):
    """Weidmann's measured average speed (m/s) at a density in people/m2."""
    return 1.34 * (1 - torch.exp(-1.913 * (1 / density.clamp(0.05, 5.4) - 1 / 5.4)))


class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.drop = nn.Dropout2d(dropout)
        self.norm = nn.GroupNorm(1, width)
        self.first = nn.Conv2d(width, width, (5, 3), padding=(2, 1))
        self.second = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return x + self.second(self.drop(F.gelu(self.first(self.norm(x)))))


class PhysicsGuided(nn.Module):
    """forward(context, arrivals): (B, CONTEXT, 4, 25, 3), (B, steps, 2) -> people per patch (B, steps, 25, 3)."""
    def __init__(self, width=32, dropout=0.2):
        super().__init__()
        self.read = nn.Sequential(nn.Conv2d(4 * CONTEXT + 1, width, 1), Block(width, dropout), Block(width, dropout))
        self.queue = nn.Linear(2 * width, 2)
        self.mix = nn.Sequential(nn.Conv2d(width + 7, width, 1), Block(width, dropout), Block(width, dropout))
        self.moves = nn.Conv2d(width, 2 * (MOVES + 1), 1)       # per direction: where to go, and room to enter
        nn.init.zeros_(self.moves.weight)                       # starts as average walking, then learns corrections
        nn.init.zeros_(self.moves.bias)
        self.register_buffer("scale", torch.tensor(SCALE)[:, None, None] * 16, persistent=False)
        self.register_buffer("ahead", torch.arange(-BACK, AHEAD + 1.).repeat_interleave(3).view(-1, 1, 1))
        self.register_buffer("aside", torch.tensor([-1., 0, 1]).repeat(BACK + 1 + AHEAD).view(-1, 1, 1))
        self.register_buffer("kernels", torch.eye(MOVES).view(MOVES, 1, BACK + 1 + AHEAD, 3))
        allowed = torch.ones(BACK + 1 + AHEAD, 3, 25, 3, dtype=torch.bool)
        allowed[:, 0, :, 0] = allowed[:, 2, :, 2] = False       # side walls
        allowed[:BACK, :, 0] = False                            # nobody leaves by the end they came in
        self.register_buffer("blocked", ~allowed.flatten(0, 1))

    def usual_walk(self, density):
        """Log-chance of each move for someone walking at the usual speed for this density."""
        distance = walking_speed(density)[:, None] * STEP / PATCH
        return -((self.ahead - distance) ** 2 + self.aside ** 2) / (2 * SPREAD ** 2)

    def advance(self, people, waiting, logits, room):
        """One direction, facing +x. Returns people, those still waiting, and those who left."""
        share = logits.masked_fill(self.blocked, -torch.inf).softmax(1)
        spread = F.conv_transpose2d(share * people[:, None], self.kernels)[:, 0, :, 1:4]
        room = F.softplus(room[:, :ENTRY]) + 1e-4
        capacity = room.sum((1, 2))
        entering = waiting * -torch.expm1(-capacity / (waiting + 1e-4))      # at most the queue, at most the room
        inside, left = spread[:, BACK:BACK + 25], spread[:, BACK + 25:].sum((1, 2))
        entered = F.pad(room * (entering / capacity)[:, None, None], (0, 0, 0, 25 - ENTRY))
        return inside + entered, waiting - entering, left

    def step(self, state, right, left, queue, due):
        """Move everyone 5 s on. queue and due are (B, 2): left entrance, right entrance."""
        waiting = queue + due
        B, ones = len(right), torch.ones_like(right)
        outside = torch.cat([due / 20, waiting / 100], 1)[:, :, None, None].expand(B, 4, 25, 3)
        state = self.mix(torch.cat([state, torch.stack([right / COUNT, left / COUNT, ones], 1), outside], 1))
        walk = self.usual_walk((right + left) / PATCH ** 2)
        r, l = self.moves(state).chunk(2, 1)
        # Both directions move in one batch, which is faster. People walking left see the corridor mirrored.
        logits = torch.cat([r, l.flip(2)])
        people, waiting, gone = self.advance(torch.cat([right, left.flip(1)]), waiting.T.flatten(),
                                             logits[:, :MOVES] + torch.cat([walk, walk.flip(2)]), logits[:, MOVES] + USUAL_ROOM)
        right, left = people.chunk(2)
        return state, right, left.flip(1), waiting.view(2, B).T, gone.view(2, B).T

    def begin(self, context):
        """Hidden state, people walking right, people walking left, and the estimated queues."""
        seen = (context / self.scale).flatten(1, 2)
        state = self.read(torch.cat([seen, torch.ones_like(seen[:, :1])], 1))
        ends = torch.cat([state[:, :, :ENTRY].mean((2, 3)), state[:, :, -ENTRY:].mean((2, 3))], 1)
        people, net = context[:, -1, 0], context[:, -1, 3]
        return state, (people + net) / 2, (people - net) / 2, 100 * F.softplus(self.queue(ends))

    def forward(self, context, arrivals):
        state, right, left, queue = self.begin(context)
        counts = []
        for k in range(arrivals.shape[1]):
            state, right, left, queue, _ = self.step(state, right, left, queue, arrivals[:, k])
            counts.append(right + left)
        return torch.stack(counts, 1)
