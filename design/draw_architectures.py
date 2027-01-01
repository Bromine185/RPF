"""Draws "Model architectures.png".   python design/draw_architectures.py

One lane per model. To add a model, write a lane function and append it to LANES.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
INK, GREY, LINE = "#1b1f24", "#55606c", "#8a94a0"
BLUE, PURPLE, RED = ("#e8eef6", "#4a6fa5"), ("#efe8f6", "#7a56a3"), ("#fbe5e4", "#b8433f")
OLIVE, GREEN, ORANGE, TEAL = ("#eff2dd", "#6f7d1e"), ("#e3f1ec", "#2f7f69"), ("#fbeedd", "#b56a1c"), ("#e0f0f5", "#1f7490")
WIDTH, LANE, GAP, TOP, FOOT = 200, 37, 3.5, 45, 8


def box(x, y, w, h, colour, title, sub="", size=14, small=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=colour[0], ec=colour[1], lw=1.6, zorder=2))
    lines = sub.count("\n") + 1 if sub else 0
    middle = y + h / 2 + lines * 1.05
    ax.text(x + w / 2, middle, title, ha="center", va="center", fontsize=size, weight="bold", color=INK, zorder=3)
    if sub:
        ax.text(x + w / 2, middle - 1.7, sub, ha="center", va="top", fontsize=small, color=GREY, zorder=3, linespacing=1.3)


def path(points, colour=LINE, dashed=False):
    """A line through the points, with an arrowhead at the end."""
    style = (0, (4, 2.5)) if dashed else "-"
    ax.plot(*zip(*points), color=colour, lw=2, ls=style, zorder=1.5)
    (x0, y0), (x1, y1) = points[-2:]
    d = max(abs(x1 - x0), abs(y1 - y0))
    ax.annotate("", (x1, y1), (x1 - (x1 - x0) / d * .1, y1 - (y1 - y0) / d * .1), zorder=1.6,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=2, mutation_scale=17, shrinkA=0, shrinkB=0))


def note(x, y, text, colour=GREY, size=11.5, **kw):
    ax.text(x, y, text, fontsize=size, color=colour, va="center", zorder=4, **{"ha": "center", **kw})


def lane(y, colour, name, idea, size):
    ax.add_patch(FancyBboxPatch((4, y), 192, LANE, boxstyle="round,pad=0,rounding_size=1.6", fc="white", ec=colour[1], lw=2, zorder=0))
    ax.text(8, y + LANE - 4.2, name, fontsize=18, weight="bold", color=colour[1], va="center")
    ax.text(192, y + LANE - 4.2, size, fontsize=11.5, color=GREY, va="center", ha="right")
    ax.text(8, y + LANE - 8.6, idea, fontsize=12.5, color=INK, va="center")


def xgboost(y):
    c = OLIVE
    lane(y, c, "XGBoost", "Many small decision trees, each correcting the ones before it. It looks at one patch at a time.",
         "a separate model for each forecast distance")
    m = y + 13.5
    box(8, m - 9, 47, 18, c, "One row of numbers per patch", "this patch over the last 4 snapshots\ncrowding and movement 3 patches each way\nwho is walking towards it, and from where\nwho is due to arrive")
    for i, x in enumerate((67, 82, 105)):
        box(x, m - 5.5, 11, 11, c, "Tree", ("1", "2", "up to 1,500")[i], small=10.5)
    path([(55, m), (67, m)], c[1]); path([(78, m), (82, m)], c[1]); path([(93, m), (105, m)], c[1])
    ax.add_patch(Rectangle((96, m - 1), 5, 2, fc="white", ec="none", zorder=1.7)); note(98.5, m, "· · ·", c[1], 16)
    note(91.5, m - 8, "each tree asks up to 6 yes/no questions")
    box(129, m - 5.5, 22, 11, c, "Add them up", "= change from now")
    path([(116, m), (129, m)], c[1])
    result(m, 151, c)


def result(m, x, c, title="Add to the count now", sub="= people in each patch"):
    box(164, m - 6, 28, 12, RED, title, sub, size=13)
    path([(x, m), (164, m)], c[1])


def sequence(y, c, name, idea, size, width, middle):
    """The parts the GRU and TCN share: inputs in, their own middle, a direct path, and the output."""
    lane(y, c, name, idea, size)
    m = y + 16.5
    box(8, m - 6, 25, 12, c, "16 steps in a row", "4 seen, then 12 future\n(arrivals only)", size=13, small=11)
    box(40, m - 6, 18, 12, c, "Linear layer", f"303 → {width}\nGELU")
    path([(33, m), (40, m)], c[1])
    middle(m)
    box(130, m - 6, 21, 12, c, "Linear layer", f"{width} → 75 patches\ndropout 0.4")
    result(m, 151, c)
    path([(20.5, m - 6), (20.5, y + 4.5), (157.5, y + 4.5), (157.5, m - .3)], c[1], dashed=True)
    note(89, y + 6.6, "direct path: the last 2 snapshots go straight to every forecast, so detail isn't squeezed out", c[1])


def gru(y):
    def middle(m):
        for i, x in enumerate((66, 82, 109)):
            box(x, m - 5.5, 12, 11, GREEN, "GRU", ("step 1", "step 2", "step 16")[i], small=10.5)
        path([(58, m), (66, m)], GREEN[1]); path([(78, m), (82, m)], GREEN[1]); path([(94, m), (109, m)], GREEN[1])
        ax.add_patch(Rectangle((98.5, m - 1), 6, 2, fc="white", ec="none", zorder=1.7)); note(101.5, m, "· · ·", GREEN[1], 16)
        path([(121, m), (130, m)], GREEN[1])
    sequence(y, GREEN, "GRU", "Reads the steps in order, carrying a memory of 256 numbers from each to the next.", "about 1.0 million trainable values", 256, middle)


def tcn(y):
    def middle(m):
        before = 58
        for i, gap in enumerate((5, 10, 20, 40, 80)):
            x = 64 + i * 12.2
            box(x, m - 6, 9.6, 12, ORANGE, "Block", f"gap\n{gap} s", size=12.5, small=10.5)
            path([(before, m), (x, m)], ORANGE[1]); before = x + 9.6
        path([(before, m), (130, m)], ORANGE[1])
    sequence(y, ORANGE, "TCN", "Looks at many steps at once, through blocks that reach further and further back, never forward.",
             "about 1.7 million trainable values", 192, middle)


def physics(y):
    c = TEAL
    lane(y, c, "Physics-guided network", "The network only decides how people move. Nobody can appear or vanish, so change = inflow − outflow.",
         "about 69,000 trainable values")
    m = y + 14
    box(8, m - 6.8, 32, 13.6, c, "Read the 4 snapshots", "small map filters (32 wide)\n→ a map of hidden notes, and a guess\nat the queue outside each entrance", size=13, small=10.5)
    ax.add_patch(FancyBboxPatch((47, y + 2.2), 109, LANE - 13.4, boxstyle="round,pad=0,rounding_size=1.2", fc="#f5fafc", ec=c[1], lw=1.4, ls=(0, (4, 2.5)), zorder=.5))
    note(101.5, y + 23.4, "repeated for every 5 s: 12 times to reach 60 s", c[1], 12, weight="bold")
    box(50, m - 6.8, 29, 13.6, c, "Update the notes", "from who is where,\nwho is due and who is queueing\n(map filters, dropout 0.2)", size=13, small=10.5)
    box(85, m - 6.8, 32, 13.6, c, "Decide the moves", "15 possible moves per direction,\nplus room at each entrance; starts from\n“denser crowds walk slower”", size=13, small=10.5)
    box(123, m - 6.8, 30, 13.6, c, "Move the people", "right- and left-walkers separately;\nin from the queue, along,\nand out at the far end", size=13, small=10.5)
    path([(40, m), (50, m)], c[1]); path([(79, m), (85, m)], c[1]); path([(117, m), (123, m)], c[1])
    path([(138, m - 6.8), (138, y + 4.2), (64.5, y + 4.2), (64.5, m - 6.8)], c[1])
    result(m, 153, c, "Count the people", "right + left walkers")


def world(y):
    c = PURPLE
    lane(y, c, "Physics-guided world model", "A pre-trained network senses how the crowd behaves; physics keeps count of the people. Starts as plain physics.",
         "about 1.0 million trainable values (station: 1 or 10 million)")
    m = y + 14
    box(8, m - 6.8, 32, 13.6, c, "Read the 4 snapshots", "first learns from runs without labels,\nby predicting its own next summary\n→ 32 hidden notes per patch", size=13, small=10.5)
    ax.add_patch(FancyBboxPatch((47, y + 2.2), 109, LANE - 13.4, boxstyle="round,pad=0,rounding_size=1.2", fc="#faf8fd", ec=c[1], lw=1.4, ls=(0, (4, 2.5)), zorder=.5))
    note(101.5, y + 23.4, "repeated for every 5 s: 12 times to reach 60 s; station: 96 times to reach 8 minutes", c[1], 12, weight="bold")
    box(50, m - 6.8, 29, 13.6, c, "Update the notes", "from the last 4 sets of notes,\nwho is where now,\nand who is due", size=13, small=10.5)
    box(85, m - 6.8, 32, 13.6, c, "Correct the physics", "speed, direction, room and openings\nfor each 2 m square; station: also\nwhich of 6 ways out people take", size=13, small=10.5)
    box(123, m - 6.8, 30, 13.6, c, "Move the people", "once a second, through real openings;\nstation: three levels, joined by\nstairs, escalators and lifts", size=13, small=10.5)
    path([(40, m), (50, m)], c[1]); path([(79, m), (85, m)], c[1]); path([(117, m), (123, m)], c[1])
    path([(138, m - 6.8), (138, y + 4.2), (64.5, y + 4.2), (64.5, m - 6.8)], c[1])
    result(m, 153, c, "Count the people", "+ will a crush start?\n(station: up to 8 min)")


LANES = [xgboost, gru, tcn, physics, world]

height = TOP + FOOT + len(LANES) * (LANE + GAP)
fig, ax = plt.subplots(figsize=(20, height / 10), dpi=130)
ax.set_xlim(0, WIDTH); ax.set_ylim(0, height); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
ax.text(4, height - 6, "How many people will be in each part of the corridor or station?", fontsize=26, weight="bold", color=INK, va="center")
ax.text(4, height - 11.5, "The models we have built so far. All were tested on the corridor; the world model also has a version for Trichy station, not trained yet.",
        fontsize=14, color=GREY, va="center")
y = height - TOP + 7
box(4, y, 62, 20, BLUE, "Seen: the last 4 snapshots, 5 s apart", "corridor split into 75 patches of 4 m × 4 m;\neach has its head count, movement along and across,\nand the balance of right- and left-walkers")
box(73, y, 50, 20, PURPLE, "Told: who is due to arrive", "scheduled people at each end,\nfor every 5 s of the forecast")
box(134, y, 62, 20, RED, "Predicted: people in each patch", "5, 10, 30 and 60 s ahead;\nin the station, up to 8 minutes")
path([(123, y + 10), (134, y + 10)]); note(69.5, y + 10, "+", INK, 20)
for i, draw in enumerate(LANES):
    draw(height - TOP - (i + 1) * (LANE + GAP) + GAP)
note(4, 4, "XGBoost stops adding trees, and the networks keep their best version (of 3,000 training steps), using separate validation runs.", ha="left", size=12)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model architectures.png"), facecolor="white")
