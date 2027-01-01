"""Layouts as data. Add a layout by returning another Geometry; nothing else changes.

floor : walkable rectangles (x0, y0, x1, y1), not overlapping
walls : segments (x0, y0, x1, y1)
gates : openings (x, y0, y1) that people head for in turn; the outer two are the ends
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import erf


@dataclass
class Geometry:
    name: str
    length: float
    width: float
    floor: np.ndarray
    walls: np.ndarray
    gates: np.ndarray
    periodic: bool = False        # a loop in x, used only for validation

    def heading(self, pos, direction, radius):
        """Unit vector towards the nearest point of the next gate."""
        out = np.zeros_like(pos)
        out[:, 0] = direction
        if self.periodic:
            return out
        for sign in (1, -1):
            todo = direction == sign
            for x, y0, y1 in self.gates[np.argsort(self.gates[:, 0] * sign)]:
                m = todo & ((x - pos[:, 0]) * sign > 0)
                if m.any():
                    r = radius[m] + 0.05
                    ty = np.clip(pos[m, 1], y0 + r, y1 - r)
                    d = np.stack([x - pos[m, 0], ty - pos[m, 1]], 1)
                    # Look slightly past the gate so nobody turns sideways in it.
                    d[:, 0] += 0.3 * sign
                    out[m] = d / np.linalg.norm(d, axis=1, keepdims=True)
                    todo &= ~m
        return out

    def kernel_share(self, pts, R):
        """Share of the density kernel that falls on walkable floor (exact)."""
        x, y = pts[:, 0], pts[:, 1]
        c = np.zeros(len(pts))
        for x0, y0, x1, y1 in self.floor:
            fx = 2.0 if self.periodic else erf((x1 - x) / R) + erf((x - x0) / R)
            c += 0.25 * fx * (erf((y1 - y) / R) + erf((y - y0) / R))
        return np.maximum(c, 0.05)

    def width_at(self, x):
        f = self.floor
        return (f[:, 3] - f[:, 1])[(f[:, 0] <= x) & (x <= f[:, 2])].sum()


def corridor(length=100.0, width=12.0, periodic=False):
    return Geometry(
        "corridor", length, width,
        np.array([[0, 0, length, width]], float),
        np.array([[0, 0, length, 0], [0, width, length, width]], float),
        np.array([[0, 0, width], [length, 0, width]], float), periodic)


def narrowing(length=100.0, width=12.0, gap=3.0, gap_length=1.0, at=None):
    """A corridor with one narrow gap in the middle."""
    a = length / 2 if at is None else at
    b = a + gap_length
    lo, hi = (width - gap) / 2, (width + gap) / 2
    return Geometry(
        "narrowing", length, width,
        np.array([[0, 0, a, width], [a, lo, b, hi], [b, 0, length, width]], float),
        np.array([[0, 0, a, 0], [0, width, a, width], [b, 0, length, 0],
                  [b, width, length, width], [a, 0, a, lo], [a, hi, a, width],
                  [b, 0, b, lo], [b, hi, b, width], [a, lo, b, lo], [a, hi, b, hi]], float),
        np.array([[0, 0, width], [a, lo, hi], [b, lo, hi], [length, 0, width]], float))
