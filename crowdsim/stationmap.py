"""Draw the station geometry to scale as one SVG, straight from the simulator's layout."""
from html import escape
import numpy as np
from . import trichy as T
from .station import trichy

FILL = {"platform": "#d9e8d4", "deck": "#9cc3ef", "stair": "#f6c583", "landing": "#dccdf0"}


def draw(path):
    g, out = trichy(), []
    t = lambda x, y, s, size=13, **k: out.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" ' + " ".join(f'{a.replace("_", "-")}="{v}"' for a, v in k.items())
        + f'>{escape(s)}</text>')
    line = lambda a, b, c, d, col="#222", w=1.5, extra="": out.append(
        f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{col}" stroke-width="{w}" {extra}/>')

    def plan(ox, oy, k, x0, x1, treads):
        X = lambda x: ox + (min(max(x, x0), x1) - x0) * k
        Y = lambda y: oy + y * k
        for p in g.parts:
            a, b, c, d = p["rect"]
            if c <= x0 or a >= x1:
                continue
            out.append(f'<rect x="{X(a):.1f}" y="{Y(b):.1f}" width="{X(c) - X(a):.1f}" height="{(d - b) * k:.1f}" fill="{FILL[p["kind"]]}"/>')
            if treads and p["kind"] == "stair":
                for q in np.arange(a + 1, c, 1.0):
                    line(X(q), Y(b), X(q), Y(d), "#c98a35", .7)
        for a, b, c, d in g.walls:
            if c > x0 and a < x1:
                line(X(a), Y(b), X(c), Y(d), w=1.6 if treads else 1)
        for d in g.doors:
            a, b, c, e = d["seg"]
            if c >= x0 and a <= x1:
                line(X(a), Y(b), X(c), Y(e), "#c0392b", 5)
        return X, Y

    t(40, 44, "Tiruchchirappalli Junction: station geometry used by the crowd simulator", 24, font_weight=700)
    t(40, 68, "To scale, seen from above. Platform outlines from OpenStreetMap; bridge and stairs measured on aerial imagery (about 1 m accuracy).", 14, fill="#555")
    t(40, 88, "Walkable widths of the bridge, stairs and doors are ESTIMATES, because roofs hide them. Measure them on site before trusting crush results.", 14, fill="#b03020", font_weight=700)
    k = 1.95
    X, Y = plan(40, 130, k, 0, T.LENGTH, False)
    for name, face, y0, y1, x0, x1, _ in T.PLATFORMS:
        t(X(x0) + 6, Y((y0 + y1) / 2) + 4, f"{name}:  {x1 - x0:.0f} × {y1 - y0:.1f} m", 12, font_weight=600)
    t(X(T.MAIN_FOOT) + 8, Y(12) + 4, "Main entrance", 12, fill="#c0392b", font_weight=600)
    t(X(388), Y(164.4) + 18, "Second entry (Kallukuzhi)", 12, fill="#c0392b", font_weight=600, text_anchor="middle")
    line(X(0), Y(178), X(100), Y(178), w=3); t(X(50), Y(178) + 16, "100 m", 12, text_anchor="middle")
    # x runs 33.3 degrees north of east; the page's y runs down.
    th = np.radians(T.AXIS_DEG); nx, ny = np.sin(th), -np.cos(th); cx, cy = 1660, 180
    line(cx - 22 * nx, cy - 22 * ny, cx + 22 * nx, cy + 22 * ny, w=2.5, extra='marker-end="url(#a)"')
    t(cx + 40 * nx, cy + 40 * ny + 4, "N", 14, font_weight=700, text_anchor="middle")

    top, k = 560, 6.0
    t(40, top - 22, "Bridge and stairs, enlarged", 18, font_weight=700)
    X, Y = plan(110, top, k, 385, 475, True)
    for name, face, y0, y1, x0, x1, yc in T.PLATFORMS:
        t(X(385) - 8, Y((y0 + y1) / 2) + 5, name, 15, font_weight=700, text_anchor="end")
        t(X((T.WEST[0] + T.WEST[1]) / 2), Y(yc - T.WEST_WIDTH / 2) - 5, f"{T.WEST[1] - T.WEST[0]:.1f} × {T.WEST_WIDTH:.1f}", 11, text_anchor="middle")
        t(X(sum(T.EAST) / 2), Y(yc - T.EAST_WIDTH / 2) - 5, f"{T.EAST[1] - T.EAST[0]:.1f} × {T.EAST_WIDTH:.1f}", 11, text_anchor="middle")
    for name, y, w in T.MAIN_FLIGHTS:
        t(X(T.MAIN_FOOT) + 8, Y(y) + 4, f"{name}, {T.MAIN_FOOT - T.BRIDGE[1]:.1f} × {w:.1f}", 12, fill="#c0392b")
    mid = X(sum(T.BRIDGE) / 2)
    t(mid, Y(132), f"Bridge {T.BRIDGE_Y[1] - T.BRIDGE_Y[0]:.0f} × {T.BRIDGE[1] - T.BRIDGE[0]:.0f} m", 13, font_weight=700,
      text_anchor="middle", transform=f"rotate(-90 {mid:.1f} {Y(132):.1f}) translate(0 4)")
    line(X(385), Y(171), X(405), Y(171), w=3); t(X(395), Y(171) + 16, "20 m", 12, text_anchor="middle")

    x, y = 860, top
    t(x, y - 22, "Dimensions and how sure we are", 18, font_weight=700)
    rows = [("Item", "Size", "Where from")]
    rows += [(f"Platform {n}", f"{b - a:.0f} m long, {d - c:.1f} m wide", "OpenStreetMap, squared off") for n, _, c, d, a, b, _ in T.PLATFORMS]
    rows += [("Bridge length", f"{T.BRIDGE_Y[1] - T.BRIDGE_Y[0]:.0f} m", "Aerial imagery"),
             ("Bridge clear width", f"{T.BRIDGE[1] - T.BRIDGE[0]:.1f} m", "ESTIMATE (roof is 6.0 m)"),
             ("West stairs, length", f"{T.WEST[1] - T.WEST[0]:.1f} m, then {T.WEST[2] - T.WEST[1]:.1f} m landing", "Aerial imagery"),
             ("West stairs, clear width", f"{T.WEST_WIDTH:.1f} m", "ESTIMATE (roof is about 7.5 m)"),
             ("East stairs, length", f"{T.EAST[1] - T.EAST[0]:.1f} m", "Aerial imagery"),
             ("East stairs, clear width", f"{T.EAST_WIDTH:.1f} m", "ESTIMATE (roof is about 6.7 m)"),
             ("Main entrance stairs", f"{T.MAIN_FLIGHTS[1][2]:.1f} m and {T.MAIN_FLIGHTS[0][2]:.1f} m wide", "Position imagery, width ESTIMATE"),
             ("Street doors on P1 and P8", f"{T.EXIT_WIDTH:.0f} m wide", "ESTIMATE, position and width")]
    for i, r in enumerate(rows):
        yy = y + 12 + i * 27
        for dx, s in zip((0, 235, 505), r):
            t(x + dx, yy, s, 14, **({"font_weight": 700} if i == 0 else {"fill": "#b03020"} if "ESTIMATE" in s else {}))
        line(x, yy + 9, x + 800, yy + 9, "#ddd", 1)
    yy = y + 12 + len(rows) * 27 + 20
    for kind, text in (("platform", "Platform"), ("deck", "Bridge deck"), ("landing", "Landing beside the lift"), ("stair", "Stairs")):
        out.append(f'<rect x="{x}" y="{yy - 12}" width="22" height="15" fill="{FILL[kind]}" stroke="#222"/>'); t(x + 30, yy, text, 14); yy += 25
    line(x, yy - 5, x + 22, yy - 5, "#c0392b", 5); t(x + 30, yy, "Way in or out of the station", 14); yy += 40
    t(x, yy, "What is simplified", 18, font_weight=700); yy += 26
    for s in ("The strip of platform beside the stairs and under the bridge is left out, so each platform is two halves.",
              "P1, P4/5, P6/7 and P8 taper or curve near their far ends in reality; here they are straight.",
              "Imagery shows six stair roofs of a second colour and six lift towers, matching the published six escalators",
              "and six lifts. We infer that the west side carries the escalators. They are treated as plain stairs.",
              "No source we found describes a pedestrian subway. If there is one, it is missing here.",
              "Platform 1A shares the P1 outline and is not separate."):
        t(x, yy, s, 14); yy += 22
    t(x, yy + 14, T.SOURCES, 12, fill="#555")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1760 1630" font-family="system-ui,Helvetica,Arial,sans-serif">'
           '<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>'
           '<rect width="1760" height="1630" fill="#fff"/>' + "\n".join(out) + "</svg>")
    with open(path, "w") as f:
        f.write(svg)
    return path
