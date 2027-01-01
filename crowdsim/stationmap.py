"""Draw the station geometry to scale as one SVG, straight from the simulator's layout."""
from html import escape
import numpy as np
from . import trichy as T
from .station import trichy

FILL = {"platform": "#d9e8d4", "hall": "#e9e2d0", "deck": "#9cc3ef", "stair": "#f6c583", "escalator": "#e58f65",
        "landing": "#c4daf5", "lift": "#7a4fa3", "subway": "#b9b3c9"}
NAMES = (("platform", "Platform"), ("hall", "Entrance hall"), ("deck", "Footbridge"), ("landing", "Bridge landing beside the lift"),
         ("stair", "Stairs, both ways"), ("escalator", "Escalator, up only"), ("lift", "Lift"), ("subway", "Subway, below the tracks"))
RED, INK = "#c0392b", "#222"


def draw(path):
    g, out = trichy(), []

    def t(x, y, s, size=13, **k):
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
                   + " ".join(f'{a.replace("_", "-")}="{v}"' for a, v in k.items()) + f'>{escape(s)}</text>')

    def line(a, b, c, d, col=INK, w=1.5, extra=""):
        out.append(f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{col}" stroke-width="{w}" {extra}/>')

    def plan(ox, oy, k, x0, y0, x1, y1, close):
        """One view of the station: tracks and buildings, then subway, platforms and bridge from the bottom up."""
        X, Y = lambda x: ox + (x - x0) * k, lambda y: oy + (y - y0) * k
        clip = f"c{len(out)}"
        out.append(f'<clipPath id="{clip}"><rect x="{ox}" y="{oy}" width="{(x1 - x0) * k:.1f}" height="{(y1 - y0) * k:.1f}"/></clipPath>'
                   f'<g clip-path="url(#{clip})">')
        pts = lambda p: " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in p)
        for p in T.TRACKS:
            if close:                                # ties, then rails
                out.append(f'<polyline points="{pts(p)}" fill="none" stroke="#d5d0c8" stroke-width="{2.6 * k:.1f}" stroke-dasharray="{.3 * k:.1f} {.4 * k:.1f}"/>')
            out.append(f'<polyline points="{pts(p)}" fill="none" stroke="#a39c90" stroke-width="{1.676 * k if close else 1.4:.1f}"/>')
            if close:
                out.append(f'<polyline points="{pts(p)}" fill="none" stroke="#efece6" stroke-width="{1.5 * k:.1f}"/>')
        for p in T.BUILDINGS:
            out.append(f'<polygon points="{pts(p)}" fill="#efe6dc" stroke="#b9a48f"/>')
        # Stairs, lifts and halls last among the ground parts; the subway shows through as a dashed outline.
        rank = {"platform": 0, "hall": 0, "subway": 1, "landing": 2, "deck": 2, "stair": 3, "escalator": 3, "lift": 4}
        solid = np.ones(len(g.walls), bool)
        for i in g.lifts:
            solid[list(i["walls"])] = False

        def walls(ground):
            for (a, b, c, d), v, s in zip(g.walls, g.wall_levels, solid):
                if s and v != 4 and (v == 1) == ground:      # not the subway's own walls
                    line(X(a), Y(b), X(c), Y(d), w=1.5 if close else .8)

        drawn = False
        for p in sorted(g.parts, key=lambda p: rank[p["kind"]]):
            if rank[p["kind"]] > 1 and not drawn:            # the bridge covers the platform edges below it
                walls(True); drawn = True
            a, b, c, d = p["rect"]
            under = p["kind"] == "subway"
            out.append(f'<rect x="{X(a):.1f}" y="{Y(b):.1f}" width="{(c - a) * k:.1f}" height="{(d - b) * k:.1f}" fill="{FILL[p["kind"]]}"'
                       + (f' fill-opacity=".55" stroke="#5d5478" stroke-dasharray="6 4"' if under
                          else ' fill-opacity=".8"' if p["kind"] in ("deck", "landing") else "") + "/>")
            if close and p["kind"] in ("stair", "escalator"):
                for q in np.arange(a + .6, c, .6):
                    line(X(q), Y(b), X(q), Y(d), "#a8662a", .6)
            if close and p["kind"] == "escalator":
                up = -1 if p["name"] == "Main escalator" else 1; m = (b + d) / 2
                line(X((a + c) / 2 - 3 * up), Y(m), X((a + c) / 2 + 3 * up), Y(m), INK, 2.5, 'marker-end="url(#a)"')
        walls(False)
        for d in g.doors:
            a, b, c, e = d["seg"]
            line(X(a), Y(b), X(c), Y(e), RED, 6 if close else 5)
        out.append("</g>")
        return X, Y

    t(40, 46, "Tiruchchirappalli Junction as the crowd simulator sees it", 26, font_weight=700)
    t(40, 72, "To scale, seen from above. Platforms, tracks and gates from OpenStreetMap; bridge, stairs and lift towers measured on aerial imagery.", 15, fill="#555")
    t(40, 94, "Widths under roofs, and the inside of the subway, are ESTIMATES. Measure them on site before trusting crush results.", 15, fill="#b03020", font_weight=700)

    k = 1.8
    X, Y = plan(40, 120, k, 0, -8, 955, 218, False)
    for name, s in T.PLATFORMS.items():
        x0, y0, y1 = next((a, c, d) for a, b, c, d in s if b - a > 60 or name == "P8")
        t(X(x0) + 8, Y((y0 + y1) / 2) + 5, name, 14, font_weight=700)
    t(X(426), Y(4), "Footbridge", 14, text_anchor="end", font_weight=700)
    t(X(333), Y(134), "Subway (P1 to P6/7)", 14, text_anchor="middle", font_weight=700)
    t(X(560), Y(24), "1A (dead-end track behind P1)", 13)
    t(X(262), Y(26), "Station building", 13, text_anchor="middle")
    t(X(391), Y(200), "Second entry (Kallukuzhi)", 14, fill=RED, font_weight=700, text_anchor="middle")
    line(X(4), Y(205), X(104), Y(205), w=3); t(X(54), Y(205) + 18, "100 m", 13, text_anchor="middle")
    th = np.radians(T.AXIS_DEG); nx, ny = np.sin(th), -np.cos(th); cx, cy = 1700, 180      # x runs 33.3 degrees north of east
    line(cx - 22 * nx, cy - 22 * ny, cx + 22 * nx, cy + 22 * ny, w=2.5, extra='marker-end="url(#a)"')
    t(cx + 42 * nx, cy + 42 * ny + 4, "N", 15, font_weight=700, text_anchor="middle")

    top, k = 590, 7.0
    t(40, top - 18, "Subway and footbridge, enlarged", 20, font_weight=700)
    X, Y = plan(110, top, k, 310, -4, 475, 176, True)
    for name, s in T.PLATFORMS.items():
        y0, y1 = next(q[2:] for q in s if q[0] <= 395 <= q[1])
        t(X(310) - 10, Y((y0 + y1) / 2) + 6, name, 17, font_weight=700, text_anchor="end")
        t(X(376), Y((y0 + y1) / 2) + (22 if name == "P1" else 5), f"{y1 - y0:.1f} m wide", 12, fill="#555", text_anchor="middle")
    for d in g.doors:
        a, b, c, e = d["seg"]
        below = d["exit"] == "Second entry"
        t(X((a + c) / 2), Y(b) + (22 if below else -8 if d["name"] != "Gate 3, bridge entrance" else -6), d["name"], 13, fill=RED, font_weight=700, text_anchor="middle")
    for x, y, s in (((T.BRIDGE[0] + T.BRIDGE[1]) / 2, 134, f"Footbridge, {T.BRIDGE_Y[1] - T.BRIDGE_Y[0]:.0f} × {T.BRIDGE[1] - T.BRIDGE[0]:.0f} m"),
                    ((T.SUBWAY[0] + T.SUBWAY[1]) / 2, 81.5, "Subway, 3 m")):
        t(X(x), Y(y), s, 13, font_weight=700, text_anchor="middle", transform=f"rotate(-90 {X(x):.1f} {Y(y):.1f}) translate(0 5)")
    for name, y in T.STAIR_Y.items():
        lift = next(c for n, c, *_ in T.LIFTS if n == name)
        t(X(lift[2]) + 4 if name != "P8" else X(lift[0]) - 6, Y((lift[1] + lift[3]) / 2) + 5, "lift", 13, fill=FILL["lift"], font_weight=700,
          text_anchor="start" if name != "P8" else "end")
    t(X(432.7) - 6, Y(4.8) + 5, "lift", 13, fill=FILL["lift"], font_weight=700, text_anchor="end")
    line(X(312), Y(170), X(332), Y(170), w=3); t(X(322), Y(170) + 18, "20 m", 13, text_anchor="middle")

    x, y = 1310, top + 4
    for kind, text in NAMES:
        out.append(f'<rect x="{x}" y="{y - 13}" width="24" height="16" fill="{FILL[kind]}" stroke="{INK}"/>'); t(x + 34, y, text, 15); y += 26
    line(x, y - 5, x + 24, y - 5, RED, 6); t(x + 34, y, "Street door", 15); y += 44
    rise = f"{T.BRIDGE_HEIGHT:.0f} m up"
    rows = [("Footbridge", f"{T.BRIDGE[1] - T.BRIDGE[0]:.0f} m wide, {rise}", "news report"),
            ("Bridge stairs", f"{T.EAST_FOOT - T.BRIDGE[1]:.1f} m long", "imagery"), ("", f"{T.EAST_WIDTH:.1f} m wide", "ESTIMATE"),
            ("Bridge escalators", f"{T.ESCALATOR[1] - T.ESCALATOR[0]:.1f} m long", "imagery"), ("", f"{T.ESCALATOR_WIDTH:.1f} m wide, single file", "ESTIMATE"),
            ("Lifts", "6 towers", "imagery"), ("", "2 × 2 m, 13 people", "ESTIMATE"),
            ("Subway line", "x = 333 m, P1 to P6/7", "inferred"), ("", "3 m wide, stairs 2 to 2.5 m", "ESTIMATE"),
            ("P2/3 subway escalator", "faces the stairs, runs up", "video"),
            ("Street doors", "position", "OpenStreetMap"), ("", "width", "ESTIMATE")]
    t(x, y, "How sure we are", 18, font_weight=700); y += 26
    for a, b, c in rows:
        t(x, y, a, 14, font_weight=600); t(x + 165, y, b, 14); t(x + 335, y, c, 14, fill="#b03020" if c in ("ESTIMATE", "inferred") else "#555")
        line(x, y + 7, x + 420, y + 7, "#ddd", 1); y += 25
    y += 24; t(x, y, "Worth checking on site", 18, font_weight=700); y += 26
    for s in ("Whether any bridge escalator runs down.", "",
              "Which way the subway stairs climb on P1, P4/5", "and P6/7, how wide the subway is, and whether", "it has its own way in from the street", "(none found).", "",
              "Which way each lift's doors face.", "", "No separate platform 9 is mapped. The station's", "count of nine matches 1A plus 1 to 8."):
        t(x, y, s, 14); y += 20
    end = top + 180 * k + 40
    t(40, end, T.SOURCES, 13, fill="#555")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1780 {end + 24:.0f}" font-family="system-ui,Segoe UI,Helvetica,Arial,sans-serif">'
           '<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>'
           f'<rect width="1780" height="{end + 24:.0f}" fill="#fff"/>' + "\n".join(out) + "</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    return path
