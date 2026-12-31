"""Tiruchchirappalli (Trichy) Junction as measured data. No logic lives here.

Metres. x runs along the platforms (about north-east), y runs from the main
entrance side towards the Kallukuzhi side. Every part is a rectangle
(x0, y0, x1, y1) seen from above. Sources:

  osm       platform outline traced in OpenStreetMap, squared off (about 1 m)
  imagery   read off Esri aerial imagery at 0.43 m per pixel (about 1 m)
  estimate  NOT measured: a sensible guess that needs a site visit

Positions along x and y are real. Roofs hide what is underneath, so every
walkable WIDTH on the bridge and stairs is an estimate.
"""
SOURCES = ("Platform outlines (c) OpenStreetMap contributors, ODbL. "
           "Bridge and stairs measured on Esri World Imagery.")

# Turning layout metres back into latitude and longitude.
REF_LAT, REF_LON, AXIS_DEG = 10.7945, 78.6855, 33.3068
X_SHIFT, Y_SHIFT = 360.0, 10.0      # x = along + X_SHIFT, y = Y_SHIFT - across
LENGTH, WIDTH = 860.0, 176.0

BRIDGE = (434.2, 439.2)             # x of the deck. Roof is 6.0 m; 5.0 m clear is an estimate
BRIDGE_Y = (3.8, 159.8)
WEST = (403.3, 426.7, 434.2)        # x of stair foot, stair head, deck edge (lift landing between)
EAST = (439.2, 454.4)               # x of deck edge, stair foot
WEST_WIDTH, EAST_WIDTH = 4.0, 5.5   # estimates; roofs are about 7.5 m and 6.7 m wide
EXIT_WIDTH = 6.0                    # estimate, street doors at ground level

# name, faces, y of both platform edges, x of both ends, y of the stair centre line
PLATFORMS = [
    ("P1",   ("1", None), 38.0, 51.0,  56.0, 800.0, 42.5),
    ("P2/3", ("2", "3"),  64.7, 75.5,  20.0, 725.0, 68.6),
    ("P4/5", ("4", "5"),  88.5, 98.3, 170.0, 800.0, 92.1),
    ("P6/7", ("6", "7"), 111.5, 122.2, 222.0, 808.0, 115.9),
    ("P8",   ("8", None), 149.5, 164.4, 328.0, 740.0, 156.6),
]

# Main-entrance flights: name, y of the centre line, clear width. Both run EAST of the deck.
MAIN_FLIGHTS = [("Main escalator side", 7.8, 4.0), ("Main stairs", 15.5, 5.5)]
MAIN_FOOT = 456.0

# Street doors on platforms: name, exit, platform, side of the bridge, x of the door centre, edge.
STREET_DOORS = [
    ("Main hall door", "Main entrance", "P1", "west", 328.0, "top"),
    ("East side door", "Main entrance", "P1", "east", 470.0, "top"),
    ("Second entry door", "Second entry", "P8", "west", 388.0, "bottom"),
]

SOURCE = {"platform": "osm", "deck": "imagery", "stair": "imagery", "landing": "imagery", "door": "estimate"}
