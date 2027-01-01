"""Tiruchchirappalli (Trichy) Junction as measured data. No logic lives here.

Metres. x runs along the platforms (about north-east), y runs from the main
entrance side towards the Kallukuzhi side. Sources:

  osm       traced in OpenStreetMap (about 1 m)
  imagery   read off Esri aerial imagery at 0.43 m per pixel (about 1 m)
  report    given in a news report
  video     described from passengers' videos of the station (not watched by us)
  estimate  NOT measured: a sensible guess that needs a site visit

The imagery sits about 1.7 m towards the main entrance from OpenStreetMap, so
1.7 m is added to every y read off it. Roofs hide what is underneath.
"""
SOURCES = ("Platforms, tracks, gates and station building (c) OpenStreetMap contributors, ODbL. "
           "Bridge, stairs and lift towers measured on Esri World Imagery.")

# Turning layout metres back into latitude and longitude.
REF_LAT, REF_LON, AXIS_DEG = 10.7945, 78.6855, 33.3068
X_SHIFT, Y_SHIFT = 360.0, 10.0      # x = along + X_SHIFT, y = Y_SHIFT - across
LENGTH, WIDTH = 955.0, 216.0

# ---- platforms (osm): stretches of (x0, x1, y0, y1), so tapers and curves become small steps ----
PLATFORMS = {
    "P1": [(4, 135, 46.0, 51.9), (135, 266, 44.2, 51.4), (266, 397, 42.3, 50.9), (397, 528, 40.5, 50.3),
           (528, 709, 38.8, 49.1), (709, 775, 38.7, 47.8), (775, 808, 41.4, 47.3), (808, 850, 46.1, 49.5)],
    "P2/3": [(19, 66, 65.8, 70.2), (66, 116, 65.5, 72.1), (116, 179, 65.1, 73.9), (179, 529, 64.5, 74.8),
             (529, 681, 63.4, 73.0), (681, 725, 62.7, 71.5)],
    "P4/5": [(89, 125, 83.0, 88.6), (125, 141, 83.7, 92.3), (141, 159, 84.1, 96.0), (159, 219, 86.2, 98.4),
             (219, 540, 88.6, 98.1), (540, 595, 87.6, 97.0), (595, 706, 86.9, 95.9), (706, 751, 87.2, 94.8),
             (751, 805, 89.8, 94.8)],
    "P6/7": [(220, 244, 111.7, 119.6), (244, 552, 111.7, 122.0), (552, 685, 109.9, 121.5),
             (685, 746, 108.8, 119.9), (746, 811, 108.4, 119.2)],
    "P8": [(327, 369, 150.3, 180.8), (369, 421, 150.0, 165.8), (421, 478, 149.6, 164.7), (478, 648, 149.2, 158.7),
           (648, 736, 149.2, 157.6), (736, 766, 151.6, 159.8), (766, 788, 154.2, 163.6), (788, 807, 157.6, 167.4),
           (807, 824, 161.2, 171.2), (824, 840, 165.0, 174.8), (840, 853, 168.4, 178.4), (853, 865, 171.8, 182.2),
           (865, 878, 175.4, 186.1), (878, 891, 179.5, 190.2), (891, 902, 183.5, 194.0), (902, 912, 187.0, 198.0),
           (912, 922, 190.8, 202.0), (922, 932, 194.8, 206.0), (932, 942, 199.1, 210.4), (942, 950, 203.4, 214.3)],
}
# Trains stop at: face, platform, edge, from x, to x. 1A is the dead-end track behind P1 (osm), which
# is how the station counts nine platforms. No separate platform 9 is mapped.
FACES = [("1", "P1", "bottom", 0, 955), ("1A", "P1", "top", 510, 775),
         ("2", "P2/3", "top", 0, 955), ("3", "P2/3", "bottom", 0, 955),
         ("4", "P4/5", "top", 0, 955), ("5", "P4/5", "bottom", 0, 955),
         ("6", "P6/7", "top", 0, 955), ("7", "P6/7", "bottom", 0, 955), ("8", "P8", "top", 0, 955)]

# ---- footbridge ----
BRIDGE = (434.7, 438.7)             # x of the deck. 4 m wide (report, 2016 plan); its roof is 6.0 m (imagery)
BRIDGE_Y = (3.8, 159.8)             # imagery: 156 m; the report says 150 m
BRIDGE_HEIGHT = 6.0                 # above the platforms (report)
# Centre lines (imagery): the stair roofs sit in the middle of the P2/3 to P6/7 canopies, so the
# platform is open on both sides of everything standing on it.
STAIR_Y = {"P1": 44.4, "P2/3": 69.4, "P4/5": 93.3, "P6/7": 116.7, "P8": 156.6}
# Along each platform come the escalator, then the lift, then the stairs (video, P1 and P4/5), which
# matches the roofs: escalator and lift west of the deck, stairs east. Six escalator roofs and six
# lift towers match the published six and six. Escalators run up: seen in video at P1, planned so at
# both ends of the bridge (report, 2019), an estimate elsewhere.
EAST_FOOT, EAST_WIDTH = 454.4, 4.5  # imagery; width is an estimate (roof about 6.7 m)
ESCALATOR = (407.0, 423.5)          # x of foot and head (imagery)
ESCALATOR_WIDTH = 0.8               # estimate for a single-file escalator (video)
ESCALATOR_SHIFT = -0.8              # estimate: its centre line from STAIR_Y
LANDING_Y = (-3.0, 0.0)             # estimate: landing edges from STAIR_Y; the lift stands beside it
CASING = 0.3                        # estimate: thickness of the sides of stairs, escalators and lifts

# ---- lifts: name, cabin (x0, y0, x1, y1), ground door, bridge door ----
# Towers are from imagery, cabins and door sides are estimates. The P1 to P6/7 towers stand between the
# escalator head and the deck, the main entrance one west of the deck, the P8 one at the end of the deck.
LIFTS = [("Main", (432.7, 3.8, 434.7, 5.8), (433.2, 3.8, 434.2, 3.8), (434.7, 4.3, 434.7, 5.3))]
LIFTS += [(p, (428.0, y, 430.0, y + 2), (428.5, y + 2, 429.5, y + 2), (428.5, y, 429.5, y))
          for p, y in STAIR_Y.items() if p != "P8"]
LIFTS += [("P8", (435.7, 159.8, 437.7, 161.8), (436.2, 161.8, 437.2, 161.8), (436.2, 159.8, 437.2, 159.8))]

# ---- subway: P1 to P6/7 only ----
# News reports name it but give no plan. Its line is inferred from structures through the P2/3, P4/5 and
# P6/7 roofs, all at x = 333 and level with the main hall. P8 (2023) is bare concrete there, and the
# subway was built when the station had seven platforms. No report or imagery shows stairs from it to
# the street, so people reach it from P1.
SUBWAY = (331.5, 334.5)             # x of the passage; 3 m is an estimate ("narrow" in a report)
# Where it comes up: y of the centre line, clear width, and side of the passage (1 = east, -1 = west).
# P1: beside the building wall, two to three people wide (video). P2/3: stairs and escalator face each
# other across the passage, the stairs on the right (video; taken as walking from P1). The rest are estimates.
SUBWAY_STAIRS = {"P1": (43.5, 2.0, 1), "P2/3": (69.6, 2.5, -1), "P4/5": (93.3, 2.5, -1), "P6/7": (116.8, 2.5, -1)}
SUBWAY_ESCALATORS = {"P2/3": (69.6, 1)}   # up, single file (video); opened 2016 (report)
SUBWAY_RUN = 10.5                   # m from foot to head, along the platform (estimate: about 5 m deep)

# ---- entrances ----
MAIN_FOOT = 456.0                   # x where both main flights reach the ground (imagery)
MAIN_ESCALATOR_Y, MAIN_STAIRS_Y = 7.8, 15.5
HALL = [("Bridge entrance hall", (429.0, 0.0, 465.0, 3.8)), ("Bridge entrance foyer", (456.0, 3.8, 465.0, 20.0))]
# Street doors: name, exit, place, x of the door centre, width, edge. Gates are osm, widths are estimates.
STREET_DOORS = [
    ("Gate 1, main hall", "Main entrance", "P1", 328.0, 6.0, "top"),
    ("Gate 2", "Main entrance", "P1", 375.0, 4.0, "top"),
    ("Gate 3, bridge entrance", "Main entrance", "Bridge entrance hall", 450.0, 6.0, "top"),
    ("Second entry", "Second entry", "P8", 391.0, 6.0, "bottom"),
]

# ---- drawn for orientation only (osm; the second entry building from imagery) ----
BUILDINGS = [
    [(424, 29), (386, 28), (386, 19), (366, 19), (366, 29), (346, 29), (345, 25), (341, 25), (341, 14), (314, 14),
     (314, 25), (309, 25), (309, 29), (218, 29), (218, 33), (196, 33), (195, 44), (454, 40), (455, 20), (439, 20),
     (439, 29), (430, 29)],
    [(380, 168), (403, 168), (403, 190), (380, 190)],
]
TRACKS = [
    [(955, 49.7), (915, 50.2), (846, 40.8), (761, 30.8), (662, 30.3), (586, 31.6), (549, 35.7), (508, 35.9)],
    [(3, 54.7), (613, 51.6), (755, 48.9), (815, 49.6)], [(13, 59.2), (702, 54.8), (740, 55.5), (951, 52.5)],
    [(35, 65.3), (80, 64.9), (326, 62.3), (809, 60.7), (955, 57.8)],
    [(4, 69.8), (47, 73.3), (250, 77.1), (649, 74.2), (796, 74.8), (863, 82.7), (911, 99.7), (951, 123.1)],
    [(3, 74.8), (48, 79.9), (195, 83.0), (242, 87.0), (328, 87.5), (638, 82.9), (796, 81.4), (880, 94.5), (952, 129.6)],
    [(4, 80.1), (95, 93.1), (172, 102.5), (329, 102.3), (793, 98.9), (861, 107.4), (914, 126.4), (955, 148.4)],
    [(95, 93.1), (163, 106.5), (211, 110.7), (736, 107.8), (829, 109.5), (900, 124.9), (954, 153.2)],
    [(163, 106.5), (244, 124.3), (294, 125.4), (749, 122.1), (819, 122.4), (901, 137.6), (954, 160.6)],
    [(179, 120.8), (301, 131.6), (786, 128.3), (853, 133.3), (906, 145.7), (952, 165.3)],
    [(276, 137.5), (782, 134.7), (863, 142.2), (930, 162.2)],
    [(203, 126.8), (258, 136.4), (350, 142.7), (781, 141.1), (864, 148.2), (930, 168.2)],
    [(24, 89.0), (80, 96.3), (240, 137.1), (312, 147.7), (717, 145.8), (776, 150.1), (844, 163.8), (952, 203.2)],
]
