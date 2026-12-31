# Crowd graph generator

Simulates crowds in a corridor and turns every second into a labelled graph.

> **⚠️ PROVISIONAL: the crush thresholds are not fitted to Indian conditions.** They will change as real measurements arrive.

> **⚠️ KNOWN PROBLEM:** strong two-way crowds lock up completely at a narrow gap, which looks unrealistic. Do not use the gap layout's crush labels for training yet.

Needs Python 3 with numpy, scipy and numba. The forecasting models in `crowdssl` also need torch and xgboost; `python -m crowdssl.benchmark --help` shows how to run them.

```
./crowd view                       open the visual viewer
./crowd run --preset two-trains    simulate one scenario
./crowd run --layout trichy        simulate Trichy station
./crowd map                        draw the Trichy station geometry
./crowd sweep --runs 20            simulate many random scenarios
./crowd list                       show saved runs
./crowd show two-trains            see when a run became dangerous
./crowd check                      test the simulator against published results
```

`./crowd run --help` lists every setting.

**Saved runs** go to `data/`, one file each. To read a graph:

```python
from crowdsim.graph import load
nodes, edge_index, edge_attr = load("data/two-trains.npz", 60)   # the graph at 60 s
```

**Trichy station** (`--layout trichy`): platforms, stairs and footbridge of Tiruchchirappalli Junction, drawn in `design/Trichy station geometry.svg`.

- Platform outlines come from OpenStreetMap; the bridge and stairs were measured on aerial imagery.
- **Every walkable width on the bridge, stairs and doors is an estimate.** Measure them on site and correct `crowdsim/trichy.py`.
- Passenger numbers and routes are guesses. "Left" settings are people leaving trains, "right" settings are people coming in from the street.
- **The bridge jams.** In an 8-minute rush run, 615 of 1,950 people were standing still on the bridge at the end; in a busier one-train run, 1,610 of 6,352, with an unrealistic peak of 15.9 people/m². This looks like the lock-up problem above. **Do not use crush labels from this layout for training yet.**
- Crossing the station takes several minutes, so use `--minutes 5` or more. Heavy 8-minute runs took 3 to 7 minutes or longer.

**Code**, in `crowdsim/`: `config.py` (every adjustable number), `geometry.py` (simple layouts), `trichy.py` (station measurements), `station.py` (station routes), `release.py` (holding zones and groups), `sim.py` (movement), `graph.py`, `labels.py` (the crush rule), `validate.py`.

Background: `design/Graph generator design.md` and `reports/Crowd crush threshold evidence.md`.
