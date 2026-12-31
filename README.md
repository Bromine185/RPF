# Crowd graph generator

Simulates crowds in a corridor and turns every second into a labelled graph.

> **⚠️ PROVISIONAL: the crush thresholds are not fitted to Indian conditions.** They will change as real measurements arrive.

> **⚠️ UNVERIFIED:** two-way flow through a gap may be too slow, which would make crushes too common. See the design doc, section 7.

Needs Python 3 with numpy and scipy. A C compiler (`cc`) makes simulations faster. The forecasting models in `crowdssl` also need torch and xgboost; `python -m crowdssl.first_round.benchmark --help` shows how to run them.

```
./crowd view                       open the visual viewer
./crowd run --preset two-trains    simulate one scenario
./crowd run --layout trichy        simulate Trichy station
./crowd map                        draw the Trichy station geometry
./crowd sweep --runs 20            simulate many random scenarios
./crowd dataset --runs 3000        make a large training set; run again to resume
./crowd list                       show saved runs
./crowd show two-trains            see when a run became dangerous
./crowd check                      test the simulator against published results
```

`./crowd run --help` lists every setting.

**Graphics card:** with an NVIDIA card and a CUDA build of PyTorch, `run`, `sweep` and `dataset` simulate on the card. No CUDA toolkit is needed. `--cpu` turns this off, and `./crowd check --gpu` tests the card's version. Trichy station always uses the CPU. The same seed gives the same arrivals on both but different random jitter, so single runs differ; compare many.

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

**Code**, in `crowdsim/`: `config.py` (every adjustable number), `geometry.py` (simple layouts), `trichy.py` (station measurements), `station.py` (station routes), `release.py` (holding zones and groups), `sim.py` (movement), `gpu.py` and `gpu.cu` (the same movement on a graphics card), `graph.py`, `labels.py` (the crush rule), `validate.py`.

## Forecaster

`crowdssl/` learns to forecast the crowd up to 60 s ahead from unlabelled runs. Early proof of concept: the published results are for head counts only. It can now also be trained to warn of a crush, but that has **no results yet**. See `design/SSL architecture.md`, sections 6a and 6b. The crush rule is **provisional and not fitted to Indian conditions**. Also needs PyTorch.

```
./crowd dataset --runs 3000                            the runs it learns from
python -m crowdssl.suite                               train and score every variant; can be stopped and resumed
python -m crowdssl.train --help                        one variant
python -m crowdssl.report                              tables, once every variant is scored
python -m unittest crowdssl.test_crowdssl              tests
```

Background: `design/Graph generator design.md` and `reports/Crowd crush threshold evidence.md`.
