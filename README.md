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

**Graphics card:** with an NVIDIA card and a CUDA build of PyTorch, `run`, `sweep` and `dataset` simulate on the card. No CUDA toolkit is needed. `--cpu` turns this off, and `./crowd check --gpu` tests the card's version. The same seed gives the same arrivals on both but different random jitter, so single runs differ; compare many.

**Saved runs** go to `data/`, one file each. To read a graph:

```python
from crowdsim.graph import load
nodes, edge_index, edge_attr = load("data/two-trains.npz", 60)   # the graph at 60 s
```

**Trichy station** (`--layout trichy`): Tiruchchirappalli Junction on three levels, drawn to scale in `design/Trichy station geometry.svg`.

- **Platforms** 1 to 8 and 1A, with their real outlines. The station's count of nine platforms matches 1A plus 1 to 8.
- **One footbridge** over every platform, with stairs on one side, a single-file escalator on the other, and six lifts. Platforms are open on both sides of all of these, and underneath the bridge.
- **One subway** joining platforms 1 to 6/7, with an escalator up to platform 2/3 opposite the stairs. On platform 1 its stairs run along the building wall. It does not reach platform 8, which was added in 2023. We found no record of a way into it from the street.
- **Three street entrances** on the main side and one at Kallukuzhi. People take the quickest way for them, allowing for the queues and crowds they can see on their own platform, the bridge or the subway. Half of the groups prefer escalators and 5% need a lift (both guesses).
- Platforms, tracks and gates come from OpenStreetMap; the bridge, stairs and lift towers were measured on aerial imagery. **Widths under roofs and everything inside the subway are estimates.** Measure them on site and correct `crowdsim/trichy.py`, which gives the source of each number.
- Passenger numbers are guesses. "Left" settings are people leaving trains, "right" settings are people coming in from the street.
- **Heavy crowds still jam.** On stairs, in the passages beside them, on the footbridge and in the subway people keep left, and each direction takes a share of the width that matches its size. Real people do so less strictly. Keeping left round the head of the platform 1 subway stairs, where most people turn back towards Gate 1, cut the number standing still after 8 minutes by a third in `rush` and by half in `one-train` (6 runs each). The heaviest `random` runs still jam there, in the subway and on the bridge. `one-train` is a single train of about 1,000 people; `two-trains` still sends a train a minute at each end.
- **Crush labels** need a dense patch (6 people/m² over 3 m²) where people are also stuck: in the area around it they get through at half the normal rate or less. In 8-minute runs, 0 of 8 `rush`, 5 of 12 `random` and 0 of 6 `one-train` runs reach a crush. That "half" is our choice and matters: a third gives 2 of the 12 `random` runs, 70% gives 9. No real crush at the station has been measured to check it against.
- Crossing the station takes several minutes, so use `--minutes 5` or more. On a laptop RTX 4050 with 8 processors labelling, 32 four-minute `rush` runs took 21 seconds, about 20 times faster than six processors alone.

**Code**, in `crowdsim/`: `config.py` (every adjustable number), `geometry.py` (simple layouts), `trichy.py` (station measurements), `station.py` (station routes), `release.py` (holding zones and groups), `sim.py` (movement), `gpu.py`, `gpu.cu` and `gpu_rules.cu` (the same movement on a graphics card), `gpu_station.py` and `gpu_station.cu` (the station on it), `graph.py`, `labels.py` (the crush rule), `validate.py`.

## Forecaster

`crowdssl/` learns to forecast the crowd up to 60 s ahead from unlabelled runs. Early proof of concept: the published results are for head counts only. It can now also be trained to warn of a crush, but that has **no results yet**. See `design/SSL architecture.md`, sections 6a and 6b. The crush rule is **provisional and not fitted to Indian conditions**. Also needs PyTorch.

```
./crowd dataset --runs 3000                            the runs it learns from
python -m crowdssl.suite                               train and score every variant; can be stopped and resumed
python -m crowdssl.train --help                        one variant
python -m crowdssl.report                              tables, once every variant is scored
python -m unittest crowdssl.test_crowdssl              tests
```

**For Trichy station**, two models have their own version: the JEPA, and the physics-guided world model, which moves people between 2 m squares on all three levels. They forecast head counts and crush starts up to 8 minutes ahead. The JEPA also comes ten times larger (`--size 10m`). See `design/SSL architecture.md`, section 6c.

```
python -m crowdssl.station_train --runs data/<folder>            train and compare them; can be stopped and resumed
python -m crowdssl.station_train --runs data/<folder> --trial    time a few steps and save nothing
python -m crowdssl.station_train --runs data/<folder> --stages ssl tune sup    the JEPA, and its network on labels alone; the world model can be added later
python -m crowdssl.station_train --runs data/<folder> --size 10m    10 million trainable values instead of 1 million; slower, saved in a folder of its own
python -m crowdssl.station_train --runs data/<folder> --val-runs 40 --test-runs 60    quicker, rougher scores; --no-score only trains
python -m unittest crowdssl.test_station                         tests
```

Background: `design/Graph generator design.md` and `reports/Crowd crush threshold evidence.md`.
