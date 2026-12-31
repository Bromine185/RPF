# Crowd graph generator

Simulates crowds in a corridor and turns every second into a labelled graph.

> **⚠️ PROVISIONAL: the crush thresholds are not fitted to Indian conditions.** They will change as real measurements arrive.

> **⚠️ KNOWN PROBLEM:** strong two-way crowds lock up completely at a narrow gap, which looks unrealistic. Do not use the gap layout's crush labels for training yet.

Needs Python 3 with numpy and scipy.

```
./crowd view                       open the visual viewer
./crowd run --preset two-trains    simulate one scenario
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

**Code**, in `crowdsim/`: `config.py` (every adjustable number), `geometry.py` (layouts), `release.py` (holding zones and groups), `sim.py` (movement), `graph.py`, `labels.py` (the crush rule), `validate.py`.

## Forecaster

`crowdssl/` learns to forecast the crowd up to 60 s ahead from unlabelled runs. Early proof of concept: it predicts head counts, **not crushes**. Results and limits are in `design/SSL architecture.md`, section 6a. Also needs PyTorch.

```
./crowd sweep --runs 64 --minutes 4                    the runs it learns from
python -m crowdssl.train --split test --name ssl-all-s0      train and score
python -m crowdssl.train --help                        other variants
python -m crowdssl.report                              tables, once every variant is scored
python -m unittest crowdssl.test_crowdssl              tests
```

Background: `design/Graph generator design.md` and `reports/Crowd crush threshold evidence.md`.
