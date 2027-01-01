# Graph generator design

Version 5, 31 December 2026. A working document: parts are marked **Agreed**, **Proposed**, **Open** or **Later**.

> ## ⚠️ PROVISIONAL: not fitted to Indian conditions
>
> The thresholds and ranges here are starting values. They will change as we get real measurements.

## 1. The idea (Agreed)

**We search over scenarios, not over graphs.** We choose a few settings, run the crowd forward in discrete steps, and let the graphs come out as a result:

> settings → crowd simulation → sequence of graphs → crush label

- **Start extremely simple and build up.** Version one is a plain corridor.
- **No realistic graphs until there is real data.**
- **Labels come from the rule** in `reports/Crowd crush threshold evidence.md`, with its warnings.
- **We work backwards from the crush rule.** Settings are sampled widely, and the rule shows which runs turned dangerous. Dangerous coincidences do not need to be engineered.

## 2. The corridor (Agreed)

| Item | Value |
|---|---|
| Length | 100 m |
| Width | 12 m |
| Floor area | 1,200 m² |
| Ends | Both fully open, no bottleneck |
| Sides | Walls |

Stairs, narrowings and obstacles come later.

**Design rule (Agreed): geometry is a swappable module.** Walls, openings and zones are data that the simulator reads. Adding a layout must not require changes to the movement rules, the graph builder or the labeller.

**Trichy station (added 31 December 2026, rebuilt 1 January 2027).** A second kind of layout: rectangles joined by openings, on three levels (subway, platforms, footbridge). Each person carries a goal and takes the quickest way there, allowing for the queues and crowds they can see on their own platform, the bridge or the subway. People only push, see and link to others on a level they share, so saved station runs also record each person's levels. Stairs slow people down (0.61 m/s up, 0.67 m/s down), people keep left on them, in the passages beside them, on the footbridge and in the subway when others come the other way, escalators carry them up in single file at a fixed speed (about 50 people a minute), and lifts take up to 13 people on a 60-second round trip. Positions are real; widths and passenger demand are guesses, listed on `Trichy station geometry.svg` and in `crowdsim/trichy.py`. The corridor and gap layouts are unaffected. **Breakdown in the station** is measured over an area, not at a line: the net distance people moved in the area around the dense patch, over its size and the time. In a straight passage this equals the flow through a line. The line missed people turning corners (the foot of the subway stairs), counted people on other levels, and divided by the full width of open platforms.

## 3. Holding zones (Agreed)

A hidden zone sits behind each end, with the same dimensions as the corridor. Nothing is simulated inside. Its only job is to release groups of people into the corridor.

Each zone releases groups in two ways at once:

- **Trickle:** groups arrive at random times.
- **Burst:** many groups are released in a short window, like a train or bus unloading.

The two ends are set independently. Bursts may overlap by chance.

Settings per end: trickle rate, how often bursts happen, groups per burst, and burst duration. All are **hyperparameters (Agreed)**. Their starting values are guesses.

## 4. Groups (Agreed)

| Item | Decision |
|---|---|
| Size | Whole numbers from 1 to 14. Poisson, shifted to start at 1 and capped at 14: size = 1 + Poisson(m). m is a hyperparameter, starting at 1 |
| Shape | Blob, line or snake |
| Speed | One speed per group, with a small spread among members |
| Under crowding | Groups can stretch and squeeze |

**Proposed:** each member feels a soft pull towards the group's shape. The strength of that pull is a setting.

**Walking speed.** Speeds are drawn from a published distribution, not one we make up. The Mina paper has no free-walking distribution, so the stand-in is Weidmann: mean 1.34 m/s, [confirmed second-hand](https://arxiv.org/pdf/physics/0506170). The spread of 0.25 m/s is **not confirmed**; one source reports 0.37 m/s across studies. Both are hyperparameters.

## 5. Movement (Agreed: social force model)

Each person is pushed and pulled by:

1. a pull towards the far end, at their own preferred speed
2. a push away from nearby people and walls
3. a contact force once bodies touch
4. the pull towards their group

This was chosen because congestion and falling outflow can emerge from it, so we do not have to script them. **We must test that it really does this** before trusting any labels.

**What testing changed.** The published settings failed the checks in section 7: people still walked at 1.33 m/s at 7 people/m². These changes, chosen only to match published evidence, fixed this and a later two-way lock-up:

| Change | Why |
|---|---|
| People slow down when someone is close ahead (0.5 s gap) | Speed now falls as density rises |
| People sidestep others closing in from ahead | Opposing streams can form lanes |
| Weaker personal-space push (200 N, was 2,000 N) | Waiting crowds can pack as tightly as in experiments |
| Only people going your way count as "close ahead" | Two-way crowds no longer lock up |
| Turning shoulders to pass oncoming people | Opposing streams can squeeze through a gap |

**A limit to remember:** the first rule makes each person slow down in a crowd, so falling flow is partly built into individual behaviour. It is not scripted for the crowd as a whole.

Bodies are circles about 0.35 m across, matching the 0.095 m² footprint assumed in the threshold report. With the usual 0.5 to 0.7 m circles, 6 people/m² would be impossible.

## 6. The graph (Agreed unless marked)

One graph per saved time step.

**Each person is a node with:**

| Feature | Note |
|---|---|
| Position | Along and across the corridor |
| Velocity | Both directions |
| Group size | A real camera would have to infer this from tracking, so it will be noisy |
| Direction of travel | Proposed: record which end they are heading for. "With or against the flow" has no clear meaning when the two streams are equal |

**Hidden from the model, kept in the simulator:** body size, preferred speed and forces.

**Left out for now:** height. It can be added later as one more column.

**Edges** link people within a set distance, starting at 1 m.

**Two separate radius settings:**

| Setting | Start | Used for |
|---|---|---|
| Edge radius | 1 m | Building the graph. Free to tune |
| Density radius | 1 m | Labels only. Changing it means re-deriving the 6 people/m² limit |

**Open:** whether edges carry distance and relative velocity. Recommended, because relative velocity shows opposing streams directly.

## 7. Validation (Agreed: required before any label is trusted)

There is no real data yet, so the simulator is tested against published results:

1. **Basics:** a lone walker keeps their preferred speed, and nobody passes through walls or people.
2. **Speed against density:** speed falls as density rises, roughly along Weidmann's curve.
3. **Lanes:** two opposing streams sort themselves into lanes.
4. **Narrow gap:** throughput is close to published experiments.
5. **Dense regime:** flow falls once local density passes about 6 people/m², as at Mina, without being scripted.

Passing shows agreement with published experiments, not with Indian stations. Only our own footage can show that.

### Results so far (31 December 2026)

All eight checks in `./crowd check` pass, and give the same verdicts at half the time step.

**The two-way lock-up is fixed.** People face to face each counted the other as "someone ahead" and waited for them for ever. Now only people going the same way count as ahead, and people turn their shoulders to squeeze past (75% of body width, a guess at chest depth). Before, almost nobody got through a 3 m gap; now the longest pause is about 3 s.

In the Trichy station layout, "the same way" is judged by the direction each person is walking. The saved direction only says whether they came off a train or in from the street. Using it there made two groups of train passengers jam on the stairs. Walking the same way means within 60 degrees (`same_way`, a guess). With 90 degrees, people crossing at the head of the stairs waited for each other for good: with 60 people a minute wanting to go each way on the 2 m platform 1 subway stairs, those going down fell to 2 a minute. Now they stay at about 20, and both directions together carry 30 to 38 people per minute per metre when the two sides are equal, against 21 to 38 seen on Indian station stairs.

First sweep of 12 random three-minute scenarios per layout, before and after. The old seeds were not recorded, so compare totals, not single runs:

| Highest level | Open corridor, before | Now | 3 m gap, before | Now |
|---|---|---|---|---|
| Normal | 6 | 7 | 0 | 0 |
| Congested | 3 | 3 | 0 | 6 |
| Critical | 3 | 2 | 6 | 6 |
| Crush state | 0 | 0 | 6 | 0 |

### Crushes appear in longer runs

An earlier version of this section said that no run reaches the crush state. That was wrong: it rested on three-minute sweeps and only 8 longer runs. In the first 126 six-minute training runs, 38 (30%) reach crush or severe, all at gaps. The crush rule was not changed.

**They are not the old lock-up.** Checked on the first 40 crush runs:

| Check | Result |
|---|---|
| Fewest people crossing in any 30 s after the crush starts | 15 |
| Typical flow through the gap | 0.76 people/s/m, against 1.00 in the minute before |
| Smaller direction's share of the crossings | 22 to 50% |

> ### ⚠️ STILL UNVERIFIED
>
> - **Two-way flow through a gap** is 39 to 47% below one-way flow. Corridor experiments lose 6 to 37%, and ours loses 17 to 27% there. We found no experiment for a gap between two waiting crowds. If the model is too slow here, it makes crushes too easily.
> - **No crush clears before its run ends**, so the data says nothing about recovery.
> - **How often crushes happen means nothing.** The scenario ranges are guesses.

### Training set

`./crowd dataset` makes many six-minute runs with random settings: about 1 in 5 on the open corridor, the rest with a gap of 1.2 to 8 m. Whole runs are split into train, validation and test. Gaps of 4 to 5 m are never trained on, to test widths the model has not seen. Labels can be recomputed from the saved positions if the rule changes.

## 8. Things to watch

- **The plain corridor may rarely produce a crush.** With open ends nothing holds people back, so the likeliest danger is two opposing streams jamming. If few runs reach the crush label, that is a useful baseline, not a failure. It would mean we need the first bottleneck.
- **12 m is wide.** The Akashi footbridge deck was 6 m. A narrower corridor would jam more easily.
- **A 1 m edge does not see the whole density calculation.** People within 1 m carry only about 63% of the weight in the density formula, so the model would need to pass information across more than one link.
- **What happens when the entrance is full?** Proposed: groups wait in the holding zone, and we count how many are waiting.

## 9. Later

- **Safe, savable and lost positions.** A position is lost when a crush follows even if entry is stopped after tau minutes, tau being the time staff need to act. The moment a position goes from savable to lost is the point of no return. To find it, run each scenario twice: once untouched, and once with entry stopped after tau minutes. Tau is unknown; the research found no measured value.
- **Two-stage search.** A fast stage that only counts people per zone, then individual people only near the boundary between safe and lost.
- **More knobs:** stair width, blockages, two-way capacity loss, people already on the bridge.
- **Heat.** No measured effect on the crush threshold was found, so any range would be invented.
- **Camera errors:** missed people and jittery positions, added after labelling.

## 10. Still to decide

1. Whether edges carry distance and relative velocity (recommended)
2. Time between saved graphs (starting at 1 second)
