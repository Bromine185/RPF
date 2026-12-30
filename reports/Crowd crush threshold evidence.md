# Defining a computable crowd crush threshold

**The literature holds no single validated threshold for a crowd crush.** It holds bands. Crowds start moving in ways individuals cannot control at an average of about 4 people per square metre (p/m²), flow collapses above about 6 p/m² measured locally, and loads that can stop breathing become plausible at about 8 p/m² and above. No study we found fits the chance of injury against density across many events. **Our recommended working rule is to label a crush state when local density is at least 6 p/m² over a connected patch of at least 3 m², while the flow past that patch is at most half its normal capacity, and both last at least 30 seconds.** It becomes severe at 8 p/m² for 60 seconds. Stairs need a separate fall-risk label from an average of 3 p/m², because falls can kill at densities well below compression. The 5-minute warning should come from neither label. It should come from people arriving faster than they leave, using *time to critical density = area × (4 − current density) ÷ (inflow − outflow)*. The two density numbers rest on measurements. The patch size, the persistence times and the "half of capacity" test are our engineering choices, and the literature barely supports them. The rule identifies a state in which a crush can happen. It does not predict deaths, and it would have fired at events where nobody was reported crushed.

## The rule: one crush label, one stair label, one warning

> ## ⚠️ PROVISIONAL: these thresholds are not fitted to Indian conditions
>
> **They will change as we get more measurements.** See "What to calibrate, and what nobody knows" for what to measure first.

**Terms.** *Local density* is a smoothed head count around a point, with nearby people weighted more. *Zone average density* is heads divided by floor area. *Specific flow* is people crossing a line per metre of its width, in p/min/m; 1 person per metre per second is 60 p/min/m. *Gross flow* adds both directions. *Net flow* is inflow minus outflow. A *zone* is a full-width slice of bridge, landing or stair of about 10 m². A *patch* is a connected group of people who all exceed a density limit.

### (a) Crush-state label

| Level | Meaning | Condition | Must last |
|---|---|---|---|
| 0 | Normal | Zone average below 2 p/m² | – |
| 1 | Congested: more people no longer means more throughput | Zone average 2 to 4 p/m² | 30 s |
| 2 | Critical: individual control starts to fail | Zone average ≥ 4 p/m² | 30 s |
| **3** | **Crush state (the positive label)** | **Local density ≥ 6 p/m² over a connected patch ≥ 3 m² (about 18 people), AND breakdown** | **30 s** |
| 4 | Severe: loads that can stop breathing are plausible | As level 3, with local density ≥ 8 p/m² | 60 s |

*Breakdown* means gross specific flow through the full-width line at the patch, averaged over 60 s, is at most **0.5 × the reference capacity** of that section. Use the highest satisfied level. Date the onset to the start of the qualifying period, not to the moment it is confirmed. End level 3 once patch density stays below 5 p/m² for 30 s, so the label does not flicker.

### (b) Stair fall-risk label, reported separately

| Level | Condition (stairs and stair heads only) | Must last |
|---|---|---|
| F1 elevated | Zone average ≥ 3 p/m² | 10 s |
| F2 high | Zone average ≥ 4 p/m²; or ≥ 3 p/m² with an opposing stream of at least 10% of the flow; or ≥ 3 p/m² with breakdown | 10 s |

Never merge this into the crush label. A stair can be at F2 while the crush label is still at level 1.

### (c) Upstream warning trigger

For each holding zone (stair head, landing, bridge deck) of walkable area A:

**t_c = A × (ρ_crit − ρ₀) ÷ (Q_in − Q_out)**, valid only when Q_in > Q_out

Here ρ₀ is the current zone average, ρ_crit = 4 p/m², and Q_in and Q_out are people per minute crossing the zone's boundaries. Raise **red when t_c ≤ 7 min** and **amber when t_c ≤ 17 min**, once inflow has exceeded outflow for 2 minutes. The extra 2 minutes pay for that confirmation, leaving 5 and 15 minutes of notice. If ρ₀ is already 4 or more, t_c is zero.

Outflow falls as density rises, so **t_c is an optimistic upper bound**. For the 15-minute horizon, replace the current Q_in with expected arrivals from trains, buses and platform changes, and cap Q_out at stair capacity.

**Using the labels for training.** The prediction target at time t is "does level 3 begin within the next 5 (or 15) minutes?" Exclude frames after onset, or the model earns credit for recognising a crush already under way. Report F1 and F2 onsets as a second target.

### Where every number comes from

| Number | Value | Status | Basis | Sweep |
|---|---|---|---|---|
| Congestion density | 2 p/m² | Measured, lab | Flow peaks near 2.1–2.2 p/m² in a [1.5 m ring corridor](https://arxiv.org/abs/1710.10263) | 1–3 |
| Critical average density | 4 p/m² | Measured change in motion, and guidance | [4.0 ± 0.5 at San Fermín](https://doi.org/10.1038/s41586-024-08514-6); [3–4 to be avoided](https://arxiv.org/abs/0810.4590) | 3–5 |
| Crush local density | 6 p/m² (R = 1 m) | Measured, one event | [Flow falls 3-fold or more above 6](https://arxiv.org/abs/physics/0701203) | 5–8 |
| Severe local density | 8 p/m² | Our choice, from indirect evidence | Force and disaster tables below | 7–10 |
| Breakdown ratio | 0.5 of capacity | **Our choice**, softer than the measured 3-fold fall | [Mina](https://arxiv.org/abs/physics/0701203), [ring corridor](https://arxiv.org/abs/1710.10263) | 0.33–0.7 |
| Reference capacity before calibration | 38 p/min/m stairs, 40 deck | Observed maximum in India (stairs); borrowed (deck) | [Indian station stairs](https://www.tots.upol.cz/pdfs/tot/2026/01/09.pdf); [Network Rail two-way](https://www.networkrail.co.uk/wp-content/uploads/2023/12/NR-GN-CIV-100-03-Station-Capacity-Planning-guidance.pdf) | 28–55 stairs, 21–60 deck |
| Minimum patch | 3 m² | **Our choice; almost no support** | Large enough not to be one tight cluster | 1–6 m² |
| Zone size | 10 m² | Our choice | Matches [counting cells used at the Kaaba](https://collective-dynamics.eu/index.php/cod/article/view/A13) | 5–20 m² |
| Persistence, levels 1–3 | 30 s | **Our choice; no direct support** | Longer than one ~18 s [crowd oscillation](https://doi.org/10.1038/s41586-024-08514-6) | 10–120 s |
| Persistence, level 4 | 60 s | **Our choice; no direct support** | Shorter than the reported minutes-to-an-hour survival times | 30–300 s |
| Flow averaging window | 60 s | Our choice | – | 30–120 s |
| Stair fall density | 3 and 4 p/m² | Expert judgement, not measured | [Akashi committee: 3–5](https://www.city.akashi.lg.jp/documents/1976/honpen4.pdf); [4–5 high risk of falls](https://arxiv.org/abs/1206.5856) | 2–5 |
| Opposing share | 10% | Our choice, within observed range | Worst capacity loss at [1–22% or at 50%](https://doi.org/10.1371/journal.pone.0208496), depending on study | 5–30% |
| Stair persistence | 10 s | **Our choice; no support** | Falls propagate faster than crushes build | 0–30 s |
| Excess-inflow confirmation | 2 min | Borrowed and adapted | Network Rail lets flow exceed its limit for [at most 2 of the peak 5 minutes](https://www.networkrail.co.uk/wp-content/uploads/2023/12/NR-GN-CIV-100-03-Station-Capacity-Planning-guidance.pdf) | 0–3 min |
| Warning horizons | 5 and 15 min | Project goals | 15 min is [asserted, not measured](https://doi.org/10.3390/s19020382), as the time needed to deploy staff | – |

Report results across the sweeps, not only at the centre values. If a model's ranking changes when persistence moves from 30 to 60 seconds, that ranking says little about real crushes.

## Computing each quantity from nodes and velocities

Work in metres on the ground plane, never in pixels. Each person is a node with position xᵢ and velocity vᵢ. Treat the stair as its horizontal footprint and keep that convention everywhere.

**Local density.** The [2007 Mina paper](https://arxiv.org/abs/physics/0701203) defines it as

**ρ(r) = Σⱼ (1/πR²) · exp(−‖rⱼ − r‖² / R²), with R = 1 m**

The exponent is −d²/R², not the usual −d²/2R², and the factor in front is 1/πR². Using the standard normal-distribution form changes the smoothing width and invalidates the 6 p/m² limit.

> # ⚠️ NOT FITTED TO INDIAN CONDITIONS
>
> **R = 1 m, the 6 p/m² limit and the other crush thresholds in this report are provisional starting values. None was fitted to crush data from India.** The 6 p/m² limit comes from one disaster, at Mina in 2006.
>
> **Expect to change them as we collect our own measurements.** R and the density limit belong together: if R changes, the 6 p/m² limit must be measured again.

Evaluate ρ on a fixed 0.25 m grid inside the walkable area. When evaluating at nodes instead, join people within 2.5 m (this captures 99.8% of the weight) and **include the person themselves**. In our synthetic packed crowds, that matched the grid value to within about 0.01 p/m², while leaving the person out read about 0.3 p/m² low.

**Boundary correction.** Near a wall, part of the kernel covers floor where nobody can stand, so raw density reads low. This matters far more on a narrow bridge than on the open site where 6 p/m² was measured. Divide ρ(r) by C(r), the share of the kernel that falls on walkable floor. For a straight section of width W, with y the distance from one wall, C = ½[erf(y/R) + erf((W − y)/R)].

| Clear width | Raw reading at centre | At 0.25 m from wall | At wall | Mean across width |
|---|---|---|---|---|
| 2.4 m | 91% of true | 64% | 50% | 77% |
| 3.0 m | 97% | 64% | 50% | 81% |
| 6.0 m | 100% | 64% | 50% | 91% |

*Our calculation for evenly spread people.* Uncorrected, a 2.4 m stair at a true 6 p/m² averages about 4.6. The correction also doubles the noise at the wall, so store raw and corrected values. Correct for camera-view edges the same way, or discard a 2 m margin there.

**Patch.** Keep nodes with corrected ρᵢ ≥ 6, join those within 1 m of each other, and take connected components. Patch area is Σ 1/ρᵢ over the component. The 1 m link is our choice. It decides only whether two dense spots count as one, and should not be read as physical contact.

**Flow and net flow.** Place a full-width line at each zone boundary. Over 60 s, count tracks that cross it in each direction, counting a track only when it ends on the far side. Gross specific flow is (forward + backward) ÷ (width × time). Q_in and Q_out are the counts into and out of the zone over all its boundaries. Where tracks break, use the flux (1/L) Σ vᵢ·n over nodes in a band of length L around the line, with n the unit vector across it. Then check the books: the change in head count should equal inflow minus outflow. Flag the interval if they differ by more than about 10% (our choice).

**Crowd pressure.** This is density multiplied by the variance of velocity, in units of 1/s². It measures agitation, not force. First smooth the velocities, V(r) = Σ wⱼvⱼ / Σ wⱼ, using the same kernel weights. The paper's local form is P(r) = ρ(r) · Var(V). Its published time series, the one carrying the 0.02 line, instead uses [the average density of the central area times the spatial variance of V](https://arxiv.org/abs/physics/0701203). These are different calculations, so state which one you use.

**On this bridge, plain spatial variance is misleading.** Two orderly opposing lanes at ±0.5 m/s on a 6 m deck, at only 2 p/m², give P ≈ 0.37 /s² in our synthetic check. That is 18 times the "turbulence" threshold in a perfectly healthy flow. Instead, take the variance over time of V at each fixed grid point across at least 20 s, which gave about 0.001 /s² for the same lanes. Alternatively, compute the variance within each direction of travel. Neither matches the published calculation, so 0.02 does not carry over. Record pressure as a **"turbulent" flag beside the label, never as a condition for it**, and sweep the cut-off from 0.01 to 0.3 /s².

### What must not be done

| Do not | Why |
|---|---|
| Compute pressure from raw per-person velocity | With 5 cm position jitter over 0.5 s at 6 p/m², noise alone gives 0.24 /s², twelve times the threshold; the smoothed field gives 0.006 *(our calculation)* |
| Apply 0.02 /s² across cameras or kernels | Its authors say it [depends on R and perhaps crowd type and must be calibrated](https://arxiv.org/abs/0810.4590) |
| Cite 0.04 /s² as a crush threshold | It is [attributed to the 2007 paper second-hand](https://arxiv.org/abs/1810.11131) but does not appear there |
| Compare a zone average with a local limit | Local peaks run at [about twice the average](https://arxiv.org/abs/physics/0701203) |
| Apply Mina's 0.8 p/(m·s) flow limit here | It equals 48 p/min/m; [Indian footbridges peaked at 21–48](https://doi.org/10.2478/ttj-2019-0029) on ordinary days, so the bridge would look "broken" almost all the time |
| Treat low flow alone as breakdown | An empty bridge also has low flow; the density gate is essential |
| Use net flow to test breakdown | Balanced opposing streams have zero net flow while moving well |
| Infer flow from nodes appearing or vanishing | Hidden heads and identity switches then look like arrivals and departures |
| Use connected-cluster size as the threshold | In a toy model, at 6 p/m², finding only 85% of heads cut the largest cluster from 94% of people to 22% *(our calculation)* |
| Label from degraded detections | Label from true simulated positions, then degrade only the model's inputs |

**Missed heads delay alarms.** Measured density is roughly the detection rate times true density. At 85% detection, a measured 6 p/m² is a true 7.1; at 70% it is 8.6. A modern head detector reached [85% recall on station platforms and entrances](https://arxiv.org/abs/2411.18164). In live use, divide by measured recall for the site.

## The evidence: bands of danger, not a line

**Evidence tags in all tables.** **M** measured on real people. **X** expert judgement or guidance. **R** reconstructed after the event. **Sim** simulated. **2nd** second-hand: we read it in another source, not the original. **G** read by eye from a published graph. **Calc** our arithmetic.

### Density

| Density (p/m²) | What happens | Averaging | Type | Source |
|---|---|---|---|---|
| ~2.1–2.2 | Flow peaks, then declines | Whole corridor | M, G | [Jin 2017](https://arxiv.org/abs/1710.10263) |
| below 2–3 | Normal, low-risk operation | Not stated | X | [Helbing & Mukerji 2012](https://arxiv.org/abs/1206.5856) |
| 3–4 | Should not be exceeded in large crowds | Average | X | [Johansson 2008](https://arxiv.org/abs/0810.4590) |
| 3–5 | Domino-style fall becomes possible | Judgement | X | [Akashi report](https://www.city.akashi.lg.jp/documents/1976/honpen4.pdf) |
| ~3.6 | Involuntary contact begins | Not stated | X | [Fruin](https://gkstill.com/Support/crowd-flow/fruin/Fruin3.html) |
| **4.0 ± 0.5** | **Crowd begins swaying collectively, ~18 s period** | ~1.5 m windows, averaged | **M** | [Gu 2025](https://doi.org/10.1038/s41586-024-08514-6) |
| 4–5 | Congestion builds fast; high risk of stumbling | Not stated | X, 2nd | [Helbing & Mukerji 2012](https://arxiv.org/abs/1206.5856) |
| 4 / 5 | Working limits: moving queue / static standing | Not stated | X | [Still](https://gkstill.com/Support/crowd-density/CrowdDensity-1.html) |
| 4.7 | UK standing-terrace limit | Whole area | X, 2nd | [via Still](https://gkstill.com/Support/crowd-density/CrowdDensity-1.html) |
| **above 6** | **Local flow falls 3-fold or more** | Local, R = 1 m | **M** | [Helbing 2007](https://arxiv.org/abs/physics/0701203) |
| ~6, then ~8 | Over-congested, then switching between stopped and moving | Whole corridor | M | [Jin 2018](https://doi.org/10.1016/j.physa.2018.04.030) (abstract) |
| ~7 | Stop-and-go waves; individual control partly lost | Local, wider kernel (R ≈ 1.4 m) | M | [Helbing companion paper](https://arxiv.org/abs/0708.3339) |
| ~7 | "Almost a fluid mass"; people moved 3 m or more | Not stated | X | [Fruin 1993](https://gkstill.com/Support/crowd-flow/fruin/Fruin2.html) |
| 8 ± 1 | Same swaying seen before deaths at the Love Parade | Assisted head count | M, from video | [Gu 2025](https://doi.org/10.1038/s41586-024-08514-6) |
| at least 10 | Compressive crowd collapse becomes possible | Judgement | X | [Akashi report](https://www.city.akashi.lg.jp/documents/1976/honpen4.pdf) |
| above 10 | Local peak at Mina 2006; average rarely above 6 | Local, R = 1 m | M | [Helbing 2007](https://arxiv.org/abs/physics/0701203) |

Much of the apparent disagreement comes from averaging. A 4 p/m² average and an 8 p/m² local peak can describe the same crowd. The rest is real: reviews put the density at which movement stops anywhere [from 3.8 to 10 p/m²](https://arxiv.org/abs/0810.1945).

**Body size is unresolved for India.** In single-file tests, Indian participants kept [0.22 m of minimum spacing against 0.36 m for Germans](https://arxiv.org/abs/0903.0149), which suggests tighter packing. A later comparison called such differences ["weak"](https://arxiv.org/abs/1111.5708). Indian crowds might therefore reach each stage at a higher headcount. That is untested, and it must not be used to relax the limits.

### Crowd pressure and turbulence

| Quantity | Value | Type | Caveat | Source |
|---|---|---|---|---|
| Flow when stop-and-go waves began | below 0.8 p/(m·s), ~11:53 | M | One site, one-way; depends on R | [Helbing 2007](https://arxiv.org/abs/physics/0701203) |
| Pressure at onset of turbulence | 0.02 /s², 12:19 | M | One 45-minute video of one disaster | [Helbing 2007](https://arxiv.org/abs/physics/0701203) |
| Same site, 2005, no accident | "Did not reach so high values" | M | The only negative control; no number given | [Helbing 2007](https://arxiv.org/abs/physics/0701203) |
| Turbulence line in a later model | 0.02 /s² | Sim | Copied from the 2007 paper, not independent | [Yu & Johansson 2007](https://arxiv.org/abs/0708.3282) |
| San Fermín, just before opening | ~0.24–0.36 /s² | Calc from G | Different smoothing; includes instrument noise | [Gu 2025](https://doi.org/10.1038/s41586-024-08514-6) |
| "Crowd danger" attention level | 75 /m³ | X | Authors call it speculation | [Feliciani & Nishinari](https://collective-dynamics.eu/index.php/cod/article/view/A45) |

At 6 p/m², a pressure of 0.02 /s² means a velocity spread of just 0.058 m/s, which is close to camera noise. The physics is also disputed: the San Fermín authors re-examined Love Parade footage and concluded that such motion is [periodic, not turbulent](https://doi.org/10.1038/s41586-024-08514-6).

### Force and duration

| Force on torso | Duration | Outcome | Type | Source |
|---|---|---|---|---|
| 175–247 N | Not stated | Comfortable against a barrier | M, 2nd | Smith & Lim, [via Li 2018](https://www.mdpi.com/2071-1050/10/2/385) |
| 276–356 N | 1 s | Pain tolerance limit | M, 2nd | Evans & Hayden, [via Cornes 2017](https://arxiv.org/abs/1701.07358) |
| 294 N | Fatigue critical at ~14 min | Breathing failure projected within ~1 h | M, then extrapolated | [Motomura 2019](https://doi.org/10.1272/jnms.JNMS.2019_86-607), 14 healthy women |
| 392 N | Fatigue critical at ~2 min | Failure projected ~45 min later | M, then extrapolated | [Motomura 2019](https://doi.org/10.1272/jnms.JNMS.2019_86-607) |
| 623 N (to ~800 N) | Short | Tolerable limit, men; lower for women | M, 2nd | Hopkins, [via Still](https://gkstill.com/CV/Modelling/Pressure.html) |
| 885–1,004 N on back | Brief | Breathing capacity down to 70% | M | [Michalewicz 2007](https://doi.org/10.1111/j.1556-4029.2006.00296.x), fit adults |
| 1,112 N | 4–6 min | Death | R from one case, 2nd | Hopkins, [via Still](https://gkstill.com/CV/Modelling/CrowdCollapse.html) |
| 2,550 ± 250 N | Short, static | Rib cage fails, adult man | Sim | [Kroll 2017](https://doi.org/10.1177/0025802417695711) (abstract) |
| 6,227 N | ~15 s | Death | R from one case, 2nd | Hopkins, [via Still](https://gkstill.com/CV/Modelling/CrowdCollapse.html) |

Force cannot be seen on CCTV, so it only informs the severe level. Torso force reportedly rose [from 78 to 506 N as crowding increased](https://doi.org/10.1016/j.heliyon.2024.e39755) (M, 2nd). Assuming a body footprint of 0.095 m², our conversion puts about 300–400 N near 8–8.5 p/m². That is the load projected to exhaust breathing in small women within an hour. Another experiment found only [about 31 N near 8 p/m²](https://www.mdpi.com/2071-1050/10/2/385), using small patch sensors.

**Time to death is contested.** The Hillsborough Panel rejected the claim of one rapid pattern. It found [28 victims without circulatory obstruction, for whom asphyxia may have taken much longer](https://assets.publishing.service.gov.uk/media/5a7c9e4840f0b65b3de0a0ff/0581.pdf). Our 60 seconds therefore marks a dangerous state, not a survival limit.

### Capacity on the level and on stairs

| Source | Level (p/min/m) | Stairs (p/min/m) | Type |
|---|---|---|---|
| [Review of published curves](https://arxiv.org/abs/0810.1945) | 72–108, at 1.75–7 p/m² | – | M, reviewed |
| [Zhang 2012](https://arxiv.org/abs/1107.5246), lab | ~120 one-way, ~90 two-way | – | M |
| [Mina 2006](https://arxiv.org/abs/physics/0701203) | ~108, at 4–5 p/m² local | – | M, G |
| Fruin 1971, [via Pattanaik](https://www.tots.upol.cz/pdfs/tot/2026/01/09.pdf) | – | 62 up, 67 down | M, 2nd |
| Weidmann 1993, [via Pattanaik](https://www.tots.upol.cz/pdfs/tot/2026/01/09.pdf) | – | 51 up, 59 down | M, 2nd |
| Hong Kong metro 1997, [via Pattanaik](https://www.tots.upol.cz/pdfs/tot/2026/01/09.pdf) | – | 70 up, 80 down | M, 2nd |
| [Indian station footbridges](https://doi.org/10.2478/ttj-2019-0029) | 21–48, at 0.6–1.4 p/m² | – | M, ordinary days |
| [Four Indian station stairs](https://www.tots.upol.cz/pdfs/tot/2026/01/09.pdf) | – | 21–38, at 1.1–1.8 p/m² | M, ordinary days |
| [Network Rail design](https://www.networkrail.co.uk/wp-content/uploads/2023/12/NR-GN-CIV-100-03-Station-Capacity-Planning-guidance.pdf) | 50 one-way, 40 two-way | 35 one-way, 28 two-way | X |
| [India building code, metro egress](https://nmcnagpur.gov.in/assets/300/2025/03/mediafiles/NBC2016-Part-IV.pdf) | 82 | 55.5 | X, matches US values |
| [UK Green Guide egress](https://sgsa.org.uk/physical-factors/circulation/egress/) | 82 max | 66 max | X |

Indian observed maxima sit far below code values. They may reflect luggage and mixed flow, or simply too little demand on the days studied, so show results for both. India's national crowd guide [gives no numeric density or flow limit](https://sdma.goa.gov.in/sites/default/files/2022-05/managingcrowdsguide.pdf), and we found no Indian Railways flow rule for footbridges.

### Counterflow

| Study | Finding | Loss | Type |
|---|---|---|---|
| [Zhang 2012](https://arxiv.org/abs/1107.5246) | 2.0 falls to 1.5 p/(m·s); two-way flow stops growing at ~1 p/m² | 25% | M |
| Seven studies, [compiled 2018](https://doi.org/10.1371/journal.pone.0208496) | Worst case at 1–22% opposing in some, 50% in others | 6–37% | M, 2nd, Calc |
| [Kretz 2006](https://arxiv.org/abs/cond-mat/0609691), 1.98 m corridor | Two-way total *exceeded* one-way | None | M |
| [Ring corridor](https://arxiv.org/abs/1710.10263) | Lanes survived to 9 p/m²; took 28–77 s to form at 8–9 in most runs | ~10% at peak | M, G; cooperative volunteers |
| [Lane-failure case](https://doi.org/10.1371/journal.pone.0208496) | 2.2 falls to 0.75–0.80 p/(m·s) | 64–66% | Sim |
| [2.5 m stair, 84 up and 84 down](https://doi.org/10.1038/s41598-024-61007-4) | Clearance time rises sharply above 5 p/m²; keeping right helps | – | Sim |

Multiply one-way capacity by **0.75** for an undivided bridge (sweep 0.65–0.85; stress-test at 0.35–0.5). Never apply it to figures that are already two-way. No measured gridlock density exists for luggage-carrying crowds, and we found no measured counterflow loss on stairs.

## Disasters gave minutes or hours, depending on the signal

| Event | Density | Early sign → collapse | Lead | Late sign → collapse | Type |
|---|---|---|---|---|---|
| [Akashi footbridge 2001](https://www.city.akashi.lg.jp/documents/1976/honpen4.pdf) | 9–10 average, 13–15 peak | Stair outflow obstructed 18:30 → 20:45 | ~135 min | First police call, ~24 min | R |
| [Mina 2006](https://arxiv.org/abs/physics/0701203) | >10 local | Stop-and-go 11:53 → accident | >30 min | Turbulence, ~10 min | M |
| [Love Parade 2010](https://arxiv.org/abs/1206.5856) | [8 ± 1](https://doi.org/10.1038/s41586-024-08514-6) | First tense period 14:27 → ~16:45 | ~138 min | Turbulence, ~10 min | M, R |
| [Itaewon 2022](https://doi.org/10.1371/journal.pone.0306764) | 7.6 average, 9.95 peak | First crush-risk call 18:34 → [22:15](https://www.koreatimes.co.kr/www/nation/2023/09/113_343539.html) | ~221 min | Call reporting falls 20:09, ~126 min | Density Sim; calls documented |
| [Hillsborough 1989](https://opus.lib.uts.edu.au/bitstream/10453/19773/1/hillsborough%20incident%20tech%20aspects.pdf) | 7.5–8.1 rear rows; 10 at front *assumed* | [Pens filling 14:30–14:40](https://humanfactors101.com/wp-content/uploads/2025/07/Hillsborough-Taylor-Interim-Report-1989.pdf) → 14:55–15:04 | 15–34 min | Gate opened, 3–12 min | M from photographs |
| [Astroworld 2021](https://abc13.com/post/astroworld-timeline-what-happened-at-concert-crowd-crush/13441821/) | Not confirmed | First distress call 21:07 → 21:38 | ~31 min | People passed out, ~8 min | News |
| [New Delhi station 2025](https://thefederal.com/category/states/north/delhi/rpf-report-on-delhi-station-stampede-172364) | **None published** | Bridges jammed 20:15 → 20:48 | ~33 min | Announcement (disputed), ~3 min | News of official reports |
| [Elphinstone Road 2017](https://www.asianage.com/metros/mumbai/121017/23-lives-snuffed-out-in-7-minutes.html) | **None published** | Rush builds 10:09 → 10:17 | ~8 min | Load tips, ~0 | News |
| [Bethnal Green 1943](https://doi.org/10.1111/bjso.12666) | "Extremely dense" | Siren 20:17 → 20:27 | 10 min | ~0 | Inquiry, 2nd |
| [Nippori footbridge 1952](https://www.city.akashi.lg.jp/documents/1976/honpen3.pdf) | "Packed solid" | After 07:40 → ~07:45 | ~5 min | – | Inquiry review |

*Lead times are our arithmetic from reported clock times. "Collapse" is sometimes the first fall and sometimes the first casualty.*

**Turbulence leaves about 10 minutes and a falling load leaves none**, so motion signals cannot carry a 15-minute goal. Slow build-ups gave half an hour or more, but stair and footbridge surges gave only 5–10 minutes. For those, useful notice must come from trains, ticket sales and announcements. At New Delhi, unreserved sales between 18:00 and 20:00 were reported at [12,208 against a usual 9,600](https://thefederal.com/category/states/north/delhi/rpf-report-on-delhi-station-stampede-172364).

**Akashi is the closest match to this project, and it supports the inflow-outflow trigger.** The entrance never exceeded about [a third of its capacity](https://www.city.akashi.lg.jp/documents/1976/honpen4.pdf), while stair outflow fell from 120 to 30 people a minute. Applying our formula to the committee's reconstructed counts, using about 697 m² of deck and landing, the 18:30–19:00 net inflow of 40 a minute forecasts a 4 p/m² average at about 19:26. The reconstructed counts cross it at about 19:14. The warning would have come over an hour before the collapse. It was also 12 minutes too optimistic, because outflow kept falling. The committee judged that [stopping inflow by about 19:00](https://www.city.akashi.lg.jp/documents/1976/honpen4.pdf) would have prevented the disaster.

## High density without disaster limits what the rule can claim

| Setting | Density (p/m²) | Outcome | What our rule would say |
|---|---|---|---|
| [Kaaba, Hajj 2014–15](https://collective-dynamics.eu/index.php/cod/article/view/A13) (M) | ~8 average, 8–10 peak | No disorder reported; still moving above ~0.4 m/s | Level 2, **not** level 3: flow stayed high |
| [Kaaba, Hajj 2009](https://arxiv.org/abs/1407.2044) (M) | 7–8, locally 8–9 or more | Very slow, "turbulent"; authors call it dangerous | Level 2; level 3 if flow halved (unknown) |
| [San Fermín, 2022–24](https://doi.org/10.1038/s41586-024-08514-6) (M) | ~6 average, up to 9 local | Studied as a safe, repeatable crowd | **Level 3 or 4: false alarm** |
| [Ring corridor](https://arxiv.org/abs/1710.10263) (M) | Up to 9 | No injury statement seen | **Probably level 3 or 4: false alarm** |
| [Soldiers at a door](https://www.unav.edu/documents/14434042/23511993/2020_SafetyScience121_394+%281%29.pdf/) (M) | ~10 | No serious injury reported | Depends on clog duration |
| [Hillsborough, centre of pen](https://opus.lib.uts.edu.au/bitstream/10453/19770/1/interim%20report%20on%20crowd%20densities%20and%20pressures.pdf) (M) | ~8 | Looked unworried while others nearby were being crushed | Level 3 or 4, correctly for the pen |
| [Mumbai trains](https://www.indiaspend.com/mumbai-locals-worlds-busiest-urban-rail-system-is-also-its-deadliest-96093) (2nd) | 14–16 claimed | Routine | Not usable: no measurement method found |

**The Kaaba case is why density alone cannot be the label.** The crowd there was as dense as fatal crowds but kept moving, at more than [3.2 p/(m·s)](https://collective-dynamics.eu/index.php/cod/article/view/A13). That also contradicts the finding that flow must collapse above 6 p/m². The breakdown condition exists to separate these cases, and here it works.

**San Fermín is the case the rule fails.** It is a dense crowd swaying in place with no throughput, so it passes both the density and the breakdown tests. Pressure does not rescue the rule: our rough estimate there is 12 to 18 times the 0.02 /s² threshold, with no disaster. The estimate is crude, but it is the strongest sign that **0.02 /s² may not transfer**, and it is why pressure stays outside the label. We accept the false alarm for two reasons. A bridge is a route, not a gathering place, so a stationary crowd at 6 p/m² there is abnormal and needs action. The Love Parade also showed the same swaying motion with the opposite outcome.

Two biases remain. "No disaster" usually means no report was found, not that injuries were checked. And because researchers study disasters, nobody knows how often these conditions pass harmlessly, so **no false-alarm rate can be calculated from the literature**.

Operators already act below our label. Seoul's district tiers are [3, 4 and 5 p/m²](https://mediahub.seoul.go.kr/archives/2009402). That fits our design, in which action starts at the warning and level 3 confirms that prevention has failed.

## Worked example: a 2.4 m stair (illustrative)

*Assumed inputs, not site data. We ran the arithmetic in code.* An undivided two-way stair 2.4 m wide drains a 40 m² holding zone on the deck. The zone starts at 1 p/m², and 120 people a minute arrive. Reaching 4 p/m² takes 40 × (4 − 1) = **120 extra people**.

| Stair capacity assumed | Outflow (per min) | Net inflow (per min) | Time to 4 p/m² |
|---|---|---|---|
| Network Rail two-way design, 28 p/min/m | 67.2 | 52.8 | **2.3 min** |
| Indian observed maximum, 38 | 91.2 | 28.8 | **4.2 min** |
| India code 55.5 × 0.75 for counterflow | 99.9 | 20.1 | **6.0 min** |

All three are below 7 minutes, so red fires in every case. Only the last starts with more than 5 minutes in hand, and the 2-minute confirmation would use up that margin. In the middle case, if 200 people a minute leave a train, net inflow becomes 108.8 and the time falls to **1.1 minutes**. For this zone, 5 minutes of notice requires net inflow of at most 24 a minute, and 15 minutes requires at most 8. **A small landing cannot give 5 minutes from its own camera once a train unloads.** The trigger has to see the train coming.

The forecast is also sensitive to counting error, because net flow is a small difference between two large numbers. At Mina, automated 10-minute counts had [a 12% standard deviation](https://arxiv.org/abs/0810.4590) against manual ones. Applied to both flows in the middle case, that gives an error of about 18 a minute on a net of 28.8, or 63%. Report t_c as a range.

For the label, suppose 20 people then occupy a 3.2 m² patch at the stair head, a corrected local density of about 6.2 p/m². The reference capacity is 38 p/min/m, so breakdown means 19 or less, or about 46 people a minute over 2.4 m. If the 60-second average flow stays at 40 a minute for 30 seconds, the frame is level 3. If it stays at 80, it is not level 3, whatever the density.

## What to calibrate, and what nobody knows

**Calibrate from the project's own CCTV, in this order.** First measure true walkable widths and areas, camera scale, and head-detection recall at several crowding levels against manual counts. A 5% length error becomes a 10% density error. Next measure the highest sustained two-way flow on each stair and deck section, to replace the 38 and 40 p/min/m placeholders. Then measure passengers released per train and per bus, their arrival profile at each stair, and the share using the bridge. Finally, record pressure and swaying on calm, busy days to find the noise floor, and log how often each level fires without incident. That log would give the project a false-alarm rate, which the literature lacks.

| Unknown | Consequence |
|---|---|
| **No density or flow measurement from any Indian station crush was found** | The rule cannot be validated on the target setting |
| **No stair-specific density threshold or fall-probability curve was found** | F1 and F2 rest on expert judgement |
| **No measured effect of heat on the threshold** | Heat cut [fainting tolerance by about 80% in seven volunteers](https://doi.org/10.1113/jphysiol.2008.165118), so treat it as a possible trigger, not a lower density limit |
| **No Indian train alighting rates were found** | The biggest gap in the inflow forecast; use scenarios until measured |
| No support for persistence times or patch sizes | Sweep them and report the spread |
| No high-density flow curve (above 3 p/m²) from an Indian station | Simulated behaviour there is extrapolation |
| No field-tested 5–15 minute density forecast for a station bridge or stair | The project goal is plausible but unproven |

## Conclusion

The useful shift is from asking "how dense is too dense?" to asking "is this section still draining?" Density says how much harm is possible. Throughput separates a packed crowd that is coping from one that is not. The imbalance between arrivals and departures is the only one of the three that can give the required notice. For the synthetic data, this means a generator must reproduce falling outflow at high density and bursts of arrivals. A generator that only produces crowded frames will teach a model to recognise a crush, not to foresee one.

Treat the label as version one of a definition, and publish R, the averaging areas, the time windows and the boundary correction with every result. The most valuable next evidence is modest: a few weeks of ordinary peak-hour footage from the bridge, showing how high density and how low flow go on days when nothing happens.
