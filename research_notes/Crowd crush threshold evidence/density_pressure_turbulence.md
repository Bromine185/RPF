# Empirical crowd-physics thresholds: density, crowd pressure, turbulence, stop-and-go waves, collective oscillations

Verification tags:
- **[P]** = read in the full text or figure of the primary paper. For arXiv versions, the journal DOI is also given; the typeset journal text was not separately compared.
- **[P-abs]** = only the paper's abstract page was read.
- **[S]** = secondary source only, so UNVERIFIED.
- **[Fig]** = read by eye off a published figure, approximate.
- **[Calc]** = my own arithmetic, not a published number.

## Master evidence table: what thresholds have been published?

### Takeaway
No single validated "crush threshold" exists. Published onsets fall into bands: about 4/m² area-average (collective oscillations), about 6-7/m² local (flow collapse, stop-and-go, loss of individual control), and about 8/m² or more (hyper-congested or turbulent-like motion). The one dynamical threshold, crowd pressure 0.02 s⁻², comes from one 45-minute video of one disaster, and its authors say it depends on the smoothing radius R and must be recalibrated.

### Cited Findings

**A. Onset values measured on real crowds or in experiments**

| # | State / event | Value | Density type and measurement | Setting | Source |
|---|---|---|---|---|---|
| 1 | Flow collapse (local flow falls by a factor of 3 or more) | > 6 /m² | LOCAL; Gaussian kernel exp(-r²/R²)/(πR²), R = 1 m; 8 fps, 25 px/m; 20×14 m evaluated area | Jamarat Bridge entrance, Mina, 12 Jan 2006, 11:45-12:30 | [Helbing, Johansson & Al-Abideen 2007, PRE 75, 046109](https://arxiv.org/abs/physics/0701203) ([DOI](https://doi.org/10.1103/PhysRevE.75.046109)) [P] |
| 2 | Stop-and-go waves begin (~11:53) | Outflow < 0.8 persons/(m·s) | Average flow from the recorded area. The paper gives a FLOW criterion, not a density one | same | [same](https://arxiv.org/abs/physics/0701203) [P] |
| 3 | Stop-and-go waves begin | "maximum density" ≈ 7 /m²; wave period 45 s, lasting ~20 min | Local kernel (β/π)exp(-βr²), β = 0.5, equivalent to R = √2 ≈ 1.41 m [Calc] | same event, companion paper | [Helbing, Johansson & Al-Abideen 2007, "Crowd turbulence: the physics of crowd disasters"](https://arxiv.org/abs/0708.3339) [P] |
| 4 | Crowd turbulence begins (12:19) | "Pressure" P > 0.02 s⁻² | P(t) = ρ(t)·Var(V): spatially averaged density of the central area × spatial variance of the smoothed velocity field. R for this curve is not stated in the caption | same | [Helbing 2007, Fig. 3c](https://arxiv.org/abs/physics/0701203) [P] |
| 5 | Accident begins | P at its peak, ≈ 0.045 s⁻² [Fig]; about 10 min after row 4 | as row 4 | same | [same](https://arxiv.org/abs/physics/0701203) [P] |
| 6 | Second flow maximum (possible forward/backward shock waves) | ≈ 9 /m² | LOCAL, R = 1 m | same | [same](https://arxiv.org/abs/physics/0701203) [P] |
| 7 | Collective motion, individual control partly lost | ≥ 7 /m² | LOCAL, β = 0.5 | same | [Helbing 2007 companion](https://arxiv.org/abs/0708.3339) [P] |
| 8 | Spontaneous chiral collective oscillations | ρ* = 4.0 ± 0.5 /m² | SPATIAL AVERAGE of head counts in ~1.5×1.5 m windows. Velocity by PIV (~1.5 m window, ~0.5 s step); spectra in 3-min windows | San Fermín Chupinazo, Pamplona. Velocity: 2019, 2022-24. Density: 2022-24 | [Gu et al. 2025, Nature 638](https://doi.org/10.1038/s41586-024-08514-6) ([text used](https://fisherp.mit.edu/wp-content/uploads/2025/02/s41586-024-08514-61-copy.pdf)) [P] |
| 9 | Oscillation frequency | ω₀ = 0.35 ± 0.05 rad/s (period ~18 s) in the dense state; scales as 1/L with confinement length | PIV spectra | same | [same](https://fisherp.mit.edu/wp-content/uploads/2025/02/s41586-024-08514-61-copy.pdf) [P] |
| 10 | Same oscillations before a disaster | 8 ± 1 /m² | Manual or assisted head count over a field of view scaled by shoulder width; no perspective correction | Love Parade, Duisburg 2010, public video | [same](https://fisherp.mit.edu/wp-content/uploads/2025/02/s41586-024-08514-61-copy.pdf) [P] |
| 11 | Congested to over-congested | ≈ 6 /m² | GLOBAL (people / track area) | Ring corridor 1.5 m wide, up to 278 participants | [Jin et al. 2018, Physica A 506](https://ideas.repec.org/a/eee/phsmap/v506y2018icp237-247.html) ([DOI](https://doi.org/10.1016/j.physa.2018.04.030)) [P-abs]; the [2017 preprint](https://arxiv.org/abs/1710.10263) Fig. 3 shows ~5.4 [Fig] |
| 12 | Over-congested to hyper-congested (flow switches between stopped and moving; "similar to crowd turbulence") | ≈ 8 /m² (~7.7 in preprint Fig. 3 [Fig]); tested to 9 /m² | GLOBAL | same | [Jin 2018](https://ideas.repec.org/a/eee/phsmap/v506y2018icp237-247.html) [P-abs]; [Jin 2017](https://arxiv.org/abs/1710.10263) [P] |
| 13 | Capacity peak (free to congested) | ≈ 2.2 /m² [Fig] | GLOBAL | same | [Jin 2017](https://arxiv.org/abs/1710.10263) [P] |
| 14 | Single-file stopped/moving switching | ≈ 3 persons per METRE (a line density, not per m²); stop-and-go waves travel at 0.4-0.5 m/s | GLOBAL line density | Single-file ring, 203 participants | [Jin et al. 2019, Physica A 531](https://ideas.repec.org/a/eee/phsmap/v531y2019ics0378437119309744.html) [P-abs] |
| 15 | "Almost a fluid mass", shock waves, people displaced 3 m or more | ≈ 7 /m² | Expert observation; measurement method not given | Various events | Fruin 1993, as quoted in [Helbing 2007](https://arxiv.org/abs/physics/0701203) [S] |

**B. Values from simulation (not independent evidence)**

| # | State | Value | Notes | Source |
|---|---|---|---|---|
| 16 | Turbulence | 0.02 s⁻² | TAKEN FROM Helbing 2007 and drawn on the simulation plot, not independently derived. Uses the same kernel; R not given. Stop-and-go example at average 4.3 /m²; turbulent example at average 9.0 /m² | [Yu & Johansson 2007, PRE 76, 046105](https://arxiv.org/abs/0708.3282) ([DOI](https://doi.org/10.1103/PhysRevE.76.046105)) [P] |
| 17 | Stop-and-go | OCCUPANCY 0.40-0.65 (fraction of floor covered by bodies) | Criterion is a significant velocity correlation at 2 m and 3 s lag; wave speed ~0.6 m/s | [Moussaïd, Helbing & Theraulaz 2011, PNAS](https://arxiv.org/abs/1105.2152) ([DOI](https://doi.org/10.1073/pnas.1016507108)) [P] |
| 18 | Turbulence | Shown at occupancy 0.98 | Bottleneck simulation. Reports body compression separately from crowd pressure. No s⁻² cutoff found in the main text | [same](https://arxiv.org/abs/1105.2152) [P] |
| 19 | Itaewon crush, 2022 | Average 7.57, maximum 9.95 /m²; "crowd pressure" average 1,063, maximum 1,961 N/m | Hydrodynamic SIMULATION. Here crowd pressure is a mechanical line force in N/m and cannot be compared with s⁻². Alley passed 7 /m² early in the run while still described as "manageable" | [Liang et al. 2024, PLOS ONE](https://doi.org/10.1371/journal.pone.0306764) [P] |

**C. Recommended or cautionary limits (judgement, not measured onsets)**

| # | Limit | Value | Source |
|---|---|---|---|
| 20 | Do not exceed on AVERAGE | 4 /m², because local maxima are about 2× the average | [Johansson et al. 2008, Adv. Complex Syst. 11](https://arxiv.org/abs/0810.4590) ([DOI](https://doi.org/10.1142/S0219525908001854)) [P] |
| 21 | Avoid in large crowds | > 3-4 /m² | [same](https://arxiv.org/abs/0810.4590) [P] |
| 22 | Normal operation, low risk | < 2-3 /m²; flow ≤ 82 persons/(m·min) | [Helbing & Mukerji 2012, EPJ Data Sci.](https://arxiv.org/abs/1206.5856) ([DOI](https://doi.org/10.1140/epjds7)) [P]. The figures summarise an expert report commissioned on the Love Parade |
| 23 | Congestion builds quickly, high risk of falls | > 4-5 /m² | [same](https://arxiv.org/abs/1206.5856) [P] |
| 24 | "Extreme", must be avoided in practice | > 8 /m² | [Lyon Festival of Lights study 2024](https://arxiv.org/abs/2410.05288) [P]. A passing statement, not a result |
| 25 | Crowd Danger attention level | > 75 m⁻³ | [Feliciani & Nishinari 2020, Collective Dynamics 5](https://collective-dynamics.eu/index.php/cod/article/view/A45) [P]. Authors call it speculation and say they could not derive a characteristic value |

### Inferences
- Rows 8 and 1-7 are not in conflict. One is an area average and the others are local maxima. Using the authors' own "local maximum ≈ 2× average" rule, 4 /m² average corresponds to about 8 /m² local peaks [Calc]. Gu et al. report local peaks up to 9 /m² at an average near 6 /m².
- Oscillation onset (row 8) is a change of dynamical state, not an injury threshold.
- Any model threshold must state four things: density definition, averaging area or R, time window, and whether it is a maximum or a mean.

### Gaps
- No study found that fits a probability of injury against density or crowd pressure across many events, with both disaster and non-disaster cases.
- Fruin 1993 was not opened directly.

## What did Helbing, Johansson & Al-Abideen 2007 actually report?

### Takeaway
The 0.02 s⁻² figure is genuine: turbulence began when "pressure" (density × velocity variance) exceeded 0.02/s². It is an observation from one event, not a fitted or cross-validated limit. The curve sat close to 0.02 for several minutes before the transition, so the margin was thin.

### Cited Findings
- Data: a 27.7×22.5 m field of view, analysed over the central 20×14 m; 8 frames/s; 25 px/m; more than 30 million position-velocity pairs; detection accuracy about 95%. — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Definition: P = ρ·Var(V). Units are m⁻² × m²/s² = s⁻². The authors call it a "gas-kinetic" quantity, distinct from mechanical pressure; they consider a monotonic relation between the two only "likely". — [Johansson 2008, footnote b](https://arxiv.org/abs/0810.4590) [P]
- The paper uses more than one version of the variance: temporal variance at a point (Fig. 2c map), spatial variance across the area at one time (Fig. 3c, which carries the 0.02 line), and a general local form (Eq. 9). — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Local density exceeded 10 /m² at R = 1 m. The average rarely exceeded 6 /m². Rule of thumb: maximum local density ≈ 2× average. — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Average speed never reached zero, even at ~10 /m² local. — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Sequence: stop-and-go ~11:53, turbulence 12:19, accident about 10 min after turbulence onset and more than 30 min after flow fell below 0.8 /(m·s). — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Timing differs slightly in the companion paper: first warning signs 12:16, accident 12:28. — [companion paper](https://arxiv.org/abs/0708.3339) [P]
- The critical values "depend on the choice of R". — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- The 2008 follow-up repeats this, adds that thresholds may depend on the kind of crowd, says they "need to be properly calibrated", and prefers accelerated video viewing to an automated alarm. — [Johansson 2008](https://arxiv.org/abs/0810.4590) [P]
- Only negative case offered: at the same site in 2005 the pressure "did not reach so high values" and no accident occurred. No number is given. — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Fig. 3c: pressure rises to roughly 0.02 by about 12:08 and stays near that line until about 12:18, then climbs to about 0.045 around 12:25. — [Helbing 2007, Fig. 3c](https://arxiv.org/abs/physics/0701203) [Fig]

### Inferences
- At ρ = 6 /m², P = 0.02 s⁻² means a velocity standard deviation of only √(0.02/6) ≈ 0.058 m/s [Calc]. Head-detection noise, body sway and frame rate can easily produce this, so the threshold is only meaningful after the same smoothing.
- Because the 0.02 line was touched for ~10 min before turbulence, a hard alarm at 0.02 would have been ambiguous even in the source event.
- "Stop-and-go starts at density X" should not be attributed to the PRE paper. It gives a flow criterion; the ~7 /m² figure is from the companion paper.

### Gaps
- R for the Fig. 3c curve is not stated in the caption. R = 1 m is given for Fig. 1 and R = √(10/ρ) for the velocity-increment analysis (Fig. 3d).
- The supplementary video and data were not examined.

## What do later works say (extensions, re-analysis, criticism)?

### Takeaway
No independent replication of 0.02 s⁻² was found. Later work either reuses it, replaces the metric, or disputes the "turbulence" picture. The strongest challenge is Gu et al. 2025, who argue that crowd quakes are periodic rather than turbulent.

### Cited Findings
- **Gu et al. 2025** re-analysed Love Parade video and state that crowd quakes "are not turbulent but periodic". Velocity fluctuations stay low until ρ* ≈ 4 /m², about 30 min before the festival opening, then rise linearly with activity bursts. — [Gu 2025](https://fisherp.mit.edu/wp-content/uploads/2025/02/s41586-024-08514-61-copy.pdf) [P]
- Their PIV velocity error per box is 0.1 m/s (2019, 2022) and 0.05 m/s (2023, 2024). — [Gu 2025](https://fisherp.mit.edu/wp-content/uploads/2025/02/s41586-024-08514-61-copy.pdf) [P]
- **Ma et al. 2013** analysed Love Parade video and conclude that crowd pressure is a good indicator of crowd disasters. Only an abstract summary was seen; no numeric threshold obtained. — [J. Stat. Mech. P02028](https://doi.org/10.1088/1742-5468/2013/02/P02028) [S]
- **Helbing & Mukerji 2012** date crowd turbulence at Duisburg from about 16:34 around the pole and 16:39 on the lower ramp, before people fell (~16:48). They give a qualitative escalation scale and no measured density or s⁻² value for the ramp in the text searched. — [Helbing & Mukerji 2012](https://arxiv.org/abs/1206.5856) [P]
- **Feliciani & Nishinari** define Congestion Level = (max − min vorticity in a region of interest) / mean speed, and Crowd Danger = Congestion Level × density. Parameters: 0.2 m mesh, 2.5 s sampling, circular region of 7 cells (1.4 m). — [Feliciani & Nishinari 2020](https://collective-dynamics.eu/index.php/cod/article/view/A45) [P]; original in [TR-C 2018](https://doi.org/10.1016/j.trc.2018.03.027) (not opened)
- Feliciani et al. 2020 remark that crowd pressure had not been tested across multiple scenarios. — [Sci. Rep. 10](https://doi.org/10.1038/s41598-020-72733-w) (full text via PubMed Central) [P]
- **Zanlungo et al.** propose a dimensionless Congestion Number, arguing the original Congestion Level lacked sound theoretical foundations. Search summary only for the 2023 paper; no danger threshold was found in the 2020 preprint text searched. — [TR-C 2023](https://doi.org/10.1016/j.trc.2023.104041) [S]; [2020 preprint](https://arxiv.org/abs/2004.01883) [P]
- **Bottinelli et al. 2016** use a simulation of a crowd pressing toward a point of interest, and identify soft spots and collective modes. No critical density in persons/m² was found. — [PRL 117, 228301](https://doi.org/10.1103/PhysRevLett.117.228301), [arXiv](https://arxiv.org/abs/1606.08835) [P]
- **Bottinelli & Silverberg 2018** apply mode analysis to Oasis concert footage and forecast a density wave about 1 s ahead. No density threshold was found. — [arXiv 1809.07875](https://arxiv.org/abs/1809.07875) [P]
- **Löhner et al. 2017** found flow INCREASING again above ~8 /m² in the Mataf, contradicting the idea that flow must collapse beyond 6 /m². — [Collective Dynamics, DOI 10.17815/CD.2017.13](https://collective-dynamics.eu/index.php/cod/article/view/A13) [P]

### Inferences
- Approximate check of 0.02 against San Fermín: Fig. 2a shows ⟨v²⟩ ≈ 0.04-0.06 m²/s² just before opening, at ρ ≈ 6 /m². That gives ρ⟨v²⟩ ≈ 0.24-0.36 s⁻², about 12-18× the Helbing threshold, in a crowd the authors describe as safely and repeatedly observable [Calc from Fig].
  - Caveats: ⟨v²⟩ is not exactly a variance about a mean, PIV noise is included, and the smoothing differs from Helbing's kernel.
  - PIV noise alone would give 6 × 0.05² = 0.015 to 6 × 0.1² = 0.06 s⁻² per box [Calc], comparable to the threshold itself.
- Taken at face value, 0.02 s⁻² is therefore not portable between measurement pipelines and would raise false alarms at San Fermín.
- "Turbulent" (Helbing) and "periodic, chiral" (Gu) are conflicting interpretations of similar dense-crowd motion. Gu re-analysed Duisburg, not the 2006 Mina footage, so the Mina result is not directly refuted.

### Gaps
- Feliciani & Nishinari 2018 and Ma et al. 2013 full texts were not read. They may contain further numeric values.
- No independent study was found that recomputes crowd pressure on the 2006 Mina data.

## How do thresholds depend on density definition and body size (including India)?

### Takeaway
Definition matters enough to move a threshold by a factor of about 2. Body size also shifts it, and Indian subjects tolerated smaller spacing than Germans in the one controlled comparison found. No crush, turbulence or oscillation threshold measured on an Indian crowd was found.

### Cited Findings

**Density definition**
- Larger R lowers measured maximum densities and flows; as R → ∞, local density converges to the global average. — [Johansson 2008](https://arxiv.org/abs/0810.4590) [P]
- For R = 1 m, about 63% of the kernel weight lies within radius R. — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Same crowd, different estimators: classical count-in-area gave mean 4.06 with scatter 0.88 /m²; Voronoi gave mean 3.90 with scatter 0.23 /m². The means agree but the instantaneous scatter is about 4× larger for the classical count. — [Steffen & Seyfried 2010](https://arxiv.org/abs/0911.2165) ([DOI](https://doi.org/10.1016/j.physa.2009.12.015)) [P]
- Published fundamental diagrams disagree widely: density at maximum flow ranges 1.75-7 /m², and density at zero speed 3.8-10 /m². Measurement method alone produces large deviations, even in single-file motion. — [Seyfried et al., Enhanced empirical data](https://arxiv.org/abs/0810.1945) [P]

**Body size and culture**
- Helbing's Mina speed-density data match Weidmann's European curve only after scaling density by 0.7 (0.6 for the Japanese Mori & Tsukaguchi data), attributed to projected body area. — [Helbing 2007](https://arxiv.org/abs/physics/0701203) [P]
- Fitted maximum density by dataset: Mina 10.79; Mori & Tsukaguchi 9.00; Polus 7.18; Fruin 6.60; Seyfried 5.55 /m². — [Johansson 2008](https://arxiv.org/abs/0810.4590) [P]
- Body-area estimates suggest up to about 11 persons/m² is physically possible. — [Johansson 2008, citing earlier work](https://arxiv.org/abs/0810.4590) [P]
- Disputed: Seyfried et al. counter Helbing's body-size/culture explanation by noting that London Underground data (Hankin & Wright) agree well with the Osaka data of Mori & Tsukaguchi. — [Enhanced empirical data](https://arxiv.org/abs/0810.1945) [P]
- India vs Germany, single file: minimum personal space 0.22 ± 0.02 m (India) vs 0.36 ± 0.01 m (Germany), statistically different. The authors infer a higher jam density for India. — [Chattaraj, Seyfried & Chakroborty 2009](https://arxiv.org/abs/0903.0149) ([DOI](https://doi.org/10.1142/S0219525909002209)) [P]
- A later comparison (France 0.45 m, Germany 0.37 m, India 0.22 m) calls the cultural differences "weak" and could not confirm that the Indian fit used only constrained data. — [arXiv 1111.5708](https://arxiv.org/abs/1111.5708) [P]
- Delhi field study (747 pedestrians): body depth 26-52 cm, shoulder width 42-68 cm; average "Asian" ellipse 0.348 × 0.508 m vs US HCM 0.457 × 0.610 m. The page could not be opened, so UNVERIFIED. — [Singh et al. 2016](https://test.scipedia.com/wd/index.php/Singh_et_al_2016a) [S]

### Inferences
- The R = 1 m Gaussian has the same noise-averaging area as a flat disc of radius √2 ≈ 1.41 m, about 6.3 m² [Calc]. This is a reasonable basis for comparing it with grid cells.
- If the Delhi ellipses are right, the body-area ratio is (0.348×0.508)/(0.457×0.610) ≈ 0.63 [Calc], close to Helbing's empirical 0.6-0.7. A 4 /m² onset in a European crowd would then map to ~6 /m² in an Indian crowd IF onset depended only on occupied area. This is an untested hypothesis and should not be used to relax a safety limit.
- Expressing thresholds as occupancy (body area × density), as in Moussaïd 2011, would be more transferable than persons/m².

### Gaps
- No Indian measurement of oscillation, turbulence or crowd-pressure onset was found. Kumbh Mela 2016 studies exist (e.g. [IISc eprint](https://eprints.iisc.ac.in/60939)), but no density values were obtained.
- No study was found that applies Gaussian, Voronoi and grid methods to the same crowd above 6 /m².

## Is high density without disaster documented (false positives)?

### Takeaway
Yes. Densities of 6-10 /m² recur without a reported mass-casualty event, so density alone has a high false-positive rate. The best-measured cases are the Mataf and San Fermín.

### Cited Findings

| Setting | Density | Method | Outcome | Source |
|---|---|---|---|---|
| Mataf, Mecca, Hajj 2014-15 | Average ~8, maximum ~8-10 /m²; speeds still above ~0.4 m/s; flow > 3.2-3.5 /(m·s) | Manual counts in ~10 m² cells, 1,000+ measurements, density error under 2.5% above 4 /m² | Authors describe pilgrims enduring the density without "disorder" | [Löhner et al. 2017](https://collective-dynamics.eu/index.php/cod/article/view/A13) [P] |
| Mataf, Hajj 2009 | 7-8, locally 8-9 or more /m² near the Kaaba wall | Video, roof camera | Movement described as very slow and "turbulent"; authors still call the level critical and dangerous | [arXiv 1407.2044](https://arxiv.org/abs/1407.2044) [P] |
| San Fermín opening, 2019 and 2022-24 | Average ~6, local up to 9 /m² | Head detection, ~1.5 m windows | Oscillations every year; studied as a "safe" repeatable setting | [Gu 2025](https://fisherp.mit.edu/wp-content/uploads/2025/02/s41586-024-08514-61-copy.pdf) [P] |
| Ring-corridor experiment | up to 9 /m² | Global count | Hyper-congested state reached in a volunteer experiment; no injury statement was seen in the text searched | [Jin 2017](https://arxiv.org/abs/1710.10263) [P] |
| Soldiers pushing through a 75 cm door | ~7 /m² near the exit, averaged over the whole evacuation | Trajectory-based | No injuries reported; some runs stopped when participants were trapped at the doorjamb or about to fall | [Feliciani et al. 2020](https://doi.org/10.1038/s41598-020-72733-w) [P] |
| Entrance experiment, Germany | ~11 /m² open layout vs ~6 /m² with barriers | Not checked | Experiment; injury outcome not checked | [Sieben et al. 2017](https://doi.org/10.1371/journal.pone.0177328) [S] |
| Mumbai suburban trains | 14-16 standing/m² ("super dense crush load") | NO measurement method found; repeated by media and reference sites | Routine daily operation | [Wikipedia](https://en.wikipedia.org/wiki/Crush_load), [IndiaSpend](https://www.indiaspend.com/mumbai-locals-worlds-busiest-urban-rail-system-is-also-its-deadliest-96093) [S] |

- Mina itself is a partial counterexample: local densities of 10 /m² were present, and the authors say density "is not the optimum indicator" of critical conditions. — [Johansson 2008](https://arxiv.org/abs/0810.4590) [P]

### Inferences
- What separates the Mataf (~8 /m², moving, one-directional) from Mina 2006 is flow state, not density: merging streams, falling outflow, then growing velocity fluctuations. A defensible trigger is therefore a combination: density above a band AND falling flow AND rising velocity variance.
- Duisburg (8 ± 1 /m²) and San Fermín (~6 average, 9 local) show the same oscillations with opposite outcomes, so oscillation onset is a warning of a dangerous regime, not a predictor of deaths.
- The Mumbai figure exceeds the ~11 /m² body-packing estimate above. It is probably a nominal loading convention (for example, counting people in doorways or outside against nominal floor area) rather than a true local density. That explanation is my speculation; do not use 14-16 /m² as physical evidence.

### Gaps
- "No disaster" is mostly absence of a report. Injury logs were not systematically checked for San Fermín or the Mataf.
- No concert dataset with measured density plus injury outcome was found.
- No systematic denominator (how often crowds exceed 6-8 /m² harmlessly) was found, so a false-positive rate cannot be computed.
