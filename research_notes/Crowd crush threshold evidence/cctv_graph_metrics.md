# Crowd-danger metrics computable from CCTV, tracked positions and person-graphs

Evidence labels used throughout:
- **[P]** read in the primary source's own text.
- **[A]** read only in an abstract, or in a search-engine extract of the primary; the full text was not opened. Treat as unverified.
- **[S]** seen only in a secondary source. Unverified.
- **[CALC]** calculated for these notes from cited formulas, or from a small synthetic simulation. Not empirical evidence about real crowds.

Full citations and DOIs are in the last subsection.

## Which metrics can be computed from tracked positions, and which have validated thresholds?

### Takeaway
No metric has a threshold validated against several independent disasters. The two best-supported values are crowd pressure P = 0.02 s⁻² (onset of turbulence, one event, Jamarat 2006, dependent on the kernel radius) and density ρ* = 4.0 ± 0.5 m⁻² (onset of collective oscillation, San Fermín). ρ* marks a change in crowd dynamics, not injury.

### Cited Findings

**Catalogue**

| Metric | Formula | Published threshold | What it was tested on | Main failure mode |
|---|---|---|---|---|
| Kernel local density | ρ(r,t) = Σⱼ (1/πR²) exp(−‖rⱼ−r‖²/R²), R = 1 m | 6 m⁻² local: local flow drops by a factor of 3 or more [P] | Jamarat 2006 video | Depends on R; missed heads |
| Voronoi density | 1/Aᵢ per person, or area-weighted over a measurement area | None of its own | Lab bottleneck | Unbounded cells at crowd edge |
| Crowd pressure | P = ρ · Var(V) | 0.02 s⁻² = turbulence onset [P] | One disaster (2006); lower and no accident in 2005 | Depends on R, Δt and variance definition |
| Collective oscillation | Peak ω₀ in power spectrum of v(r,t) | Appears above ρ* = 4.0 ± 0.5 m⁻² [P] | San Fermín 2019, 2022–24; same oscillation in Love Parade clips | Needs confinement and long, stable video |
| Congestion level (CL) | (ω_max − ω_min) / mean speed, in a 1.4 m region | Plateau 15 m⁻¹, not a danger limit [P] | Lab experiments | Speed in denominator; grid-dependent |
| Crowd danger (CD) | CL · ρ | Authors "speculate" 75 m⁻³ [P] | No accident data | As above |
| Congestion number (CN) | ≈ CL · R/6, dimensionless | None; CN near 1 = extremely congested [P] | Simulation and 54-person lab test | Can exceed 1 |
| Raw curl (vorticity) | ω = ∂ₓv_y − ∂_y vₓ | None; failed to locate the Jamarat accident [P] | Jamarat 2006 | Flags harmless organised rotation |
| Divergence risk score (CRS) | −ρ · (directional flow difference) | None published | Human-labelled clips, not injuries | Tested in moderate crowds |
| Velocity entropy | VE = E_magnitude × E_direction | None fixed; change-point detection used [A] | Love Parade video, simulation | Bin-dependent |
| Avoidance number (time-to-collision) | From most imminent TTC, τ₀ = 3 s | Regime map only | Large trajectory collection | Not a crush metric |
| Intrusion number | Σⱼ ((r_soc−ℓ_min)/(r_ij−ℓ_min))² | Regime map only | Same | Diverges as r_ij approaches ℓ_min |
| Percolation / largest contact cluster | S = largest component / N | No usable numeric threshold found | Simulation only | Very sensitive to link distance and recall |

**Density**
- Helbing, Johansson and Al-Abideen used the Gaussian kernel above. With R = 1 m, local densities exceeded 10 m⁻², and maximum local density was roughly twice the average as a rule of thumb. [P] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)
- Above a local density of 6 m⁻² local flow fell by a factor of 3 or more, but average motion never stopped, even at extreme density. [P] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)
- Voronoi density has less than half the standard deviation of simple head-counting. In a 1 m² area over 12 s, means were about 4 m⁻² and standard deviation was 0.23 (Voronoi) against 0.88 (simple count) and 0.62 (count averaged over 0.84 s). The count jumped by about 30% within a second. [P] — [Steffen & Seyfried 2010](https://arxiv.org/pdf/0911.2165)
- The original Voronoi method assigns zero density to edge pedestrians with unbounded cells; a sector-corrected version removes the artefact. [P, no error percentage given] — [arXiv 2408.03332](https://arxiv.org/html/2408.03332v1)

**Crowd pressure**
- Turbulence began at 12:19, when P exceeded 0.02 s⁻². The accident began when P reached its peak, about 10 minutes later, and more than 30 minutes after average flow dropped below a critical value. [P] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)
- **What the 0.02 value actually measures:** it is read from a time series P(t) = ρ(t)·Var_t(V), where ρ(t) is the *spatial average* density in the central recorded area (20 m × 14 m evaluated) and Var_t(V) is the *spatial variance* of the kernel-averaged velocity field V(r,t). It is an area-wide value, not a per-person one. The paper also maps a local version, P(r,t). [P, Fig. 3c caption] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)
- That flow threshold is 0.8 persons per metre per second and also depends on R. [P] — [Johansson 2008](https://arxiv.org/pdf/0810.4590)
- The authors state that both critical values depend on the measurement method, especially R, may depend on the kind of crowd, and "need to be properly calibrated". They recommend viewing accelerated video over an automated alarm. [P] — [Johansson 2008](https://arxiv.org/pdf/0810.4590)
- P is a "gas-kinetic" quantity, not mechanical pressure. A monotonic relation between them is called likely, not demonstrated. [P] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)
- In 2005, at the same site, P did not reach such high values and no accident occurred. This is the only negative control found. [P] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)
- A 0.04 s⁻² "stampede" threshold is attributed to the 2007 paper by [Zhang et al. 2018](https://arxiv.org/pdf/1810.11131). **Conflict:** the 2007 text only says the accident began when P "reached its peak"; it does not state 0.04 as a threshold in the text examined. Treat 0.04 as unverified [S].

**Collective oscillation**
- The velocity-fluctuation transition is sharp at ρ* = 4.0 ± 0.5 m⁻², about 30 minutes before the festival opening. Mean density reached almost 6 m⁻². [P, via PubMed] — [Gu et al. 2025](https://doi.org/10.1038/s41586-024-08514-6)
- The oscillation has ω₀ = 0.35 ± 0.05 rad/s, a period of about 18 s, and frequency scaling as 1/L with confinement width L. [P] — [Gu et al. 2025](https://doi.org/10.1038/s41586-024-08514-6)
- The same oscillation was found in Love Parade 2010 footage at 8 ± 1 m⁻². [P] — [Gu et al. 2025](https://doi.org/10.1038/s41586-024-08514-6)
- The authors propose tracking ω₀(t) in real time on raw images as a warning. It needs no detection or tracking and is detectable while displacements are still smaller than a person. [P] — [Gu et al. 2025](https://doi.org/10.1038/s41586-024-08514-6)

**Curl, congestion level, crowd danger**
- CL uses a 0.2 m grid, 2.5 s sampling interval and a 7-cell (1.4 m) region of interest. Its maximum plateaued at 15 m⁻¹ in chaotic-motion experiments. [P] — [Feliciani & Nishinari, PED2018](https://collective-dynamics.eu/index.php/cod/article/download/A45/60)
- The authors say they were unable to provide a characteristic cautionary value for crowd danger, and only speculate that attention is needed above 75 m⁻³. [P] — [Feliciani & Nishinari, PED2018](https://collective-dynamics.eu/index.php/cod/article/download/A45/60)
- CL is not a pure number (units 1/length). CN corrects this; the maximum CN in the original experiments was about 0.5, and simulated dense crossing flows reached 1.26. The authors explicitly do not claim to justify CN's relevance to safety. [P] — [Zanlungo et al. 2020](https://arxiv.org/pdf/2004.01883)
- **Conflict on curl:** Johansson et al. mapped negative divergence and curl for the 2006 disaster and reported that these gave no indication of the time and location of the accident, whereas P did. [P] — [Johansson 2008](https://arxiv.org/pdf/0810.4590). CL and CRS are built on curl and divergence, but use ranges or density weighting instead of the raw field.

**Divergence risk score**
- On 273 consistently labelled festival clips (86 "Danger", 187 "Safe"), average precision / AUC were: density 56.1 / 67.8, crowd danger 78.3 / 84.2, CRS 93.7 / 96.1. Pairwise precision was 68.4, 58.4 and 80.0. [P] — [Nakayama & Onishi, BMVC 2025](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_1024/paper.pdf)
- Labels were two annotators' perceived risk, with no explicit criteria. The method targets low-to-medium density. [P] — [same](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_1024/paper.pdf)

**Entropy**
- Huang et al. 2015 combined motion-magnitude and direction entropy with sequential change-point detection, tested on simulation and Love Parade video, without tracking individuals. [A] — [Physica A 440:200](https://ideas.repec.org/a/eee/phsmap/v440y2015icp200-209.html)
- A Seoul 2022 reconstruction reports maximum VE = 10.99, average density 7.57 m⁻², and peak 9.95 m⁻². These are outputs of a hydrodynamic simulation that assumes contact at 6 m⁻² and turbulence at 8 m⁻². They are not measurements or thresholds. [P, via PubMed] — [PLOS ONE 2024](https://doi.org/10.1371/journal.pone.0306764)

**Time-to-collision**
- Interaction energy follows a power law in projected time-to-collision, not distance. [A] — [Karamouzas et al. 2014](https://arxiv.org/abs/1412.1082)
- Crowd structure is governed by TTC when intrusion is low, and by Euclidean distance when avoidance is low, as in dense static crowds. [A] — [Cordes et al. 2024](https://arxiv.org/abs/2307.12786)
- In crossing-flow experiments values were Avoidance 1.8 and Intrusion 1.2. A waiting room had Intrusion of about 16. [P, extracted by page reader] — [Cordes et al. 2024](https://arxiv.org/html/2307.12786v2)

### Inferences
- P = 0.02 s⁻² corresponds to a total velocity standard deviation of only √(0.02/ρ): 0.071 m/s at 4 m⁻², 0.058 m/s at 6 m⁻², 0.047 m/s at 9 m⁻². [CALC] Sensor velocity error must be well below this.
- The speculative crowd-danger value of 75 m⁻³ equals the CL plateau (15 m⁻¹) multiplied by a density of 5 m⁻². [CALC] In fully disordered flow it therefore acts much like a density limit.
- TTC is a poor crush metric. When people are in contact and drifting together, relative velocity is near zero, so TTC is undefined or infinite. Intrusion, density or contact degree are better suited there.
- The available evidence suggests a sequence rather than one number: about 4 m⁻² (oscillation possible), flow breakdown or stop-and-go waves, about 6 m⁻² local (flow collapse), then P > 0.02 s⁻² (turbulence).

### Gaps
- No receiver-operating curve, false-alarm rate or multi-event test was found for P, CL, CD, CN, entropy or oscillation against real injuries.
- The full 2018 Transportation Research Part C crowd-danger paper and the 2023 CN paper could not be opened. The PED2018 paper and 2020 preprint by the same authors were used instead.

## How can the metrics be expressed on a person-graph, and what graph or GNN work exists?

### Takeaway
Every metric above can be written as a node, edge or component quantity. However, no study was found that validates a graph-theoretic threshold (percolation, clustering coefficient, degree) against crush events, and GNN work forecasts motion or demand rather than crush.

### Cited Findings
- **Vibrational modes of a contact network:** Bottinelli, Sumpter and Silverberg treated dense crowds as jammed granular matter and identified Goldstone modes, soft spots and stochastic resonance as mechanisms for dangerous collective motion. [A] — [arXiv 1606.08835](https://arxiv.org/abs/1606.08835v2). A methods tutorial is in [Frontiers 2017](https://www.frontiersin.org/journals/applied-mathematics-and-statistics/articles/10.3389/fams.2017.00026/epub). No density threshold was seen in the material examined.
- **Percolation:** Guo et al. 2020 simulated randomly placed crowds and found a critical density above which outsiders struggle to pass through, varying with site dimensions. This concerns passage *through* a crowd, not force transmission. [A; numeric value not obtained] — [bibliographic record](https://bibsonomy.org/bibtex/1481de036f4407aade7c60d5359a5b70d)
- **Review evidence:** a 2025 review of dense-crowd dynamics cites the ~4 m⁻² oscillation threshold, but the page reader found no contact-network or percolation analysis and no density threshold for contact or jamming. [P, extracted by page reader] — [arXiv 2505.05826](https://arxiv.org/html/2505.05826v1)
- **Voronoi neighbour graph with deep learning:** Alia et al. defined neighbours as people whose Voronoi cells share a boundary, cropped each person's neighbourhood and classified pushing. Accuracy was 85% and 82% on two test sets (AUC 0.92 and 0.90). It needs top-view video plus existing trajectories. [P] — [arXiv 2310.07416](https://arxiv.org/html/2310.07416)
- **GNN trajectory forecasting:** Xie et al. 2024 forecast crowds at individual, sub-regional and global scale, evaluating with Crowd Danger and Passing Distance. No crush threshold was seen. [A] — [Information Fusion 106:102275](https://knova.um.edu.my/research_publications_2021_2025/5188)
- **GNN venue graph:** Almohammadi 2026 uses zones, not people, as nodes, with a spatio-temporal GNN plus max-flow/min-cut. Demand was simulated, and the paper says it establishes a mechanism, not deployment performance. [P] — [IJSSE 16(10):2259](https://doi.org/10.18280/ijsse.161006)
- **Prototype only:** a Hugging Face GraphSAGE model predicts zone density from synthetic simulator data. Not a validated study. [S] — [model card](https://huggingface.co/abhi1005/congestion-gnn)

### Inferences

**Graph formulation.** Let G(t) = (V, E), node i with position xᵢ and velocity vᵢ in metres on the ground plane. These are translations of the cited formulas, not published graph definitions.

| Quantity | Graph form | Edge type |
|---|---|---|
| Local density | ρᵢ = (1/πR²) Σⱼ exp(−d_ij²/R²), including j = i | Radius graph, cutoff ≥ 2.5R |
| Voronoi density | 1/Aᵢ | Delaunay graph (dual of Voronoi) |
| Local velocity | Vᵢ = Σⱼ w_ij vⱼ / Σⱼ w_ij | Radius graph |
| Crowd pressure | Per component or zone: mean ρᵢ · variance across nodes of smoothed Vᵢ (not raw vᵢ) | Radius graph, then zone aggregation |
| Curl / divergence | Least-squares velocity gradient over neighbours | Delaunay or radius graph |
| Intrusion | Σⱼ ((0.8−0.2)/(d_ij−0.2))² | Radius graph, d < 2.4 m |
| TTC | Edge attribute from relative position and velocity | Directed, approaching pairs |
| Contact cluster | S = largest component / N; mean degree k | Edge if d_ij < contact distance |

- **Percolation is a hypothesis, not an established threshold.** In a toy jittered-hexagonal crowd [CALC], the giant component appears abruptly, but where it appears is set almost entirely by the assumed contact distance:

| Link distance | Density at which S jumps to above 0.9 (perfect detection) | Mean degree there |
|---|---|---|
| 0.50 m | 5 m⁻² | 3.1 |
| 0.45 m | 6 m⁻² | 3.0 |
| 0.40 m | 8 m⁻² | 3.3 |

- In this toy model mean degree of about 3 is more stable across link distances than density is, which makes it a candidate to test. It is only a property of the synthetic packing until checked on real trajectories.
- Head-centre distance is not body contact. Shoulder width, orientation and body depth matter, so a distance-threshold graph approximates the contact network.
- For synthetic graph generation, use a hard-core or jittered packing instead of Poisson points; real people cannot overlap.

### Gaps
- No study was found that measured real force chains in a crowd and reported a percolation density.
- No study was found that used clustering coefficient as a crush-risk indicator.
- No GNN was found that was trained or tested on real crush events.

## How accurate are detectors and trackers, and where does the per-person graph break down?

### Takeaway
Per-person detection can work above 4 m⁻² from high, near-overhead views with site-specific training. On generic elevated CCTV-style footage, recall is about 80–95% and identity preservation is much worse. No primary source was found that gives a clean breakdown density in persons/m² for oblique CCTV.

### Cited Findings

**Head detection**

| Model / data | Precision | Recall | Other | Source |
|---|---|---|---|---|
| RT-DETR on RPEE-Heads | 92% | 85% | mAP@0.5 90.8% | [arXiv 2411.18164](https://arxiv.org/html/2411.18164v1) [P] |
| YOLOv9-E on RPEE-Heads | 91.5% | 82.9% | mAP@0.5 90.7% | same |
| YOLOv8x on RPEE-Heads | 88% | 81% | mAP@0.5 88.1% | same |
| HeadHunter on CroHD | see note | see note | F1 68.3, MODA 50.0 | [CVPR 2021](https://ar5iv.labs.arxiv.org/html/2103.13516) [P] |

- Note: the extracted HeadHunter precision (52.8) and recall (63.4) are arithmetically incompatible with F1 = 68.3, so columns were probably shifted in extraction. Do not quote those two values without checking the PDF.
- **Domain shift is large.** Models trained on other public head datasets reached at most about 57% mAP on RPEE-Heads, against at least 88% when trained on it. [P] — [arXiv 2411.18164](https://arxiv.org/html/2411.18164v1)
- **Head pixel size dominates.** In JHU-CROWD++, 61.4% of heads fall in the 0–6² square-pixel class and the best model reached only 22.1% mAP. Datasets with few such heads exceeded 90%. [P] — [arXiv 2411.18164](https://arxiv.org/html/2411.18164v1)
- **Best-case density result:** YOLOv3 on top-view drone video of experiments reportedly kept precision, recall and F1 above 0.95 at up to 9.0 ped/m². The density figure appeared in one search extract and was truncated in others; the full text could not be opened. [A, unverified] — [Jin et al. 2021](https://doi.org/10.1155/2021/1396326)
- **Field result at crush-relevant density:** P2PNet fine-tuned on just 4 images from the San Fermín site gave less than 5% discrepancy from manual counts over the whole view, from a fourth/fifth-floor position about 16 m up. [P] — [Gu et al. 2025](https://doi.org/10.1038/s41586-024-08514-6)
- For the actual Love Parade footage, density in one clip could not be measured because resolution was too low even for manual annotation. [P] — [Gu et al. 2025](https://doi.org/10.1038/s41586-024-08514-6)

**Counting (density-map and point methods)**

| Method | ShanghaiTech A MAE | JHU-Crowd++ MAE | NWPU MAE |
|---|---|---|---|
| CSRNet | 68.2 | 85.9 | 121.3 |
| HMoDE+REL (2022) | 54.4 | 55.7 | 73.4 |

- Table values from [arXiv 2208.02894](https://arxiv.org/pdf/2208.02894) [A]; CSRNet's NWPU value confirmed in [NWPU-Crowd](https://ar5iv.arxiv.org/html/2001.03360) [P]. P2PNet: 52.74 on ShanghaiTech A [S] — [arXiv 2203.08219](https://arxiv.org/pdf/2203.08219).
- ShanghaiTech A averages 501 people per image, so MAE of 52.7–68.2 is roughly 11–14% of the average count. [CALC from cited values]
- CSRNet on NWPU: MAE 35.8 for images with 1–100 people, 59.8 for 101–500, 285.8 for 501–5000, 2055.8 above 5000. [P] — [NWPU-Crowd](https://ar5iv.arxiv.org/html/2001.03360)
- Counters under-count as density rises. One CSRNet test on ShanghaiTech B had mean bias −58.71 with MAE 58.82 in the densest bin, meaning nearly all error was undercount. [P] — [Almohammadi 2026](https://doi.org/10.18280/ijsse.161006)
- Localization is harder than counting: best test F1 in the NWPU paper was 59.8% (precision 66.6, recall 54.3). [P, 2020-era baselines] — [NWPU-Crowd](https://ar5iv.arxiv.org/html/2001.03360)

**Tracking**

| Tracker on CroHD / HT21 | MOTA | IDF1 | HOTA | Identity switches |
|---|---|---|---|---|
| SORT | 46.4 | 48.4 | – | 649 |
| Tracktor | 58.9 | 38.5 | – | 3,474 |
| HeadHunter-T (2021) | 63.6 | 57.1 | – | 892 |
| HT21_FUJITSU (2024) | 82.0 | 72.4 | 51.9 | 3,644 |

- Sources: [CVPR 2021](https://ar5iv.labs.arxiv.org/html/2103.13516) [P]; [MOTChallenge entry](https://motchallenge.net/method/HT=74&chl=21) [P]. The latter has overall recall 87.2% and precision 94.8%, with recall ranging from 81.3% to 94.6% by sequence.
- CroHD "density" is people per frame (mean 178, maximum about 346), **not persons/m²**. It cannot be used to state a breakdown density. [P] — [CVPR 2021](https://ar5iv.labs.arxiv.org/html/2103.13516)
- Drone tracking is weaker: best T-mAP 32.5% on DroneCrowd, and tracking through CSRNet density maps gave 12.15%. The authors call results "far from satisfactory". [P] — [DroneCrowd, CVPR 2021](https://arxiv.org/pdf/2105.02440)
- Purpose-built overhead sensors localise to about 4–5 cm. Even so, only 73% and 77% of trajectories were correct in a test with near body-to-body contact. [P] — [Benchmarking tracking systems 2021](https://ar5iv.labs.arxiv.org/html/2108.11719)
- Commercial tracking systems are stated to typically fail in packed conditions, where optical flow is suggested instead. [P, via PubMed, citing another source] — [Feliciani et al. 2020](https://doi.org/10.1038/s41598-020-72733-w)

**Camera height and angle**
- Error from unequal body heights is of order δh·D/H. For H ≈ 12 m, D ≈ 5–10 m and δh ≲ 20 cm this is below 15 cm in most cases, plus ≲ 5 cm for head centring. [P] — [MADRAS](https://arxiv.org/pdf/2410.05288)
- In the oblique view from about 70 m up, absolute position error grew from 10 cm to about 2 m at over 80 m horizontal distance. Automated tracking was abandoned for largely manual tracking. [P] — [MADRAS](https://arxiv.org/pdf/2410.05288)
- In that view, trajectories undercounted true local density by up to 9–30%, **at densities of 4 m⁻² or below and with manual tracking**. [P] — [MADRAS](https://arxiv.org/pdf/2410.05288)

### Inferences
- **A full per-person graph near the threshold is available only conditionally:** high, steep camera; heads well above 6 pixels; site-specific fine-tuning. Position graphs survive longer than identity-linked ones, because detection can be refreshed every frame while identity cannot.
- For a camera 5 m up viewing someone 20 m away, the same formula gives 20 cm × 20/5 = 80 cm of position error, larger than the 41 cm mean spacing (1/√ρ) at 6 m⁻². [CALC] Oblique CCTV therefore cannot support a contact graph at that range.
- A sensible design uses a person-graph below about 4 m⁻² and switches to a **grid- or patch-node graph** (density map plus optical flow) above it. The switch density is a design judgement, not a published limit.
- Oscillation detection from optical flow or PIV is the most robust route where detection fails.

### Gaps
- No study was found that varied camera height or angle at fixed persons/m² and reported recall.
- No study was found that reported recall or identity switches as a function of persons/m² for oblique CCTV.
- Current HT21 leaderboard rows could not be read, so the 2024 entry may not be the best.

## Which public datasets hold dense-crowd trajectories?

### Takeaway
Trajectories in m-scale coordinates exist for lab crowds (Jülich) and one field event up to 4 m⁻² (MADRAS). No public trajectory dataset of an actual crush was found, and no Indian mass-gathering trajectory dataset was found.

### Cited Findings

| Dataset | Content | Density | Per-person trajectories? | Access |
|---|---|---|---|---|
| Jülich Pedestrian Dynamics Data Archive | Bottleneck, entrance, pushing, CroMa experiments | Not stated on index page | For most experiments | [ped.fz-juelich.de](https://ped.fz-juelich.de/da/doku.php), CC BY 4.0 wiki |
| MADRAS (Lyon 2022) | ~7,000 trajectories, contacts, GPS | Up to 4 m⁻² | Yes | [10.5281/zenodo.13830435](https://zenodo.org/record/13830435), CC BY 4.0 |
| San Fermín (Gu et al.) | Density and velocity fields, video | To ~6 m⁻² mean | Mostly fields | See paper: [10.1038/s41586-024-08514-6](https://doi.org/10.1038/s41586-024-08514-6) |
| Love Parade 2010 | Public organiser video | 8 ± 1 m⁻² estimated in one clip | No | [Clip cited by Gu et al.](https://www.youtube.com/watch?v=QpzISdBE3dA) |
| RPEE-Heads | 109,913 heads, 1,886 frames, platforms and entrances | 56.2 heads/frame | Boxes only | [10.34735/ped.2024.2](https://doi.org/10.34735/ped.2024.2) |
| CroHD / HT21 | 11,463 frames, 5,230 tracks | 178 people/frame | Yes, pixels | [MOTChallenge](https://motchallenge.net/data/Head_Tracking_21) |
| DroneCrowd | 112 clips, >20,000 head trajectories | 144.8 people/frame | Yes, pixels | [arXiv 2105.02440](https://arxiv.org/pdf/2105.02440) |
| ShanghaiTech A / B | Still images | Mean 501 / 123 people | No | [Described here](https://arxiv.org/pdf/2208.02894) [S] |
| JHU-Crowd++ | 4,372 images, 1.51 M points | – | No | [arXiv 2004.03597](https://arxiv.org/pdf/2004.03597) [A] |
| NWPU-Crowd | 5,109 images, 2.13 M heads | – | No | [arXiv 2001.03360](https://ar5iv.arxiv.org/html/2001.03360) |
| UMN | 11 clips, 3 scenes, staged panic, ~7,740 frames | Sparse to moderate (own reading) | No; frame-level labels | [Described here](https://arxiv.org/pdf/1808.06749) [S] |
| India-Walk (DensePeds) | 8 videos, 200–700 frames | 70–80 people/frame | Yes, pixels | [UMD](https://gamma.umd.edu/researchdirections/autonomousdriving/densepeds/), CC BY-NC-SA 4.0 |
| Mahakumbh 2025 photographs | Field photos, coarse labels | "Dense" = more than 20 people | No | [Mendeley](https://data.mendeley.com/datasets/sgrwhknk9b/1) [A] |
| CRS fireworks festival | Danger/safe clips, code | Moderate (about 1.5–3 m⁻², read from figure axis) | Per authors' repository | [GitHub](https://github.com/haruto2002/Crowd-Risk-Score) |

- Useful Jülich DOIs: crowds in front of bottlenecks 10.34735/ped.2018.1; pushing at bottlenecks 10.34735/ped.2022.4; push propagation through five people 10.34735/ped.2022.2; CroMa outline 10.34735/ped.2021.2; entrances 10.34735/ped.2013.1 and .2. [P] — [archive index](https://ped.fz-juelich.de/da/doku.php)
- A study used CCTV from the 2016 Ujjain Kumbh Mela to estimate density; no released footage was found. [A] — [Springer chapter](https://link.springer.com/chapter/10.1007/978-981-16-2712-5_36)
- The Jamarat 2006 analysis produced over 30 million position-velocity pairs. No public download was found. [P for count] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)

### Inferences
- "People per frame" datasets cannot calibrate an m⁻² threshold without camera calibration.
- Best starting set for a trajectory graph: Jülich entrance/bottleneck data for high density, plus MADRAS for realistic field flow below 4 m⁻².

### Gaps
- San Fermín raw-data access terms were not confirmed; only the paper's general availability statement was seen.
- Peak density per Jülich experiment needs checking on each dataset page.

## How do density and tracking errors propagate to threshold errors?

### Takeaway
Missed heads bias density low by almost exactly the miss rate, so alarms come late. Crowd pressure is far more fragile: position jitter and velocity noise can alone exceed 0.02 s⁻² unless velocity is smoothed over about 1 s or more.

### Cited Findings
- Jamarat inputs were 25 pixels/m, 8 frames/s and a tracking algorithm with about 95% accuracy in tests. [P] — [Helbing 2007](https://arxiv.org/pdf/physics/0701203)
- That analysis also discarded the lowest 95% of local density values to correct for umbrellas hiding people. A 50% cut still gave significant underestimates in simulation. [P] — [Johansson 2008](https://arxiv.org/pdf/0810.4590)
- Automated versus manual flow counts differed by a 12% standard deviation over 10-minute intervals; the authors suggested a 30% safety margin. [P] — [Johansson 2008](https://arxiv.org/pdf/0810.4590)
- San Fermín velocity error was 0.05–0.1 m/s per component per 1.5 m box. [P] — [Gu et al. 2025](https://doi.org/10.1038/s41586-024-08514-6)
- In simulation, errors of 0–10 m (GPS scale) significantly changed predicted stampede probability, for example from 8% to 32.7% at 320 agents with the density method. A Kalman filter did not remove the effect. With R = 1 m the pressure method gave false positives with only 20 agents. [P] — [Zhang et al. 2018](https://arxiv.org/pdf/1810.11131)

### Inferences

**1. Density bias.** Measured density ≈ recall × true density. [CALC, simulated kernel density with R = 1 m, mean ± spread]

| True density | 95% recall | 85% recall | 70% recall |
|---|---|---|---|
| 4 m⁻² | 3.81 ± 0.19 | 3.37 ± 0.31 | 2.81 ± 0.37 |
| 6 m⁻² | 5.69 ± 0.23 | 5.12 ± 0.36 | 4.21 ± 0.46 |
| 8 m⁻² | 7.60 ± 0.26 | 6.80 ± 0.43 | 5.61 ± 0.49 |

- At 85% recall, an alarm set at a measured 6 m⁻² fires only at a true 7.1 m⁻². At 70% recall it fires at 8.6 m⁻².
- Real misses cluster where occlusion is worst, so real bias in hotspots is probably larger than this random-miss model.
- Linear scale error doubles in density: a 5% length error gives about a 10% density error.

**2. Pressure noise floor.** Position jitter s per axis, with velocity from a two-point difference over Δt, gives velocity noise σ = √2·s/Δt. The result depends on which variance is taken:
- *Variance of the kernel-averaged velocity field* (the 2007 definition): P_noise = σ²/(πR²).
- *Variance over individual people*: P_noise = 2ρσ².

| Jitter s | Δt | Field variance, R = 1 m | Per-person variance, 6 m⁻² |
|---|---|---|---|
| 5 cm | 0.125 s | 0.10 s⁻² | 3.8 s⁻² |
| 5 cm | 0.5 s | 0.006 s⁻² | 0.24 s⁻² |
| 5 cm | 1 s | 0.0016 s⁻² | 0.06 s⁻² |
| 10 cm | 0.5 s | 0.025 s⁻² | 0.96 s⁻² |
| 10 cm | 1 s | 0.006 s⁻² | 0.24 s⁻² |

- [CALC, analytic and confirmed by simulation with independent errors.] The two definitions differ about 38-fold at 6 m⁻². **The 0.02 s⁻² threshold must not be applied to per-node velocity variance on a graph** without recalibration.
- Velocity error of 0.05–0.1 m/s per component per box, as in the San Fermín PIV, would add 2ρσ² = 0.02–0.08 s⁻² at 4 m⁻². [CALC] Such data cannot resolve the 0.02 threshold without further averaging. This may be one reason to prefer the spectral peak, where noise spreads across frequencies.
- Smoothing over a few seconds does not erase an 18 s oscillation, but it does remove faster shocks.

**3. Identity switches.** If 2% of people have a velocity corrupted by a one-neighbour jump (41 cm in 1 s) at 6 m⁻², per-person variance gives a spurious P of 0.018 s⁻²; 5% gives 0.049 s⁻². [CALC] Reject physically implausible jumps before computing variance.

**4. Contact graph.** Missing people cut the giant component sharply. With 0.45 m links at 6 m⁻², S fell from 0.94 at full recall to 0.22 at 85% recall and 0.05 at 70%. [CALC] Percolation is therefore the metric *most* sensitive to detector recall.

**5. Practical rules that follow**
- Report recall-corrected density with an interval, and set the alarm on the upper bound.
- Fix and publish R, Δt, variance definition and grid size alongside any threshold.
- Measure the noise floor of P on a calm crowd with the same camera before using any pressure threshold.
- Combine indicators (density, flow drop, oscillation, P) instead of relying on one.

### Gaps
- No published study was found that propagates camera detection error through to crowd-pressure or percolation thresholds; the tables above are synthetic. The simulation assumes a jittered hexagonal crowd, random misses and independent frame-to-frame errors.
- How the 2007 study differenced and smoothed velocities (its Δt) was not found in the text examined, so its own noise floor cannot be reconstructed.

### Full citations
- Helbing D, Johansson A, Al-Abideen HZ (2007). Dynamics of crowd disasters: an empirical study. *Phys. Rev. E* 75, 046109. [arXiv physics/0701203](https://arxiv.org/pdf/physics/0701203)
- Johansson A, Helbing D, Al-Abideen HZ, Al-Bosta S (2008). From crowd dynamics to crowd safety: a video-based analysis. [arXiv 0810.4590](https://arxiv.org/pdf/0810.4590)
- Gu F, Guiselin B, Bain N, Zuriguel I, Bartolo D (2025). Emergence of collective oscillations in massive human crowds. *Nature* 638, 112–119. [10.1038/s41586-024-08514-6](https://doi.org/10.1038/s41586-024-08514-6) (full text via PubMed)
- Feliciani C, Nishinari K (2018). Measurement of congestion and intrinsic risk in pedestrian crowds. *Transp. Res. C* 91, 124–155. [10.1016/j.trc.2018.03.027](https://doi.org/10.1016/j.trc.2018.03.027) (not opened)
- Feliciani C, Nishinari K. Investigation of pedestrian evacuation scenarios through congestion level and crowd danger. PED2018 / *Collective Dynamics*. [A45](https://collective-dynamics.eu/index.php/cod/article/view/A45)
- Feliciani C et al. (2020). Systematic experimental investigation of the obstacle effect… *Sci. Rep.* [10.1038/s41598-020-72733-w](https://doi.org/10.1038/s41598-020-72733-w) (full text via PubMed)
- Zanlungo F, Feliciani C, Yücel Z, Nishinari K, Kanda T (2020). Some considerations on crowd Congestion Level. [arXiv 2004.01883](https://arxiv.org/pdf/2004.01883)
- Steffen B, Seyfried A (2010). Methods for measuring pedestrian density, flow, speed and direction with minimal scatter. *Physica A*. [10.1016/j.physa.2009.12.015](https://doi.org/10.1016/j.physa.2009.12.015)
- Cordes J, Schadschneider A, Nicolas A (2024). Dimensionless numbers reveal distinct regimes in the structure and dynamics of pedestrian crowds. *PNAS Nexus*. [10.1093/pnasnexus/pgae120](https://doi.org/10.1093/pnasnexus/pgae120)
- Karamouzas I, Skinner B, Guy SJ (2014). Universal power law governing pedestrian interactions. *Phys. Rev. Lett.* 113, 238701. [10.1103/PhysRevLett.113.238701](https://link.aps.org/doi/10.1103/PhysRevLett.113.238701)
- Nakayama H, Onishi M (2025). Quantifying risk in pedestrian crowds using divergence… BMVC. [Paper 1024](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_1024/paper.pdf)
- Huang L, Chen T, Wang Y, Yuan H (2015). Congestion detection of pedestrians using the velocity entropy. *Physica A* 440, 200–209. [Record](https://ideas.repec.org/a/eee/phsmap/v440y2015icp200-209.html)
- Unraveling the causes of the Seoul Halloween crowd-crush disaster (2024). *PLOS ONE*. [10.1371/journal.pone.0306764](https://doi.org/10.1371/journal.pone.0306764) (full text via PubMed)
- Bottinelli A, Sumpter DTJ, Silverberg JL (2016). *Phys. Rev. Lett.* [arXiv 1606.08835](https://arxiv.org/abs/1606.08835v2)
- Guo H, Song Y-H, Lv W, Lei Z-W, Guo X-Y (2020). Study on critical density of percolation in crowds in public areas. *Int. J. Pattern Recognit. Artif. Intell.* 34, 2059044. [Record](https://bibsonomy.org/bibtex/1481de036f4407aade7c60d5359a5b70d)
- Alia A, Maree M, Chraibi M, Seyfried A (2024). A novel Voronoi-based CNN framework for pushing person detection in crowd videos. *Complex Intell. Syst.* [10.1007/s40747-024-01422-2](https://doi.org/10.1007/s40747-024-01422-2)
- Xie et al. (2024). Advancing crowd forecasting with graphs across microscopic trajectory to macroscopic dynamics. *Information Fusion* 106, 102275. [10.1016/j.inffus.2024.102275](https://doi.org/10.1016/j.inffus.2024.102275)
- Almohammadi A (2026). Architecture-aware operational crowd-safety reasoning under partial observation. *IJSSE* 16(10), 2259–2273. [10.18280/ijsse.161006](https://doi.org/10.18280/ijsse.161006)
- Sundararaman et al. (2021). Tracking pedestrian heads in dense crowd. CVPR. [arXiv 2103.13516](https://arxiv.org/pdf/2103.13516)
- RPEE-Heads (2024). A novel benchmark for pedestrian head detection in crowd videos. [arXiv 2411.18164](https://arxiv.org/html/2411.18164v1)
- Detection, tracking, and counting meets drones in crowds (2021). CVPR. [arXiv 2105.02440](https://arxiv.org/pdf/2105.02440)
- Benchmarking high-fidelity pedestrian tracking systems (2021). *Collective Dynamics*. [10.17815/CD.2021.134](https://doi.org/10.17815/CD.2021.134)
- Dufour O et al. (2025). Dense crowd dynamics and pedestrian trajectories. *Sci. Data*. [10.1038/s41597-025-04732-3](https://doi.org/10.1038/s41597-025-04732-3); preprint [arXiv 2410.05288](https://arxiv.org/pdf/2410.05288)
- Jin C-J, Shi X, Hui T, Li D, Ma K (2021). The automatic detection of pedestrians under the high-density conditions by deep learning techniques. *J. Adv. Transp.* [10.1155/2021/1396326](https://doi.org/10.1155/2021/1396326) (abstract only)
- Zhang L, Lai D, Miranskyy AV (2018). The impact of position errors on crowd simulation. [arXiv 1810.11131](https://arxiv.org/pdf/1810.11131)
