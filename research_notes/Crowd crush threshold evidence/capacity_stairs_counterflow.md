# Flow capacity and safety limits for narrow footbridges, corridors, stairs and bottlenecks (with counterflow)

Reading key
- p/min/m = persons per minute per metre of width. 1 person/(m·s) = 60 p/min/m. Conversions are mine.
- **[P]** = read in the primary source. **[S]** = seen only in a secondary source: treat as unverified against the original. **[G]** = read by eye off a published graph, roughly ±10%. **[D]** = derived here from published numbers.
- "Flow capacity" (where throughput peaks) and "crush density" (where people get hurt) are different thresholds. Flow peaks around 2-4 p/m². Turbulence and crush reports are at 6-7+ p/m². Exceeding the first is what drives density toward the second.

## 1. Fundamental diagrams: at what density does flow peak and then collapse?

### Takeaway
There is no single agreed value. Published level-ground curves put peak flow at 1.2-1.8 persons/(m·s) (72-108 p/min/m), at densities anywhere from 1.75 to 7 p/m². Recent controlled data peak near 2 p/m². Field data from the Hajj hold flow up to about 5 p/m² and then collapse by a factor of 3 or more above 6 p/m². Stairs carry roughly 50-67 p/min/m in Western sources and much less (21-50) in Indian field observations.

### Cited Findings

**Level walkways and corridors**

| Source | Peak flow | Density at peak | Density where flow stops or collapses | Status |
|---|---|---|---|---|
| Range across SFPE, Weidmann, Predtechenskii & Milinskii (PM) and field data | 1.2-1.8 /(m·s) = 72-108 p/min/m | 1.75 to 7 p/m² | 3.8 to 10 p/m² | [P] review: [Seyfried et al. 2008, arXiv:0810.1945](https://arxiv.org/pdf/0810.1945); same ranges in [Chattaraj et al. 2009, arXiv:0903.0149](https://arxiv.org/pdf/0903.0149) |
| Zhang et al. 2012, lab, unidirectional, 3.0-3.6 m corridors | about 2.0 /(m·s) = 120 p/min/m | not stated for this figure | not reached | [P] [arXiv:1107.5246](https://arxiv.org/pdf/1107.5246) |
| Jin et al. 2017, ring corridor 1.5 m wide, 278 people, unidirectional | about 1.6 /(m·s) = 96 p/min/m | about 2.1 p/m² | falls to about 0.65 /(m·s) on a plateau from about 5.4 to 7.7 p/m²; about 0.35 at 9 p/m² | [P][G] Fig. 3, [arXiv:1710.10263](https://arxiv.org/pdf/1710.10263) |
| Helbing, Johansson & Al-Abideen 2007, Hajj video | about 1.8 /(m·s) = 108 p/min/m | about 4-5 p/m² (local) | above 6 p/m² local flow drops by a factor of 3 or more; never fully zero up to 10 p/m² | Drop factor [P]; peak [G] Fig. 1b, [arXiv:physics/0701203](https://arxiv.org/pdf/physics/0701203), Phys. Rev. E 75, 046109 |
| Experiments under different boundary conditions | closed (periodic) systems: 1.0 /(m·s) falling to zero; open corridor up to about 2 to 2.5 | - | zero at about 4.0 p/m² in closed systems | [P] [arXiv:1508.06759](https://arxiv.org/pdf/1508.06759) |
| FHWA 1998 review of the Highway Capacity Manual | recommends 75 p/min/m; existing HCM value 82 | - | - | [P] for the recommendation, [S] for HCM: [FHWA-HRT-98-107 s.3](https://www.fhwa.dot.gov/publications/research/safety/pedbike/98107/section3.cfm) |

- Helbing 2007: stop-and-go waves began when average flow fell below 0.8 persons/(m·s) (48 p/min/m). Local maximum densities are about twice the area average. So an average of 3-3.5 p/m² can already contain 6-7 p/m² pockets (the last step is my inference). [P] [arXiv:physics/0701203](https://arxiv.org/pdf/physics/0701203)
- Helbing 2007 observed two transitions as density rose: smooth to stop-and-go, then to "turbulent" motion in which people were displaced and fell. The site was flat and largely open, without significant counterflow. [P] [arXiv:physics/0701203](https://arxiv.org/pdf/physics/0701203)
- The outflow collapse creates a positive feedback: outflow falls well below inflow, so compression continues. [P] same source. This is the best primary support for an "inflow exceeds outflow" threshold model.
- Helbing's data match Weidmann's curve only after scaling density by 0.7, which the authors attribute to body size differing between populations. [P] same source, Fig. 1 caption.
- Fruin: at about 7 p/m² a crowd behaves almost as a fluid mass. [P, author's text hosted by Still] [Fruin, Causes and Prevention of Crowd Disasters](https://gkstill.com/Support/crowd-flow/fruin/Fruin2.html). He puts loss of individual control at about 1.5 sq ft per person (about 7 p/m²), and the onset of involuntary contact at about 3 sq ft (about 3.6 p/m²). [Fruin part 3](https://gkstill.com/Support/crowd-flow/fruin/Fruin3.html)

**Bottlenecks**
- For widths above 0.6 m, lab flow rises roughly linearly with width, around 1.9 persons/s per metre (114 p/min/m), with large scatter between studies. Density was about 5 (±2) p/m² in front of the bottleneck but only about 1.8 p/m² inside it. [P] [arXiv:0810.1945](https://arxiv.org/pdf/0810.1945)
- Practical meaning: the dangerous density is in the queue upstream (stair head, landing, platform end), not in the narrow section itself. [Inference from the line above]

**Stairs**

| Source | Up, max flow (p/min/m) | Down, max flow (p/min/m) | Density at peak, up / down (p/m²) | Jam density, up / down (p/m²) | Status |
|---|---|---|---|---|---|
| Fruin 1971 | 61.8 | 66.6 | 3.68 / 3.35 | 7.37 / 6.7 | [S] Table 6 of [Pattanaik et al. 2026](https://www.tots.upol.cz/pdfs/tot/2026/01/09.pdf) |
| Fruin 1971, from his linear equations | 63.3 | 65.3 | 3.70 / 3.35 | 7.4 / 6.7 | [D] from v = 0.57 - 0.077ρ (up) and v = 0.65 - 0.097ρ (down), equations as quoted in [Pouw et al., arXiv:2307.15609](https://arxiv.org/html/2307.15609v2). Agrees with the row above |
| Weidmann 1993 | 51 | 58.8 | 2.23 / 2.23 | 5.4 / 5.4 | [S] Pattanaik et al. 2026, Table 6 |
| Daly et al. 1991 (London Underground) | 62 | 68 | - | - | [S] same table |
| Cheung & Lam 1997 (Hong Kong MTR) | 70 | 80 | - | - | [S] same table |
| Lam et al. 1995 | 70 | 73 | - | - | [S] same table |
| SFPE Handbook (Nelson & Mowrer), 7.5/10 in to 6.5/13 in steps | 56-69, direction not separated | 56-69 | 1.88 | 3.8 | Equation and constants [S] from [Blair 2010, Univ. Maryland thesis](https://api.drum.lib.umd.edu/server/api/core/bitstreams/ecacf4ca-0a88-47d9-b371-ca1e04f68d29/content); maxima [D]. Per metre of *effective* width |
| Virkler / Fruin upper bound for LOS E | 49 (Virkler), 56 (Fruin) | - | LOS F begins at under 0.5 m² per person (over 2 p/m²) | - | [S] [FHWA-HRT-98-107 s.3](https://www.fhwa.dot.gov/publications/research/safety/pedbike/98107/section3.cfm) |

- SFPE equation: S = k - 0.266·k·D (m/s, p/m²); movement is unaffected below 0.54 p/m² and assumed to stop at 3.8 p/m². The thesis notes that the 3.8 limit is a regression extrapolation, not a measured value. k = 1.00 to 1.23 for stairs depending on riser and tread. [S] Blair 2010, above.
- Blair 2010 also states that much of the underlying data was collected in the 1970s, with uncertain transfer to other populations. [Blair 2010](https://api.drum.lib.umd.edu/server/api/core/bitstreams/ecacf4ca-0a88-47d9-b371-ca1e04f68d29/content)
- Eindhoven Central station (a year of tracking, 3.2 m stair) saw densities only up to about 1.5 p/m², so it does not constrain capacity. Balanced two-way flow at high density was rarely observed. [P] [arXiv:2307.15609](https://arxiv.org/html/2307.15609v2)

### Inferences
- The most defensible "flow capacity" density for level walkways is about 2 p/m² (controlled data), and 2-3.7 p/m² for stairs. Above this, adding people reduces or at best holds throughput.
- Treat about 4 p/m² as the end of the usable range: SFPE and closed-system experiments put flow at zero there, while Hajj and ring data show it still moving but unstable. Treat 6 p/m² local as the collapse point.
- The spread in collapse density (3.8 to 10) reflects motivation, body size, whether the system is open or closed, and how density is measured (local or average). A threshold must state its averaging area.

### Gaps
- PM, Weidmann, Fruin 1971 and the SFPE Handbook were not read in the original. Their curves come from reviews.
- The polynomial stair fits attributed to PM in arXiv:2307.15609, as extracted, give no physical peak within their range. I did not use them.
- SFPE's level-corridor constant (k = 1.40, which would give about 79 p/min/m) is from general knowledge and was not found in a source I read.
- Table 6 of Pattanaik et al. is a compiled table, and some text around it does not match the table (for example, it attributes to Weidmann free speeds that the table lists under Shah et al.). Use with care.

## 2. Counterflow: how much capacity is lost, and when does it jam?

### Takeaway
Measured capacity losses run from about 6% to 37%, with 15-32% typical. Studies genuinely disagree on whether the worst case is a balanced split (50:50) or a small opposing minority (1-22%). No experiment has established a gridlock density. The best evidence is that bidirectional flow stops growing at only about 1 p/m² and still moves, in lanes, at up to 9 p/m² in cooperative volunteers.

### Cited Findings

**Capacity against directional split** (Table 1 of Feliciani, Murakami & Nishinari 2018; article retrieved via PubMed). Loss is my calculation [D].

| Study | Curve shape | One-way or maximum capacity, /(m·s) | Minimum, /(m·s) | Minor-flow share at minimum | Loss |
|---|---|---|---|---|---|
| Navin & Wheeler | W | 1.23 | 1.05 | 0.10 | 15% |
| Cheung | W | 1.53 | 1.12 | 0.01 | 27% |
| Lam et al. | slight W | 1.25 | 1.11 | 0.22 | 11% |
| Feliciani & Nishinari | U | 2.20 | 1.50 | 0.50 | 32% |
| Wong et al. | U | 1.62 | 1.52 | 0.50 | 6% |
| Alhajyaseen et al. | U | 2.13 (at 0.05) | 1.34 | 0.50 | 37% |
| Zhang et al. | U | 2.20 | 1.88 | 0.50 | 15% |
| Kretz et al. | M | 3.07 (at 0.10) | 1.28 (at 0.00) | - | counterflow *raised* total flow |

Source: [doi:10.1371/journal.pone.0208496](https://doi.org/10.1371/journal.pone.0208496) (PMC6300270). [P] for the compilation, [S] for each individual study. A correction was published (PLoS ONE 2019;14(4):e0216314); I have not checked what it changed.

- Zhang et al.'s own paper gives about 2.0 one-way against 1.5 /(m·s) two-way, a 25% loss, which conflicts with the 15% implied above. Two-way flow forms a plateau from about 1.0 p/m²: beyond that, more density brings almost no more flow. Below 1.0 p/m² there is no significant difference. [P] [arXiv:1107.5246](https://arxiv.org/pdf/1107.5246)
- **Conflict:** another paper by the Jülich group reports Lam et al. as finding a maximum loss of about 19% at a 0.9:0.1 split, not 11% at 0.22. It also cites a crosswalk study with the worst case at 0.5. [S] [arXiv:1312.2475](https://ar5iv.arxiv.org/html/1312.2475)
- Kretz et al. 2006 (1.98 m corridor, close to a narrow footbridge in width): one direction's flow fell from about 1.2 to 0.9 persons/(m·s) as the opposing share rose from 0 to 0.5, but the *sum* of both directions exceeded one-way flow in every case. The majority group's passing time rose about 43%. [P] [arXiv:cond-mat/0609691](https://ar5iv.labs.arxiv.org/html/cond-mat/0609691)
- Fruin, Weidmann and PM treated two-way and one-way flow as only slightly different; Navin & Wheeler and Lam et al. disagreed. [S] as reviewed in [arXiv:1107.5246](https://arxiv.org/pdf/1107.5246)
- Mechanism: balanced flow performs well if stable lanes form and badly if they do not. The Feliciani model uses 2.20 /(m·s) one-way and illustrative values as low as 0.75-0.80 /(m·s) for balanced flow when lanes fail, about a 64-66% loss. These are model parameters, not measurements. [doi:10.1371/journal.pone.0208496](https://doi.org/10.1371/journal.pone.0208496)

**Jam or gridlock density**
- Full deadlock is common in simulations but almost never seen in reality; some minimal flow persists even in extreme conditions. [doi:10.1371/journal.pone.0208496](https://doi.org/10.1371/journal.pone.0208496)
- Ring experiment (two-way, balanced): peak about 1.45 /(m·s) near 2 p/m² against about 1.6 one-way, roughly 10% lower; lower than one-way between about 1 and 4 p/m², slightly *higher* between about 4 and 7.7 p/m², and equal above that. Lanes took 3 s to form at 1 p/m² but 28-77 s at 8-9 p/m² in most runs. Participants were instructed and cooperative. [P][G] Fig. 16 and Table 3, [arXiv:1710.10263](https://arxiv.org/pdf/1710.10263)
- An older statement that a jam transition, if one exists, lies above 3.5 p/m² appeared only in a search extract of a cellular-automaton paper. Unverified. [S] [arXiv:1206.3084](https://arxiv.org/pdf/1206.3084)
- **Stairs with counterflow (simulation only):** on a 2.5 m wide, 20 m long stair with 84 up and 84 down, deadlock probability rose with initial density, and clearance time rose sharply above 5 p/m². Faster walking and more varied speeds increased deadlock; keep-right behaviour greatly reduced it. The authors say no earlier quantitative work existed on lane formation on stairs. According to PubMed: [doi:10.1038/s41598-024-61007-4](https://doi.org/10.1038/s41598-024-61007-4)

**What codes imply about the two-way penalty** [D]

| Guidance | One-way | Two-way | Implied reduction |
|---|---|---|---|
| Network Rail 2023, passage | 50 | 40 | 20% |
| Network Rail 2023, stairs | 35 | 28 | 20% |
| IRC:103-2012 footpath, LOS C, 4 m | 7,560 /h | 5,040 /h | 33% |

(Sources in section 3.)

### Inferences
- Reasonable planning factor for an undivided footbridge: multiply one-way capacity by 0.75 (range 0.65-0.85). For a worst case with no stable lanes, sensitivity-test at 0.35-0.5, labelled as model-based.
- Small opposing streams matter. Several studies find the worst loss with 1-22% opposing, so a bridge should not be treated as "one-way" because 90% of people go one way.
- Counterflow lowers the density at which throughput stops growing (about 1 p/m² against about 2). The early-warning density should therefore be lower on two-way bridges.

### Gaps
- No measured counterflow capacity loss on *stairs* by directional split was found with numbers. Shah et al. report a qualitative effect only (section 4).
- No empirical gridlock density for non-cooperative or luggage-carrying crowds was found.

## 3. Code and guidance limits

### Takeaway
Emergency egress maxima cluster at 80-82 p/min/m level and 55.5-66 on stairs. Everyday two-way station design values are about half: 40 level, 28 on stairs. India's National Building Code has metro egress rates identical to the 82 / 55.5 figures. The NDMA crowd guide gives no density or flow limit at all. I could not find an Indian Railways or RDSO flow-based norm for footbridges.

### Cited Findings

**Flow limits**

| Document | Level (p/min/m) | Stairs (p/min/m) | Notes | Status |
|---|---|---|---|---|
| UK Green Guide (SGSA) | 82 max | 66 max | Maxima for egress calculations; below 82 is advised for comfort | [P, regulator's page] [SGSA egress](https://sgsa.org.uk/physical-factors/circulation/egress/) |
| Network Rail NR/GN/CIV/100/03 (Dec 2023), normal | 50 one-way, 40 two-way | 35 one-way, 28 two-way | Fruin LOS D (one-way), C (two-way) | [P] [PDF](https://www.networkrail.co.uk/wp-content/uploads/2023/12/NR-GN-CIV-100-03-Station-Capacity-Planning-guidance.pdf) |
| Network Rail, disruption (planned and unplanned) | 65 one-way, 50 two-way | 43 one-way, 35 two-way | - | [P] same |
| Network Rail, evacuation (from BS 9992) | 80 | 56 | No separate two-way value | [P] same |
| London Underground SPSG 2012, normal | 50 one-way, 40 two-way | 35 one-way, 28 two-way | - | [P] [SPSG 2012](https://foi.tfl.gov.uk/FOI-0523-2122/SPSG%202012_Redacted.pdf) |
| London Underground, special events up to 3 days | 80 one-way, 65 two-way | 43 one-way, 43 two-way | Highest operational tolerance found | [P] same |
| India NBC 2016 Part 4, Annex J (metro stations) | 82 (0.0820 people/mm-min) | 55.5 (0.0555 people/mm-min) | Speeds: 38 m/min level, 14.6 m/min stairs. Deduct 300 mm at each sidewall and 450 mm at open platform edges | [P] [NBC Part 4 copy](https://nmcnagpur.gov.in/assets/300/2025/03/mediafiles/NBC2016-Part-IV.pdf) |
| NFPA 130, as locally amended by Bellevue | - | 55.5 (0.0555 p/mm-min) | Platform cleared in 4 min | [S, search extract only] [Bellevue code](https://bellevue.municipal.codes/BCC/23.85.632) |
| IRC:103-2012, two-way footpath | 17.5-21 (LOS C) [D] | none given | Table: 1.8 m = 1,890 /h; 2.5 m = 3,150 /h; 4 m = 5,040 /h, both directions | [P] [IRC:103-2012](https://law.resource.org/pub/in/bis/irc/irc.gov.in.103.2012.pdf) |
| IRC:103-2012, walkway LOS E / F | E: 27-45; F: "varies" | - | F begins below 0.6 m² per person (over 1.7 p/m²); reverse flow then "virtually impossible" | [P] same, Annexure I |
| Indian railway engineering teaching notes: platform discharge, both directions | 60 suburban, 40 non-suburban | - | Lecture notes, original railway code not identified | [S] [Rohini College notes](https://www.rcet.org.in/uploads/academics/rohini_28896616599.pdf) |

**Width and time rules**
- Network Rail: passage width = peak-minute flow / 40 + 0.6 m (two-way); stair width = flow / 28 (two-way) or / 35 (one-way), no edge allowance on stairs. Minimum passage 2.2 m. Central handrail recommended on stairs over 4.0 m. Flows may exceed the limit for no more than 2 of the peak 5 minutes. [P] [NR/GN/CIV/100/03](https://www.networkrail.co.uk/wp-content/uploads/2023/12/NR-GN-CIV-100-03-Station-Capacity-Planning-guidance.pdf)
- NBC 2016 metro annex: unenclosed stairs at least 1.8 m one-way and **2.4 m two-way**; platform cleared in 4 min (enclosed) or 5.5 min (open); point of safety in 6 or 8 min. Peak-minute load = peak hour / 50 × surge factor 1.15-1.5. [P] [NBC Part 4](https://nmcnagpur.gov.in/assets/300/2025/03/mediafiles/NBC2016-Part-IV.pdf)
- NBC 2016 general: assembly and business occupancies need 10 mm of stair and 6.5 mm of level width per person; concentrated assembly is assumed at 0.65 m² per person (about 1.5 p/m²). [P] same, Tables 3 and 4
- London Underground S1371: platform clear within 4 min, relative place of safety within 6 min. [P] [S1371](https://foi.tfl.gov.uk/FOI-2517-1617/S1371-Station%20Planning_Redacted.pdf)
- IRC:103-2012: minimum footbridge width 1.8 m; steps at least 1.2 m clear. This covers road footbridges, not station ones. [P] [IRC:103-2012](https://law.resource.org/pub/in/bis/irc/irc.gov.in.103.2012.pdf)

**Density limits**
- Green Guide: 4.7 p/m² for standing viewing areas. [S] via [Still](https://gkstill.com/Support/crowd-density/CrowdDensity-1.html); consistent with the widely quoted 47 per 10 m², but not seen in the Guide itself.
- Keith Still: 5 p/m² upper limit for static standing; 4 p/m² for moving queue systems; 2 p/m² typical for events. [P, author's site] [gkstill.com](https://gkstill.com/Support/crowd-density/CrowdDensity-1.html). For flow, he puts critical density at 2-3 p/m². [gkstill.com, Fruin page](https://www.gkstill.com/Support/crowd-flow/fruin/Fruin1.html)
- Guardian graphic credited to Still: low risk up to 4 p/m² in moving crowds, high risk at about 6. [S] [Guardian](https://interactive.guim.co.uk/uploader/embed/2015/10/hajj_risk-zip/giv-31114SO37WRcmf93V/)
- Network Rail platform waiting space: 0.93 m² per person normally; 0.45 m² in planned and 0.28 m² (about 3.6 p/m²) in unplanned disruption. [P] NR/GN/CIV/100/03
- **India NDMA 2014 crowd guide:** a full-text search of the document found many mentions of "density" but no numeric density or flow threshold. It tells planners to calculate capacity and calls for research to set acceptable density and velocity. Websites quoting "NDMA limits" are not quoting this text. [P] [NDMA guide](https://sdma.goa.gov.in/sites/default/files/2022-05/managingcrowdsguide.pdf)

**Indian Railways footbridge width**
- A 2016 CAG report is quoted as saying Mumbai suburban stations must have 6 m wide footbridges. [S, press] [The Quint](https://www.thequint.com/news/india/elphinstone-stampede-spot-check-of-foot-over-bridges)
- Railway-developed standard footbridge designs are 6 m and 12 m wide. [S, search extract of a release I could not open] [PIB PRID 2115507](https://pib.gov.in/PressReleasePage.aspx?PRID=2115507)
- The Railways reportedly had footbridge guidelines from 2012-13 that were not followed at Elphinstone Road. Content of the guidelines not found. [S, search extract] [The Statesman](https://www.thestatesman.com/india/mumbai-stampede-railway-norms-violated-overbridge-1502508204.html)

### Inferences
- A three-tier flow threshold falls out of the documents (two-way stairs): design 28; managed disruption 35-43; absolute egress maximum 55.5-66 p/min/m. The top tier assumes one-way, orderly flow, so it overstates an undivided two-way stair.
- NBC's 0.0820 / 0.0555 figures match the NFPA 130 style exactly, so they are imported values, not Indian measurements.

### Gaps
- NFPA 101 and the base text of NFPA 130 were not accessed (paywalled). Do not cite this file for them.
- No RDSO or Railway Board flow-per-metre rule for footbridges found after several searches. It may sit in the 2012-13 guidelines or the station redevelopment manual.
- The Green Guide's own chapters were not read, only the regulator's web summary.

## 4. Indian pedestrian data

### Takeaway
In a lab corridor, Indian participants kept less space and stayed faster at high density than Germans, implying higher jam density. In real stations, however, observed maximum flows are far below code values: 21-48 p/min/m on footbridges and 21-50 on stairs. Those are observed maxima under ordinary conditions, not proven capacities.

### Cited Findings

**Laboratory: Chattaraj, Seyfried & Chakroborty 2009 (single file, 17.3 m loop, up to 34 people)** [P] [arXiv:0903.0149](https://arxiv.org/pdf/0903.0149)

| Parameter | India (Kanpur) | Germany (Jülich) | Difference |
|---|---|---|---|
| Free speed (m/s) | 1.27 ± 0.16 | 1.24 ± 0.15 | not significant |
| Minimum personal length (m) | 0.22 | 0.36 | significant |
| Headway-speed slope (s) | 0.89 | 1.04 | significant |

- The Indian group was all male students and staff; the German group was mixed. The Indian data were more scattered. The study is one-dimensional, so its densities (per metre) do not convert directly to p/m².

**Station footbridges: intercity stations, Andhra Pradesh and Telangana (Sala & Ravishankar 2019, Transport and Telecommunication 20(4):357-364)** [P] [doi:10.2478/ttj-2019-0029](https://reference-global.com/download/article/10.2478/ttj-2019-0029.pdf)

| Passage | Width (m) | Max observed flow (p/min/m) | People/min at max | Critical density (p/m²) | Free speed (m/min) |
|---|---|---|---|---|---|
| Secunderabad 1, no divider | 4.5 | 24 | 108 | 1.25 | 39.0 |
| Secunderabad 2, central rail | 4.5 | 23 | 104 | 1.40 | 31.8 |
| Warangal | 2.1 | 48 | 101 | 1.40 | 75.0 |
| Vijayawada 1 | 3.5 | 23 | 81 | 0.72 | 58.8 |
| Vijayawada 2 | 2.3 | 33 | 76 | 0.56 | 85.2 |
| Vijayawada 3 | 2.3 | 35 | 81 | 0.76 | 71.4 |
| Vijayawada 4 | 3.4 | 21 | 72 | 0.69 | 70.2 |

- Narrower bridges showed *higher* flow per metre. The authors link the lower flows at wider bridges to people spreading out, so these are largely demand-limited figures. A central rail made little difference to maximum flow.

**Railway stairs: Pattanaik, Chattaraj et al. 2026** [P for their four sites] [Trans. Transp. Sci. 17(1)](https://www.tots.upol.cz/pdfs/tot/2026/01/09.pdf)

| Station | Max flow up / down (p/min/m) | Critical density (p/m²) | Jam density (p/m²) |
|---|---|---|---|
| Bhubaneswar | 37.8 / 38.2 | 1.18 | 2.85 |
| Bhadrak | 22.4 / 21.0 | 1.09 | 1.85 |
| Lucknow | 32.1 / 34.1 | 1.76 | 3.27 |
| Kazipet | 37.2 / 32.9 | 1.71 | 1.48 (below critical density, so evidently an error) |

- The same paper tabulates earlier Indian stair results: Shah et al. 2013, 33 to 50 p/min/m with critical density 1.4-2.9 p/m²; Patra et al. 2017, 32 p/min/m at 1.2 p/m². [S]
- The authors propose stair critical density above 1.07 p/m² as LOS F for these stations. [P]

**Mumbai (Dadar) stairs, Shah, Joshi, Parida & Arkatkar**
- On undivided stairs, a small proportion of *ascending* people was the main cause of speed reduction. [P abstract] Adv. Civ. Eng. 2015, [doi:10.1155/2015/297807](https://search.emarefa.net/en/detail/BIM-1052201-impact-of-train-schedule-on-pedestrian-movement-on-stairway-)
- A 2016 paper reports that an unbalanced split lowers both walking speed and stair capacity. [S, search extract] [doi:10.1080/19427867.2016.1166689](https://informahealthcare.com/doi/abs/10.1080/19427867.2016.1166689)

**Mumbai footbridge and stair dimensions and loads (press and NGO)**
- Elphinstone Road bridge: about 1.9 m at entry and exit, against a 6 m benchmark. [S] [The Quint](https://www.thequint.com/news/india/elphinstone-stampede-spot-check-of-foot-over-bridges). Other reports give 2.1 m for the stair; the inquiry report was criticised for stating 5 m. [S, search extracts]
- Officials said four trains arrived at the same time before the 2017 crush. [S, search extract] [Wikipedia, 2017 Mumbai stampede](https://en.wikipedia.com/wiki/2017_Mumbai_stampede)
- Kurla: a 7.9 m platform feeds a 3.5 m stair. One Prabhadevi-Parel entry carried an estimated 38,600 people/hour in an evening peak. Kurla station areas are put at 10-12 p/m². [S, method not given] [WRI India](https://wri-india.org/perspectives/physical-distancing-mumbais-trains-nearly-impossible-and-station-design-big-reason-why)

### Inferences
- Use about 35-50 p/min/m as an evidence-based Indian stair range for ordinary mixed traffic with luggage, and 55.5 as the code ceiling. The gap is large enough that results should be shown for both.
- Whether India's lower observed flows reflect true capacity (luggage, groups, counterflow) or just insufficient demand is unresolved. The lab finding of tolerance for closer spacing points to demand. That tolerance also means crowds may pack more densely before people hold back.
- 38,600/hour is about 640 people/min. At 66 p/min/m that needs about 9.7 m of stair; at 28 it needs about 23 m. [D]

### Gaps
- Shah et al. full texts, the Delhi Metro stair study (TRID 1758974), the Villupuram footbridge study (TRID 2671901) and the Kerala/Gujarat proceedings paper could not be opened.
- No high-density (over 3 p/m²) fundamental diagram from any Indian station was found.

## 5. Train alighting rates and platform clearance times in India

### Takeaway
I found no reliable published measurement of alighting rate per door, or of observed platform clearance time, for Indian Railways or Mumbai suburban trains. This is the weakest input to any inflow model and should be measured from video or treated as a scenario variable.

### Cited Findings
- Code clearance targets exist: 4 min (enclosed) or 5.5 min (open) for metro platforms in India. [P] [NBC Part 4, Annex J-5.1](https://nmcnagpur.gov.in/assets/300/2025/03/mediafiles/NBC2016-Part-IV.pdf)
- Normal load is put at about 1,200 per Mumbai suburban train, with trains running at about 2.6 times capacity on average, i.e. about 3,100 aboard [D]. [S] [WRI India](https://wri-india.org/perspectives/physical-distancing-mumbais-trains-nearly-impossible-and-station-design-big-reason-why)
- At Santacruz, commuters reported waiting up to 10 minutes for the 2.4 m footbridge to clear. [S, anecdotal] [The Quint](https://www.thequint.com/news/india/elphinstone-stampede-spot-check-of-foot-over-bridges)
- Alighting flow per door rises with passenger numbers and then saturates (Swedish commuter trains, over 1,000 events); luggage changes the rate. The abstract gives no values. [P abstract] [Kuipers et al. 2025, doi:10.1016/j.trip.2025.101369](https://lup.lub.lu.se/record/87a842c5-f26c-4872-8fdd-02be935d171a)

### Inferences: computing when inflow exceeds what a bridge can pass

All of this subsection is derived [D].

**Capacity.** Q_out = q × w_eff × c, where q is flow per metre, w_eff is usable width at the narrowest element (usually the stair), and c is the counterflow factor (1.0 one-way; about 0.75 undivided two-way). Do not apply c to values that are already two-way (28 and 40). On level sections deduct 0.3 m per side; Network Rail makes no deduction on stairs.

**Throughput by stair width (people/min)**

| Stair width | Two-way design (28) | Indian observed (about 38) | NBC egress (55.5), one-way | NBC × 0.75 counterflow | Green Guide max (66) |
|---|---|---|---|---|---|
| 1.9 m | 53 | 72 | 105 | 79 | 125 |
| 2.4 m | 67 | 91 | 133 | 100 | 158 |
| 3.5 m | 98 | 133 | 194 | 146 | 231 |
| 6.0 m | 168 | 228 | 333 | 250 | 396 |

**Clearance time.** T = N / Q_out. If 1,000 people alight and use one 2.4 m two-way stair, T is about 10 min at the NBC × 0.75 rate and 15 min at the design rate. If the next train arrives sooner than T, the queue ratchets upward.

**Time to dangerous density.** If inflow exceeds outflow, a holding area A (landing or stair foot) goes from density ρ0 to ρ_crit in t = A × (ρ_crit - ρ0) / (Q_in - Q_out). Example: a 20 m² landing at 1 p/m² with 300 in and 100 out per minute reaches 4 p/m² in 0.3 min (18 s) and 6 p/m² in 0.5 min (30 s). Because Q_out itself falls by 3 or more above 6 p/m² (Helbing), the real process accelerates.

**Suggested tiers for an undivided two-way footbridge or stair**

| Tier | Flow test (stairs, p/min/m) | Density test (average over the queue area) | Basis |
|---|---|---|---|
| Normal | up to 28 | up to 1 p/m² | Network Rail and TfL; Zhang two-way plateau |
| Watch: throughput no longer rises | 28-43 | 1-2 p/m² | TfL disruption values; Indian critical densities 0.6-1.8 |
| Act: hold inflow | over 43, or inflow > outflow for more than 2 min | 2-4 p/m² | Peak flow about 2; Network Rail's 2-minute rule |
| Critical | flow *falling* while density rises | over 4 average (local peaks may be about 8) | Still 4 p/m² moving limit; Helbing local = 2 × average, collapse above 6 local |

These tiers are my synthesis, not a published standard. The most robust single trigger is sustained inflow above outflow, because it does not depend on which fundamental diagram is right.

### Gaps
- Alighting rate per door, share of alighters using each footbridge, and observed clearance times for Indian stations: not found. Likely holders are MRVC, RITES, Western and Central Railway, or video studies.
- New Delhi station, 15 Feb 2025: the government placed the crush on the footbridge-3 stairs to platforms 14/15 (18 dead, 15 injured). I found no official stair width or density. [S, search extracts] [PIB PRID 2112830](https://pib.gov.in/PressReleasePage.aspx?PRID=2112830), [ThePrint](https://theprint.in/india/probe-found-person-with-big-headload-fell-on-others-led-to-stampede-at-new-delhi-station-govt/2710480)
