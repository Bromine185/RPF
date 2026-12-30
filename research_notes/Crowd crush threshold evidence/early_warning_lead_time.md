# Early warning: alarm levels, predictive quantities and lead time (target 5 min, stretch 15 min)

**Verification tags used below**
- **[P]** primary source; I read the passage in the document text.
- **[P-sum]** primary source, but read through an automated page summary. Check the page before quoting exact figures.
- **[S]** secondary source or news.
- **[SNIP]** seen only in a search-engine extract; the page itself could not be opened. Treat as provisional.
- **[V]** vendor, operator or government self-claim with no independent test found.

## 1. What operational alarm levels are used in deployed systems?

### Takeaway
Published density alarms cluster at 2.5-3 persons/m² (first alert), about 4 (act) and 5 (emergency), but most systems publish no numbers. No published numeric alarm tier was found for Indian Railways, London Underground, SBB, Japanese stations or Kumbh 2025. No operator publishes how much lead time its tiers give.

### Cited Findings

| System | Tier numbers (persons/m²) | Action | Status |
|---|---|---|---|
| Seoul, Gwangjin-gu drill, 25 Oct 2023 | Caution 3 / Alert 4 / Severe 5 (90 / 120 / 150 people in a 30 m² alley) | 3: loudspeaker dispersal. 4: field team sent. 5: police and fire join, automatic alerts to city, police and fire | [P-sum] [Seoul city media hub](https://mediahub.seoul.go.kr/archives/2009402) |
| Seoul, Seocho-gu LED boards, Oct 2023 | Green ≤2 / Yellow 3-4 / Red ≥5 | Red: dispersal broadcast, alert to Seoul situation room, police, fire | [S] [Asia Business Daily](https://view.asiae.co.kr/en/article/2023102407133410000) |
| Seoul, Konkuk Univ. Station area, Oct 2026 | Four stages; only "serious" = ≥5 is published | Ask trains to pass without stopping; discuss entrance control; text alerts | [S] [Asia Business Daily](https://view.asiae.co.kr/en/article/2026102121290022247) |
| Seoul, Halloween 2026, 361 AI cameras | Automatic alert at 5-6 | Alerts to municipal, police and fire centres. Trains bypass stations at "critical levels" (no number) | [S] [Korea Times](https://koreatimes.co.kr/southkorea/society/20261022/ai-drones-guard-nightlife-districts-as-seoul-ramps-up-halloween-safety-measures) |
| Seoul response manual, Dec 2022 | Warning 2-3 / Alert 4-5 | Warning: tighter CCTV control. Alert: emergency teams | [SNIP] [Smart City Korea](https://smartcity.go.kr/en/2022/12/22/%EC%84%9C%EC%9A%B8%EC%8B%9C-%EC%84%B1%ED%83%84%EC%A0%88%C2%B7%EC%97%B0%EB%A7%90%EC%97%B0%EC%8B%9C-%EC%95%88%EC%A0%84%EA%B4%80%EB%A6%AC-%EA%B0%95%ED%99%94%EB%B9%88%ED%8B%88%EC%97%86%EB%8A%94/) |
| Kumbh Mela 2019, Prayagraj control centre | Moderate >2.5 / Critical >3 | Ghats. A sample alert on 15 Jan 2019 at Sangam Ghat was already >5 | [SNIP] government note, page returned an error: [data.gov.in community](https://community.data.gov.in/?p=103603) |
| Kumbh (L&T, integrator) | Soft alert 3 / evacuation ordered at 4; describes 5 as a stampede situation | As stated | [SNIP][V], site unreachable: [L&T](https://services.lntecc.com/Helmet_Feb_May2024/prayagraj-smart-city-project-a-winner-in-keeping-people-safe/) |
| Hajj, 2007-2014 programme | >4.4 critical in the scheduling model; >4 flagged as risk in simulation; resource capacity set at slightly over 1 | Planning limits, not live alarms | [P] [Haase et al. 2016, Interfaces 46(1):74-90](https://www.bwl.uni-hamburg.de/en/vw/forschung/awards/improving-pilgrim-safety-during-the-hajj-2015.pdf) |
| Pune station, India, 2026 | None in persons/m²: alert when density is >30% above "normal" | Control room alert | [SNIP], one news report: [Free Press Journal](https://freepressjournal.in/pune/pune-railway-station-gets-ai-powered-cctv-system-to-identify-criminals-within-90-seconds) |

**Conflicts**
- Kumbh 2019: the government note gives 2.5/3; the integrator gives 3/4. Neither page could be opened, so the conflict is unresolved.
- Seoul: tiers differ by district and year (3/4/5; ≤2, 3-4, ≥5; 2-3, 4-5; single trigger at 5-6). There is no single "Seoul threshold".

**Systems with no published number**
- Kumbh 2025: about 2,760 cameras; the AI alerts staff to a surge in any section; no threshold given — [P-sum of news][S] [Context/Thomson Reuters Foundation](https://www.context.news/ai/did-ai-fail-to-prevent-fatal-stampede-at-indias-kumbh-festival). The Vehant case study also gives no threshold, accuracy or lead time — [P][V] [Vehant](https://www.vehant.com/wp-content/uploads/2025/11/Maha-Kumbh-Case-Study-1.pdf)
- Hajj live system: cameras compute inflow minus outflow per area, compare detected flow with infrastructure capacity, and predict possible overcrowding. **This is the closest deployed precedent for the approach needed here.** No tier or lead time is stated — [P] [Haase et al. 2016](https://www.bwl.uni-hamburg.de/en/vw/forschung/awards/improving-pilgrim-safety-during-the-hajj-2015.pdf)
- London Underground: the generic congestion plan uses behavioural signs, not density. It defines congestion as a person being unable to move reasonably freely between two points. Signs include blocking back on stairs and escalators, full platforms and blocking back at gates. Priorities: stop entry, disperse, inform. Station-specific plans exist but were not found — [P] [TfL FOI-2521-2324](https://foi.tfl.gov.uk/FOI-2521-2324/Generic%20CCEP%20Supporting%20Information%20V8.pdf)
- Indian Railways: holding areas at 76 stations, access control, AI cameras and a war room covering 38 stations; no national density threshold found — [SNIP] [PIB, March 2026](https://pib.gov.in/PressReleasePage.aspx?PRID=2246448), [Business Today, Nov 2026](https://www.businesstoday.in/india/story/diwali-chhath-rush-indian-railways-adds-18000-special-trains-700-ai-cameras-at-stations-566355-2026-11-08)
- SBB: Lausanne underpass walkway service bands (A <0.179, B <0.270, C <0.455, D <0.714, E <1.333, F ≥1.333 persons/m²) are comfort/design bands, not alarms — [SNIP] [EPFL/SBB talk 2013](https://transp-or.epfl.ch/documents/talks/Flurin-2013-Beirat.pdf)
- Japan: a 2020 Kobe subway trial used AI cameras to divert people from an escalator to stairs above a set headcount; the number was not given — [SNIP] [Kobe Shimbun](https://www.kobe-np.co.jp/news/sougou/202008/sp/0013583776.shtml?pg=amp)

**Station design limits, useful as an early "amber" on flow (Network Rail, passengers/min/metre width)** — all [P] [NR/GN/CIV/100/03, Fig. 1.2](https://www.networkrail.co.uk/wp-content/uploads/2023/12/NR-GN-CIV-100-03-Station-Capacity-Planning-guidance.pdf)

| Element | Normal | Unplanned disruption | Evacuation |
|---|---|---|---|
| Passageway, one-way | 50 | 65 | 80 |
| Passageway, two-way | 40 | 50 | - |
| Stairs, one-way | 35 | 43 | 56 |
| Stairs, two-way | 28 | 35 | - |
| Platform waiting area | 0.93 m²/person | 0.28 m²/person | - |

### Inferences
- A density of 5 is a confirmation that the emergency exists, not an early warning. Kumbh's own sample alert was logged above 5 although its critical level was 3.
- Platform waiting limits convert to about 1.1 persons/m² (normal) and 3.6 (disruption).
- For a foot overbridge, the first alarm should be on flow against stair capacity, before any density tier.

### Gaps
- Tier numbers for TfL station-specific plans, SBB, Japanese operators, Kumbh 2025 and Indian Railways. The PIB pages refused access.
- Whether averages are taken over whole camera views or small patches is not stated by any operator. This changes what "4/m²" means.

## 2. What forecasting results exist at 1 to 30 minute horizons?

### Takeaway
Station entry flows are forecast at 10-30 minutes with roughly 6-10% weighted error, and platform occupancy has been forecast at 15-60 minutes. I found no published, field-validated forecast of density on a station bridge or staircase at 5-15 minutes. The target is plausible but unproven.

### Cited Findings

| Study | What is forecast | Horizon | Result |
|---|---|---|---|
| ResLSTM, Beijing metro [P] [arXiv 1912.12563](https://arxiv.org/pdf/1912.12563.pdf) | Station inflow, network-wide | Next 10 / 15 / 30 min interval | Weighted error 9.35% / 7.81% / 6.13%; MAE 16.6 / 20.9 / 32.6 passengers. ARIMA baseline: 15.5% / 16.0% / 19.0% |
| GEME-Net, Shanghai Hongqiao hub [P] [doi:10.1038/s44333-025-00072-2](https://repository.tudelft.nl/file/File_87e73b02-d974-492e-b901-13be76a4ce78) | Passenger distribution between zones, from video and train/metro operations | 10 / 20 / 30 **seconds** granularity | Weighted error 14.4% / 13.5% / 13.2%. Far shorter than 5 min |
| Fiorista, MIT thesis 2025, Washington DC metro [P-sum] [MIT DSpace](https://dspace.mit.edu/handle/1721.1/162328) | Platform occupancy, from fare cards, vehicle location, weather, events | 15-60 min | Beats the operator's internal baseline; CCTV counts improve the 15-min forecast. Error figures not on the abstract page |
| Duives et al. 2019, Mysteryland festival [P] [doi:10.3390/s19020382](https://doi.org/10.3390/s19020382) (via PubMed) | Next zone visited, from phone GPS | Built for ≥15 min | Correct next cell about 82.3% of the time. Location accuracy, not density |
| Hänseler et al. 2014, Swiss station [SNIP] [Transp. Res. B 69:60-80](https://econpapers.repec.org/RePEc:eee:transb:v:69:y:2014:i:c:p:60-80) | Travel time and density, using a cell transmission-type model | Simulation, not a live forecast | Authors report good performance against tracking data; no error figure seen |

- **Generalisation warning:** a 2025 benchmark of data-driven indoor pedestrian forecasting found all models performed poorly in unseen scenarios (synthetic data) — [SNIP] [Mai, Duives et al., IEEE T-ITS 26(6)](https://repository.tudelft.nl/record/uuid:6f6620fd-3571-43fc-8bc0-61d984472fb0)
- **Train events matter:** at Hongqiao, railway departures affected station-wide flow 62.5% more than metro arrivals did. The model set event influence at 30 and 15 minutes for its two event types — [P] [doi:10.1038/s44333-025-00072-2](https://repository.tudelft.nl/file/File_87e73b02-d974-492e-b901-13be76a4ce78)
- Automated 10-minute flow counts at Jamarat had a standard deviation of about 12% against manual counts, which evaluators accepted — [P] [Johansson et al. 2008](https://arxiv.org/pdf/0810.4590)

### Inferences
- The predictive quantity at 5-15 min is **accumulation**: people on the bridge now, plus expected inflow, minus achievable outflow. Density is the result of that sum.
- Fill time, T = (critical density − current density) × area ÷ (inflow − outflow).
  - *Illustration with assumed numbers, not data:* a 6 m × 60 m bridge (360 m²) going from 1 to 4 persons/m² needs 1,080 extra people. A net excess of 100/min gives about 11 min; 200/min gives about 5 min.
  - So 5 min is realistic from stair and bridge counts alone. 15 min needs information from further upstream: train arrivals, platform changes, ticket sales, station entry.
- A small bridge or one stair flight fills faster than this, so the available lead time is site-specific.
- Forecast errors above are averages over ordinary days. Crushes occur on abnormal days, where data-driven models are weakest. A physical count-balance model is the safer base.

### Gaps
- MIT thesis error values (PDF could not be fetched).
- Any study reporting hit rate, false-alarm rate and lead time together for a station bottleneck. None found.

## 3. Lead time: crowd-motion precursors versus inflow exceeding capacity

### Takeaway
In the best-measured case (Mina 2006), flow breakdown came more than 30 minutes before the accident and turbulence about 10 minutes before. At Duisburg, turbulence came only about 10 minutes before the first signs of dying, while the bottleneck had been recognised over an hour earlier. Upstream signals give more time than motion signals.

### Cited Findings

| Event | Signal | Lead before harm | Source |
|---|---|---|---|
| Mina, 12 Jan 2006 | Flow falls below 0.8 persons/m/s; stop-and-go waves from about 11:53 | **>30 min** | [P] [Helbing et al. 2007, PRE 75:046109](https://arxiv.org/pdf/physics/0701203) |
| Mina, 12 Jan 2006 | "Crowd pressure" (density × speed variance) exceeds 0.02 /s², turbulence from about 12:19 | **about 10 min** | [P] same |
| Love Parade, 24 Jul 2010 | Ramp recognised as a bottleneck that could get out of control, 14:30-15:15 | about 90-135 min before 16:45 | [P-sum] [Helbing & Mukerji 2012, doi:10.1140/epjds7](https://ar5iv.labs.arxiv.org/html/1206.5856) |
| Love Parade | Visitors climb fences, 15:31; cordons and queues from 15:50 | about 55-75 min | [P-sum] same |
| Love Parade | People climb pole and container, 16:22-16:24 | about 20 min | [P-sum] same |
| Love Parade | Turbulence first visible 16:34-16:36 | **about 10 min** before 16:45, when authors think people began dying | [P-sum] same |
| Itaewon, 29 Oct 2022 | First emergency call warning of crushing, 18:34 | about 3 h 40 min before the first fire-service call at 22:15 | [S] [Korea Times](https://www.koreatimes.co.kr/southkorea/society/20221106/how-emergency-communication-system-failed-in-itaewon-disaster), [RNZ](https://www.rnz.co.nz/news/world/477912/emergency-calls-released-by-police-reveal-growing-desperation-before-south-korea-s-fatal-halloween-crush) |
| New Delhi station overbridge 3, 15 Feb 2025 | Density on the bridge rising gradually after 20:15; crush at 20:48 | **33 min** | [S] reporting the Railway Minister's written reply: [Tribune](https://www.tribuneindia.com/news/india/probe-found-person-with-big-headload-fell-on-others-led-to-stampede-at-new-delhi-station-govt) |

**New Delhi upstream signals, from the RPF report as covered in the press** — [S] [The Federal](https://thefederal.com/category/states/north/delhi/rpf-report-on-delhi-station-stampede-172364)
- About 12,208 unreserved tickets sold 18:00-20:00, against about 9,600 normally (about +27%).
- Overbridges 2 and 3 jammed after a 20:15 departure.
- Announcement at about 20:45 for platform 12, then a conflicting one about 3 minutes later for platform 16. **The railway denies the second announcement.**
- 80 of 270 earmarked RPF staff were on duty.
- Crush time conflicts: 20:48 (RPF, minister) against 21:15 (earlier railway communication).

**Capacity at Love Parade** — [P-sum] [Helbing & Mukerji 2012](https://ar5iv.labs.arxiv.org/html/1206.5856)
- Safe flow at the narrowed ramp was about 52,100 persons/h; planned combined demand for 17:00-18:00 was 145,000/h. The overload was visible in the plan.

**Other precursor evidence**
- Dense crowds begin spontaneous collective oscillations above about 4 persons/m² (San Fermín), also seen at the Love Parade onset. The authors propose monitoring this; no field lead time was found — [SNIP] [Gu et al. 2025, doi:10.1038/s41586-024-08514-6](https://www.nature.com/nature-index/article/10.1038/s41586-024-08514-6)
- Mutual-information "early warning" was tested only in simulated evacuations lasting minutes, so it does not show 5-15 min of notice — [P] [Harding et al. 2010](https://arxiv.org/pdf/1008.2160)

### Inferences
- Rank by lead time: (1) schedule, tickets and platform changes; (2) inflow above outflow; (3) flow drop or stop-and-go; (4) turbulence or pressure. The first two suit a 15 min goal; the third suits 5 min or more; the fourth is an evacuate-now signal.
- These are retrospective readings of single disasters. They show warning was *available*, not how often the same signal appears without a disaster.
- At New Delhi a single fall or announcement was the reported trigger, and that moment is not predictable. The vulnerable state (a loaded staircase) existed for up to 33 min. **Alarm on the vulnerable state, not on the trigger.**
- A platform change should itself raise an alert, because it can move a platform-load onto the bridge within minutes.

### Gaps
- No minute-by-minute density or flow data for the New Delhi overbridge is public.
- The 0.8 and 0.02 values come from one site and one measurement method (see section 5).

## 4. How long do staff need, and what do false alarms cost?

### Takeaway
One peer-reviewed paper states that at least 15 minutes is needed to set up and deploy crowd interventions, but it asserts this without measuring it. I found no measured response-time distribution and no quantified false-alarm cost.

### Cited Findings
- A forecast horizon of at least 15 min is described as necessary to set up and deploy interventions (stated for large events) — [P] [Duives et al. 2019, doi:10.3390/s19020382](https://doi.org/10.3390/s19020382)
- Counter-actions should be taken much earlier than turbulence, at the latest when stop-and-go waves begin — [P] [Johansson et al. 2008](https://arxiv.org/pdf/0810.4590)
- At each level of the 0-8 criticality scale, preparation for the next one or two levels should already be under way. Level 0 is below 2-3 persons/m²; inflow is limited from level 1, when people start accumulating — [P-sum] [Helbing & Mukerji 2012, Table 6](https://ar5iv.labs.arxiv.org/html/1206.5856)
- Love Parade: the authors judge the ramp could probably still have been evacuated around 16:25, about 20 min before deaths began — [P-sum] [same](https://ar5iv.labs.arxiv.org/html/1206.5856)
- Kumbh 2025: an official said AI alerts were timely but too few police were on the ground — [S], anonymous official, unverified: [Context](https://www.context.news/ai/did-ai-fail-to-prevent-fatal-stampede-at-indias-kumbh-festival)
- Itaewon: 11 warning calls were made, and police were reported sent to four — [S] [RNZ](https://www.rnz.co.nz/news/world/477912/emergency-calls-released-by-police-reveal-growing-desperation-before-south-korea-s-fatal-halloween-crush). A later investigation committee reportedly found no dispatch at all — [SNIP] [SBS](https://news.sbs.co.kr/english/endPagePrintPopup.do?news_id=N1008817899)
- False alarms: continuous alarms from earlier warning systems at the Hajj were "not very useful", because security forces cannot be everywhere — [P] [Johansson et al. 2008](https://arxiv.org/pdf/0810.4590)
- The wrong intervention can do harm. In a Love Parade simulation, removing the police cordons cut extreme-density zones (>6/m²) from 28.7 to 1.4; separating flows or adding an exit cut them to zero. Another study (Pretorius et al.) found no benefit from removing cordons — [P] [Zhao et al. 2020, doi:10.1098/rsif.2020.0116](https://doi.org/10.1098/rsif.2020.0116) (via PubMed)

### Inferences
- With a 5 min warning, only pre-planned remote actions are realistic: hold a train, stop a gate or escalator, hold passengers on the platform, make a fixed announcement. Moving staff needs the longer horizon unless they are already posted at the stairs.
- Each tier should name one action and one owner. Kumbh 2025 and Itaewon point to response failure as much as detection failure.
- Use cheap, reversible actions at the early tier so that false alarms cost little.

### Gaps
- Measured time from alarm to flow reduction at any station. This could be obtained through drills.
- False-alarm rate for any deployed system.

## 5. What do critics say about density-only alarms?

### Takeaway
The main criticism is that density shows a crowd is packed but not where or when it becomes dangerous. Movement measures locate the danger better, but their thresholds do not transfer between sites, so both need local calibration.

### Cited Findings
- At Mina, density was high almost everywhere in view and did not indicate where or when the situation became critical. Average density rarely exceeded 6/m² while local density reached 10/m² — [P] [Johansson et al. 2008](https://arxiv.org/pdf/0810.4590)
- The same authors call density × speed variance the decisive variable, but say the 0.8 flow and 0.02 pressure thresholds depend on the measurement radius and possibly crowd type, and must be calibrated — [P] [same](https://arxiv.org/pdf/0810.4590)
- They propose operators watch speeded-up video rather than rely on an automated alarm — [P] [same](https://arxiv.org/pdf/0810.4590)
- They still advise avoiding more than 3-4 persons/m² in large crowds and keeping a 30% margin below capacity — [P] [same](https://arxiv.org/pdf/0810.4590)
- Zanlungo, Feliciani et al. (2023) say density and flow may give only partial information, and propose a measure based on rotation in the velocity field — [SNIP] [Transp. Res. C 2023](https://iris.unipa.it/retrieve/2e0a6ab9-0695-4006-a55b-3c6b6916e2af/2023_TRC.pdf)
- A 2025 computer-vision paper calls density alone overly simplistic: a sparse chaotic crowd can be riskier than a dense orderly one — [SNIP] [BMVC 2025](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_1024/paper.pdf)
- UK HSE guidance gives no density threshold. It stresses early detection, bottlenecks such as stairs, and staff within the crowd — [P-sum] [HSE](https://www.hse.gov.uk/event-safety/crowd-management-monitoring.htm)

### Inferences
- Critics do not argue for dropping density. The evidence supports density as a hard ceiling, combined with flow and accumulation as the early signal.
- Suggested tier logic for a foot overbridge (**my synthesis, not a published standard**):

| Tier | Trigger | Expected notice | Basis |
|---|---|---|---|
| Watch | Forecast arrivals exceed stair capacity in the next 15 min, or a platform change is announced | about 15 min | Network Rail flow limits; New Delhi; Hajj inflow-outflow practice |
| Amber | Inflow exceeds outflow and projected fill time to 4/m² is under 10 min, or density ≥2.5-3 | 5-10 min | Kumbh and Seoul first tiers; accumulation formula |
| Red | Density ≥4, or flow falls while density rises (stop-and-go) | minutes; unknown on a bridge | Seoul tier 2; Helbing; Gu et al. |
| Emergency | Density ≥5, or turbulence, falls or people climbing | none assumed | Seoul top tier; Love Parade |

### Gaps
- No head-to-head test of density-only against flow- or pressure-based alarms on the same incidents, with false-alarm rates.
- Stairs: nearly all thresholds above come from level ground. Falls on stairs may become critical at lower densities; no alarm level specific to stairs was found.
