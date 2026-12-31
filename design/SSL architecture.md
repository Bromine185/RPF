# Self-supervised architecture

Version 3, 1 January 2027. A working document: parts are marked **Agreed**, **Proposed** or **Open**. The version without the graph encoder is built and tested (sections 6a and 6b). The graph encoder is not built.

> ## ⚠️ PROVISIONAL: not fitted to Indian conditions
>
> Crush labels use the thresholds in `reports/Crowd crush threshold evidence.md`. They will change as we get real measurements.

## 1. The idea

**The model watches a crowd and learns to predict its own summary of what the crowd will look like next.** No crush labels are needed for this. A small readout is then trained on labels to turn the summary into a crush risk.

> crowd graphs → summary now → predicted summary 5 to 60 s ahead → crush risk

This is a joint-embedding predictive architecture (JEPA). Such a model can cheat by giving every crowd the same summary, which is trivially easy to predict. This is called collapse. Contrastive learning prevents it by pushing different examples apart. We prevent it with a **regularizer** that forces the summaries to stay spread out.

**Agreed in the 31 December meetings:**

- Regularized, no contrastive learning
- Convolutional start, to narrow the search space
- A second encoder on top of the graphs, as in JEPA
- Self-supervised learning is shown beside the cell transmission model (CTM), and the flow model comes first
- 6 people/m² is the working crush threshold

Everything below is **Proposed** unless marked.

## 2. The model

| Stage | What it does | Shape for the 100 m x 12 m corridor |
|---|---|---|
| 1. Graph encoder | 3 rounds of message passing over the 1 m edges | people x 64 |
| 2. Graph to grid | Adds each person's vector into 1 m floor cells, plus a "walkable floor" channel | 100 x 12 x 65 |
| 3. Convolutional encoder | ConvNeXt-style blocks, halving the grid twice | 25 x 3 x 192 |
| 4. Projector | Small network with batch norm | 25 x 3 x 32, called **z** |
| 5. Predictor | 4 residual convolution blocks. Takes the last 4 z's and gives z 5 s later | 25 x 3 x 32 |
| 6. Readout | Small network on frozen z, trained with labels | risk per 4 m patch |

Stages 1 to 5 come to about 4.0 million parameters, counted by hand. The version built so far is half as wide, takes cell sums instead of stage 1, and has 1.0 million.

**Inputs**

- **Each person:** velocity (2), direction of travel, distance to the nearest walls (2). No absolute position, so the model can move to another layout.
- **Each edge:** offset (2), distance, relative velocity (2). The saved graphs hold distance and relative velocity; the offset comes from node positions.
- **Left out at first:** group size, because a camera would measure it badly.

**Why each choice**

- **3 rounds of message passing.** Only about 63% of the density formula's weight lies within 1 m, so one round cannot see a person's full local density.
- **Add, do not average, into cells.** Averaging would erase the head count, which is the thing we care about.
- **Grid after graph.** This is the "1D to 2D" step from the meeting. It is deterministic and cheap, and it makes ordinary convolutions possible.
- **5 s steps.** At 1 s, "nothing changes" is already almost a perfect forecast (section 5), so the model would learn little.
- **Forward only.** Many histories lead to the same jam, so there is no single past to predict. For the reverse-engineering idea, propose candidate earlier states and test them by running forward.

**Arrivals are an input to the predictor.** The crowd alone cannot reveal that a train is about to unload. The predictor therefore receives the people scheduled to enter at each end during the next step. This has two uses:

- Train times and reservation charts have a place to plug in later.
- We can ask "what if entry stops now?" by setting arrivals to zero. That is the savable-or-lost question in the generator design.

## 3. The loss

> **L = prediction error + λ · SIGReg(z)**

- **Prediction error:** squared distance between predicted and actual z, averaged over 4 rolled-out steps (5, 10, 15 and 20 s). Gradients flow through both sides.
- **SIGReg:** projects z onto many random directions and penalises each projection for not looking like a standard bell curve. Collapsed summaries fail this test.
- **No** negative pairs, slowly updated teacher copy, or stop-gradient.

**Why SIGReg over VICReg:** it has one weight to tune (λ). [LeJEPA](https://arxiv.org/abs/2511.08544) introduced it, and [LeWorldModel](https://arxiv.org/abs/2603.19312) used the same two-term loss for a 15-million-parameter model trained on one GPU. VICReg is the fallback.

| Setting | Start | Source |
|---|---|---|
| λ | 0.5 | Best of 0, 0.02, 0.1, 0.5, 2 and 8 on validation runs, one seed each. LeWorldModel uses 0.1 |
| Random directions | 256, redrawn every step | LeWorldModel uses 1,024; 256 is four times cheaper |
| Size of z per patch | 32 | Our measurement, section 5 |
| Batch | 32 windows drawn at random from all training runs | Guess |

**Two changes for crowds**

1. **Apply SIGReg only to patches with people in them.** All empty patches look the same, so their summaries *should* be identical. Forcing them into a bell curve would fight the prediction term. In our runs 8.5% of patches were empty.
2. **Apply it separately at each time step, on a few random patches per window.** Neighbouring patches are near-copies, and the test assumes independent samples.

## 4. What could go wrong

| Risk | Evidence | Response |
|---|---|---|
| The data is too simple for the bell-curve target | LeWorldModel did worse on its simplest environment, and its authors suspect this cause | Keep z small. Try 16, 32 and 64 |
| The bell-curve target is too strict | [A November 2026 paper](https://arxiv.org/abs/2611.31216) argues this and proposes PolarReg. We read only the abstract, and it tests images | Try PolarReg if SIGReg stalls |
| The model learns what never changes, such as the layout, and ignores the crowd | [Shown for JEPAs](https://arxiv.org/abs/2211.10831) with fixed backgrounds | Check that z predicts density and flow, not only that the loss falls |
| z is spread out but leaves out what matters | Follows from the loss: nothing in it mentions density | Same check. If it fails, add a small term that recovers head count per patch |
| Squared error predicts the average future, and crushes are rare extremes | General property of squared error | The readout gives a probability. Check it separately on the worst runs |

## 5. What we measured

24 random corridor scenarios, 4 minutes each, open ends. This is a small sample.

| Quantity | Value |
|---|---|
| People per graph | median 694, maximum 3,500 |
| Edges per graph, both directions counted | median 2,236, maximum 42,924 |
| Effective dimensions of one 4 m x 4 m patch | about 25 (34 components hold 90% of the variation) |
| Runs reaching critical | 10 of 24 |
| **Runs reaching crush** | **0 of 24** |
| Time to simulate all 24 | about 8 minutes on an M4, 8 at a time |

"Effective dimensions" is a linear measure, so it guides the size of z but does not fix it.

**Scores to beat.** Share of the variation in head count (4 m x 3 m cells) explained on 6 held-out runs:

| Forecast | 1 s | 10 s | 30 s | 60 s |
|---|---|---|---|---|
| Nothing changes | 0.97 | 0.69 | 0.47 | 0.12 |
| Linear regression | 0.92 | 0.78 | 0.54 | 0.25 |

Neither forecast was told about arrivals. Section 6a has the fair comparison.

> ### Crush examples now exist
>
> None of these 24 corridor runs reached crush. In the first 126 six-minute training runs, 38 did, all at gaps. The crush readout has now been trained on 627 such runs (section 6b), with the warnings in the generator design, section 7.

## 6. How we decide whether it works

Split by whole run, never by frame, and hold out one layout entirely.

| Compare against | Question it answers |
|---|---|
| Nothing changes, linear regression, CTM | Is a neural network needed at all? |
| Same network, untrained and frozen | Did the training teach it anything? |
| Same network, trained directly on labels | Did *self-supervised* training help? |
| λ = 0 | Is the regularizer doing the work? This should collapse |
| No graph encoder, counts and mean velocities in cells instead | Do we need graphs? |

**Continue if** the frozen summary plus a small readout beats linear regression *with arrivals* and CTM at 30 s and 60 s, and beats direct training when only 10% of runs are labelled. **Otherwise** use the simpler model.

The last row matters most in practice. If plain cell counts do as well, cameras need only count heads, not track people.

## 6a. First results (31 December 2026)

The version without the graph encoder, about 1 million parameters. 64 open-corridor runs of 4 minutes: 40 for training, 8 for choosing settings, 16 for testing. Trained networks: mean ± spread over 3 seeds. Every forecast except "nothing changes" was told the same scheduled arrivals.

**Share of the variation in head count per 4 m patch explained, on test runs**

| Forecast | Labelled runs | 5 s | 10 s | 30 s | 60 s |
|---|---|---|---|---|---|
| Nothing changes | 0 | 0.87 | 0.81 | 0.61 | 0.33 |
| Linear regression | 40 | 0.94 | 0.87 | 0.77 | 0.65 |
| Untrained, frozen | 40 | 0.78 ± 0.03 | 0.74 ± 0.03 | 0.59 ± 0.02 | 0.37 ± 0.01 |
| Trained on labels | 40 | 0.97 ± 0.00 | 0.95 ± 0.00 | 0.87 ± 0.01 | 0.69 ± 0.04 |
| Self-supervised, frozen | 40 | 0.88 ± 0.01 | 0.86 ± 0.01 | 0.81 ± 0.01 | 0.69 ± 0.09 |
| Linear regression | 4 | 0.79 | 0.76 | 0.62 | 0.43 |
| Trained on labels | 4 | 0.95 ± 0.00 | 0.92 ± 0.00 | 0.78 ± 0.02 | 0.50 ± 0.06 |
| Self-supervised, frozen | 4 | 0.77 ± 0.02 | 0.76 ± 0.03 | 0.67 ± 0.02 | 0.54 ± 0.08 |
| **Self-supervised, then fine-tuned** | 4 | 0.95 ± 0.00 | 0.92 ± 0.01 | 0.81 ± 0.01 | **0.64 ± 0.01** |

**What this shows**

- **The regularizer is doing its job.** At λ = 0 the model collapsed: prediction error 0.0000 and 1.5 effective dimensions, against about 21 at λ = 0.5.
- **The training teaches something real.** Frozen summaries beat the untrained network by 0.32 at 60 s (90% range 0.26 to 0.39).
- **Pre-train, then fine-tune is the promising recipe.** With 4 labelled runs it beats training on labels alone by 0.13 at 60 s (0.05 to 0.26). At 5 and 10 s there is no difference.
- **Frozen summaries alone are not good enough.** With all labels, training directly on labels is better up to 30 s and level at 60 s. Against linear regression the gain at 30 and 60 s is only about 0.04.

**Finding crowded patches (4 people/m² or more) is less encouraging.** At 30 s, fine-tuning scored *worse* than training on labels alone (average precision 0.61 against 0.69, 4 labelled runs), and "nothing changes" also scored 0.69. At 60 s all three were close: 0.54, 0.52 and 0.57. Better average forecasts did not mean better warnings.

**Verdict against the rule above: not met as written.** Frozen summaries narrowly beat linear regression at 30 and 60 s, but did not beat direct training with 10% of the labels. CTM and a held-out layout have not been tested.

**Limits**

- Head counts were predicted, not crushes. No run reached crush.
- Arrivals were exact to the person. Real train data is much coarser, so every score that uses them is optimistic.
- "4 labelled runs" is one fixed set of 4, and the 8 validation runs were also used to stop the readouts early.
- The fine-tuned model had twice the training steps in total: 600 without labels, then 600 with.
- The network trained on labels was not tuned, and was trained on forecasts up to 20 s, as the self-supervised one was.

The code has since moved on to the new runs. To repeat these results, use commit `e42fd1c`.

## 6b. Second round: first 627 runs, with gaps and crushes (1 January 2027)

The plan and the pass mark below were written before any test run was scored. The results follow them.

**What changed.** The model now sees the floor, so it knows where the walls and the gap are. It also answers a second question: *will a crush start within 60 s?* Runs are six minutes long, with gaps of 1.2 to 8 m or none.

**How the crush question is scored**

- It is only asked while there is no crush yet. Spotting one that has already started is not a warning.
- A crush counts only if it lasts 30 s, so one starting in the last 30 s of a run is never labelled. Those moments are left out.
- The alarm level is set on validation runs, so that 5% of quiet moments raise a false alarm.
- "Warned" means an alarm 30 to 60 s before the crush starts.

**Two test sets**, reported separately: gap widths like those in training, and gaps of 4 to 5 m that are never trained on.

**Size.** This round uses the first 627 runs, 438 of them for training. The plan was 3,000; the rest will be made on rented machines.

**Labelled runs:** all 438, or 44 (10%). The 1% case needs the larger set. Each variant may also use one labelled validation run for every 8, and at least 8. Three seeds.

**Self-supervision is worth keeping if**, with 10% of the training runs labelled, pre-training then fine-tuning beats both training on labels alone and logistic regression at warning of a crush within 60 s. The measure is average precision on the first test set, and the 90% range must be above zero for both. The frozen-summary rule in section 6 is still reported.

> ### ⚠️ PROVISIONAL
>
> The crush rule is NOT fitted to Indian conditions, and two-way flow through a gap may be too slow in the simulator. Good scores here mean the model predicts *the simulator's* crushes, not real ones.

### Results

**Verdict: the pass mark was not met.** With 44 labelled runs, pre-training then fine-tuning beat logistic regression by 0.21 in average precision (90% range 0.11 to 0.33). It did not beat the same network trained on labels alone: the difference was 0.00 (-0.05 to 0.05).

**Warning of a crush within 60 s.** Trained networks: mean ± spread over 3 seeds. "Warned" is the share of crushes with an alarm 30 to 60 s ahead. "Quiet runs alarmed" is the share of runs without a crush that raised at least one alarm.

Gap widths like those in training: 61 runs, 21 crushes. Knowing nothing scores 0.09.

| Forecast | Labelled runs | Average precision | Warned | Quiet runs alarmed |
|---|---|---|---|---|
| Nothing changes | 0 | 0.46 | 43% | 18% |
| Logistic regression | 438 | 0.85 | 100% | 5% |
| Untrained, frozen | 438 | 0.74 ± 0.00 | 90% | 14% |
| Trained on labels | 438 | 0.89 ± 0.01 | 100% | 5% |
| Self-supervised, frozen | 438 | 0.80 ± 0.03 | 94% | 10% |
| Self-supervised, then fine-tuned | 438 | 0.91 ± 0.02 | 100% | 6% |
| Logistic regression | 44 | 0.59 | 43% | 10% |
| Trained on labels | 44 | 0.80 ± 0.02 | 73% | 6% |
| Self-supervised, frozen | 44 | 0.44 ± 0.06 | 22% | 4% |
| Self-supervised, then fine-tuned | 44 | 0.80 ± 0.02 | 59% | 3% |

Gaps of 4 to 5 m, never trained on: 72 runs, 13 crushes. Knowing nothing scores 0.03.

| Forecast | Labelled runs | Average precision | Warned | Quiet runs alarmed |
|---|---|---|---|---|
| Nothing changes | 0 | 0.53 | 92% | 31% |
| Logistic regression | 438 | 0.60 | 85% | 14% |
| Untrained, frozen | 438 | 0.56 ± 0.08 | 95% | 56% |
| Trained on labels | 438 | 0.70 ± 0.04 | 100% | 24% |
| Self-supervised, frozen | 438 | 0.57 ± 0.03 | 87% | 29% |
| Self-supervised, then fine-tuned | 438 | 0.70 ± 0.07 | 100% | 21% |
| Logistic regression | 44 | 0.56 | 85% | 12% |
| Trained on labels | 44 | 0.55 ± 0.10 | 95% | 31% |
| Self-supervised, frozen | 44 | 0.35 ± 0.05 | 41% | 10% |
| Self-supervised, then fine-tuned | 44 | 0.34 ± 0.06 | 49% | 17% |

**Head count per 4 m patch, 60 s ahead** (share of the variation explained)

| Forecast | Labelled runs | Gaps like training | New gaps |
|---|---|---|---|
| Nothing changes | 0 | 0.64 | 0.58 |
| Linear regression | 438 | 0.89 | 0.87 |
| Trained on labels | 438 | 0.96 | 0.96 |
| Self-supervised, frozen | 438 | 0.87 | 0.88 |
| Self-supervised, then fine-tuned | 438 | 0.97 | 0.96 |
| Linear regression | 44 | 0.85 | 0.84 |
| Trained on labels | 44 | 0.95 | 0.95 |
| Self-supervised, then fine-tuned | 44 | 0.95 | 0.95 |

**What this shows**

- **Crushes in the simulator can be forecast.** With all labels, both networks and logistic regression warned of all 21 crushes on the first test set.
- **Self-supervision did not help the warnings.** With all labels its gain over training on labels alone was 0.02 (-0.00 to 0.04). With 44 labels on new gaps it did worse, by 0.21 (0.09 to 0.29).
- **Networks clearly forecast head counts better than linear regression,** by 0.08 at 60 s with all labels. For crush warnings with all labels, the network trained on labels was only 0.04 ahead (-0.01 to 0.08), so that lead is not certain.
- **Warnings carry over poorly to new gap widths.** Crushes are still caught, but average precision drops and about one quiet run in five raises a false alarm.
- **The section 6 rule also failed.** Frozen summaries explained less than linear regression at 30 s (0.88 against 0.94) and 60 s (0.87 against 0.89). CTM has still not been tested.

**Limits**

- 21 and 13 test crushes are few. One crush is 5 or 8 percentage points of "warned".
- The false alarm rate drifts from the 5% set on validation runs, between 1% and 10%, so "warned" is not a like-for-like comparison. Average precision is.
- The 44 labelled runs are one fixed set. The ranges cover the choice of test runs, not the choice of labelled runs.
- Arrivals were again exact to the person.
- The fine-tuned model again had twice the training steps in total.

To repeat: `python -m crowdssl.report data/ssl-627` after the suite, at commit `72eae38`.

## 7. Order of work

1. ~~Train the version without the graph encoder, and check λ = 0.~~ Done, section 6a.
2. ~~Fix the two-way gap.~~ Done, and retrained on runs with crushes: section 6b.
3. Improve warnings, not only averages: train the readout on crowded patches directly.
4. Blur the arrivals to what train times could really tell us, and rerun.
5. Compare with CTM once it exists.
6. Generate more runs, plot error against number of runs, and try other sizes of z.
7. Add the graph encoder and compare.
8. Fine-tune on real data, once there is some.

## 8. For the commissioner

> "The computer watches thousands of simulated crowds and learns how crowds move. Then, given the crowd now and the trains due, it estimates where it will get dangerous in the next minute."

Say plainly that this has only been tried on simulated crowds in a plain corridor, that the only crushes it has predicted are the simulator's own, that it raises more false alarms in layouts it has not seen, and that the simple flow model comes first.

## 9. Still to decide

1. How far ahead a warning must be to be useful. 60 s may be too short for staff to act
2. How stairs enter the grid: a slope channel, or a separate grid for each level
3. How much synthetic data is needed. Plot error against 100, 300 and 1,000 runs instead of guessing
