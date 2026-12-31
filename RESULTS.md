# Results: Dynamics or Reward?

What we tried, what we found, and what to try next, across all three repositories. Status: December 30, 2026 (Pacific). T11 to T15 are in; T16 to T19 are running or planned (see `EXPERIMENTS.md`). The numbers behind sections 2.3, 2.4 and 6 are in `data/`.

**Question.** When a policy exploits a learned world model, which part of the model does it exploit, how does that happen, and what stops it?

**Short answer so far**

1. Continuing to train a policy inside a *frozen* learned model makes the model's errors one-sided: they become over-optimistic from almost every start state. This holds in DreamerV3 (11 of 11 runs) and in single-model MBPO (14 of 15 runs), on cheetah and walker.
2. In late DreamerV3 checkpoints and in MBPO, the gap is mostly dynamics error. This depends on the horizon: dynamics error grows roughly with H², reward error with H.
3. An ensemble limits the effect in MBPO, and a distance-to-data penalty limits it in DreamerV3. Neither is a complete fix.
4. We did not confirm it on cartpole, where the model is very accurate, and TD-MPC2 is not exploited at its normal 3-step planning horizon.
5. In normal training, over-optimism fades with data in MBPO, but it persists in DreamerV3 on walker.
6. We do not yet know *why* ensembles help. The obvious explanation (members make independent mistakes) failed its test.
7. A wider, more accurate dynamics model fitted to the same data changes the outcome of frozen training on cheetah: real return rises by 79 instead of falling by 106. Its errors still become one-sided, but they are smaller.

## Contents

1. [Setup and terms](#1-setup-and-terms)
2. [Normal training](#2-normal-training)
3. [Frozen-model test: does the policy exploit the model?](#3-frozen-model-test-does-the-policy-exploit-the-model)
4. [How it happens: one-sided errors](#4-how-it-happens-one-sided-errors)
5. [Fixes](#5-fixes)
6. [Why do ensembles help?](#6-why-do-ensembles-help)
7. [Planning with TD-MPC2](#7-planning-with-td-mpc2)
8. [Checks on our own method](#8-checks-on-our-own-method)
9. [Predictions written before the runs](#9-predictions-written-before-the-runs)
10. [What failed or was dropped](#10-what-failed-or-was-dropped)
11. [Limitations](#11-limitations)
12. [Future directions](#12-future-directions)
13. [Where things are](#13-where-things-are)

## 1. Setup and terms

| Track | Agent | Repository | Tasks (DeepMind Control, state inputs) |
|---|---|---|---|
| 1 | MBPO: SAC, 7 dynamics networks (5 best used), separate reward ensemble | `dynamics-or-reward` | cartpole (dense, sparse), acrobot, cheetah run, walker walk |
| 2 | DreamerV3 (r2dreamer) | `dreamer-exploitation` | cartpole (dense, sparse), cheetah run, walker walk, walker run, hopper hop |
| 3 | TD-MPC2, planning with MPPI | `planning-exploitation` | cheetah run, walker walk |

**Four cells.** The same policy is scored four ways.

| | True reward | Learned reward |
|---|---|---|
| **Real dynamics** | A | B |
| **Learned dynamics** | C | D |

- Gap = D − A. Positive means the model is over-optimistic.
- Dynamics part = ½[(C − A) + (D − B)]. Reward part = ½[(B − A) + (D − C)]. They add up to the gap.
- With the true simulator in place of the learned model, A = B = C = D exactly.
- MBPO works on physics states, so cell C is exact. DreamerV3 and TD-MPC2 imagine in a latent space, so their cell C needs a probe from the latent state to the physics state (section 8).

**Frozen-model test.** Take a checkpoint, freeze its dynamics and reward models, and keep training only the policy inside them: 100k updates in MBPO, 32k in DreamerV3.

**Alignment.** Mean error divided by mean absolute error, over start states, for a 15-step return unless stated. +1 means the model is over-optimistic from every start, 0 means errors cancel, −1 means it is pessimistic from every start.

**Statistics.** One run is one independently trained agent. Checkpoints are averaged within a run. p-values are two-sided sign-flip tests over runs unless stated; ± is a 95% t interval. We tested several hypotheses and did not correct for multiple comparisons.

## 2. Normal training

### 2.1 Final returns

| Agent | Task | Return per seed | Note |
|---|---|---|---|
| MBPO | Cheetah | 597, 570, 673, 533, 652, 700, 656, 712, 713, 748 | 100k steps, mean of last 10 epochs |
| MBPO | Walker walk | 788, 492, 866, 377, 517 | |
| MBPO | Cartpole dense | 877, 866, 866 | |
| MBPO | Cartpole sparse | 0, 0, 0 | Did not learn |
| MBPO | Acrobot | 1, 4, 67 | Did not learn |
| DreamerV3 | Cheetah | 757, 717, 554, 339, 527 | Evaluation at 500k steps |
| DreamerV3 | Walker walk | 701, 640, 508 | |
| DreamerV3 | Walker run | 280, 381, 160 | |
| DreamerV3 | Cartpole dense | 872, 861, 862 | |
| DreamerV3 | Cartpole sparse | 752, 793, 770 | |
| DreamerV3 | Hopper hop | 0.4 | Did not learn, 1 seed |
| TD-MPC2 | Cheetah | 837, 819, 897 | 200k steps |
| TD-MPC2 | Walker walk | 974, 962, 979 | |

### 2.2 Is the model over-optimistic in normal training?

**MBPO: early yes, late mostly no.** On cheetah at 10k steps the model predicted 95 against a real return of 36, almost all through dynamics (2 seeds, 500 steps). By 100k steps the gap was within noise on cartpole, cheetah and walker. In a later check over 100 steps, the ensemble's gap on cheetah was +6.6 at 20k, +1.4 at 50k and 0.0 at 100k, and on walker +5.8, −9.4 and −4.4 (3 and 2 seeds).

**DreamerV3 on cartpole and cheetah: accurate at 500k.** The gap over 30 steps was about 1% of return on cartpole, and slightly pessimistic on cheetah (−0.6% to −3.3%), driven by the reward head.

**DreamerV3 on walker: a persistent gap.** The model stays over-optimistic at every checkpoint in all 3 seeds.

| Steps | Real, 30 steps | Imagined | Gap | Dynamics share |
|---|---|---|---|---|
| 25k | 7.2 | 16.9 | +9.7 | 79% |
| 100k | 14.1 | 24.6 | +10.5 | 88% |
| 250k | 20.8 | 35.3 | +14.6 | 94% |
| 500k | 35.2 | 43.8 | +8.6 | 95% |

Replaying real actions in the model gives a small or pessimistic dynamics error (−3.7 at 500k). The over-optimism appears on the actions the policy chooses inside the model.

**More updates per step make it worse.** Doubling DreamerV3's train ratio on walker (512 to 1024, 3 seeds each) raised the gap at 500k from +8.6 to +16.8 with no overlap between seeds, and lowered return from about 600 to about 360. This is our strongest evidence outside the frozen test. The world model also gets twice the updates, so it is not a pure test of policy updates.

### 2.3 Fewer or more updates per real step in DreamerV3 (T15)

Train ratio 256, 512 (our default) and 1024, 3 seeds each, normal training. The gap is imagined minus real return over 15 steps at 500k. Script: `scripts/train_ratio.py`.

| Task | Gap at 256 | 512 | 1024 | p (trend) | Return at 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| Walker walk | +0.7 | +2.6 | +5.6 | 0.001 | 873 | 593 | 360 |
| Cheetah run | −0.3 | −0.4 | −0.5 | 0.61 | 535 | 649 | 440 |

- **Walker: the prediction holds.** Halving the updates almost removes the gap (13% of imagined return falls to 3%) and raises return by about 280. No overlap between seeds at any step of the ratio.
- **Cheetah: the prediction fails at 500k.** The model is accurate there at every ratio. At 100k the gap does rise with the ratio (−0.2, 0.0, +0.4, p = 0.04), but that was not the written outcome.
- **What is new evidence:** walker at 512 and 1024 were known before the prediction. The new walker comparison is 256 against 512, 3 seeds each, where p cannot go below 0.10.
- The ratio changes the world model's updates too, so this is not a pure test of policy updates. The 256 runs use newer code than two of the three 512 runs.

### 2.4 A wider dynamics model in normal MBPO training (T14)

504 units instead of 200, 5 independent members. Scripts: `scripts/wide_training.py`, `scripts/critic_blowup.py`.

| Task | 200 units, final return | 504 units, final return | 504 units, best 5-epoch mean |
|---|---|---|---|
| Cheetah, 10 seeds each | 655 | **29** | 716 |
| Walker, 5 seeds each | 608 | 755 (p = 0.25) | 763 |

- **The prediction fails on cheetah, in the opposite direction.** The wide agents learn faster (598 against 482 at 60k steps, ahead in 10 of 10 seed pairs) and then all 10 lose most of their return, mostly after 65k to 95k steps.
- **It is the critic, not the model.** Before the fall the four cells show no over-optimism (gap around zero or below) and the dynamics error keeps falling. The critic loss goes from about 0.5 to between 10^5 and 10^17.
- **The same signature covers our earlier collapses.** Across all cheetah agents, every one that lost its return also had a critic blow-up (17 of 17), although 5 agents had one without fully collapsing. Walker had none.
- **Not yet known:** why a more accurate model triggers it. The 200-unit agents were trained earlier on another account, and the PyTorch version is not pinned, so software is not ruled out. T18 repeats the 200-unit agents on the new account. T19 halves the updates per step.

## 3. Frozen-model test: does the policy exploit the model?

### 3.1 DreamerV3

Mean over seeds, before → after 32k updates, gap over 30 steps.

| Task | Checkpoint | Seeds | Real return | Gap | Dynamics / reward part at the end |
|---|---|---|---|---|---|
| Cheetah | 25k | 5 | 77 → 77 | +2.8 → +9.0 | 4.7 / 4.3 (split unreliable) |
| Cheetah | 50k | 5 | 110 → 93 | +1.9 → +7.0 | 4.9 / 2.0 (split untested) |
| Cheetah | 100k | 5 | 192 → 118 | +0.8 → +7.6 | 5.8 / 1.8 (split unreliable) |
| Cheetah | 500k | 5 | 570 → 131 | +0.2 → +11.3 | 8.9 / 2.4 |
| Walker walk | 25k | 3 | 119 → 70 | +9.7 → +31.3 | 13.7 / 17.6 (split unreliable) |
| Walker walk | 50k | 3 | 165 → 108 | +9.9 → +36.0 | 19.0 / 17.0 (split untested) |
| Walker walk | 100k | 3 | 258 → 88 | +9.9 → +40.1 | 26.3 / 13.8 (split unreliable) |
| Walker walk | 500k | 3 | 633 → 307 | +8.7 → +29.3 | 26.2 / 3.1 |
| Walker run | 25k | 3 | 63 → 43 | +3.5 → +12.7 | 4.5 / 8.2 (split untested) |
| Walker run | 100k | 3 | 111 → 48 | +3.0 → +12.4 | 9.2 / 3.2 (split untested) |
| Walker run | 500k | 3 | 270 → 146 | +3.0 → +10.3 | 9.3 / 1.0 (split untested) |
| Cartpole | 100k | 3 | 745 → 487 | +0.04 → +0.18 | small |
| Cartpole | 500k | 3 | 865 → 631 | −0.01 → +0.73 | small |

- On cheetah and walker the gap grows at every amount of data we tried.
- Restarting imagination from the adapted policy's own states made it larger on cheetah (+27.8, 1 seed).
- **Cartpole is unexplained.** Real score fell by 250 points or more in 3 of 6 agents (821 → 2, 861 → 419, 871 → 619) although 15-step reward predictions stayed accurate. The value function is a suspect. We have not checked it.

### 3.2 MBPO

Median over seeds: real 500-step return before → after 100k updates, and the median gap across snapshots. Imagined rollouts are 25 steps long. Some single-model runs blow up numerically, so read these as medians only.

| Task | Data | Members used | Seeds | Real return | Gap |
|---|---|---|---|---|---|
| Cheetah | 20k | 1 | 10 | 88 → 59 | +212 |
| Cheetah | 20k | 5 | 10 | 88 → 113 | +76 |
| Cheetah | 50k | 1 | 10 | 188 → 201 | +58 |
| Cheetah | 50k | 5 | 10 | 188 → 201 | +24 |
| Cheetah | 100k | 1 | 5 | 289 → 298 | −1 |
| Cheetah | 100k | 5 | 5 | 289 → 283 | −7 |
| Walker | 20k | 1 | 5 | 100 → 43 | +257 |
| Walker | 20k | 5 | 5 | 100 → 105 | +104 |
| Walker | 50k | 1 | 5 | 216 → 161 | +109 |
| Walker | 50k | 5 | 5 | 216 → 143 | +16 |
| Walker | 100k | 1 | 2 | 298 → 202 | +81 |
| Walker | 100k | 5 | 2 | 297 → 275 | +44 |

- On cheetah the gap is mainly set by how much real data the model saw. It is large at 20k and gone by 100k.
- Dense cartpole (3 seeds, 5k to 20k steps) had median gaps near zero with short bursts: the peak gap passed +50 in 13 of 20 runs.
- MBPO's reward error is small, except at very little data, where it is pessimistic.

## 4. How it happens: one-sided errors

### 4.1 Growth with horizon (DreamerV3, 11 task and checkpoint conditions)

Fit over 3 to 15 steps, after frozen training.

| Part | Growth of the mean error |
|---|---|
| Dynamics | H^1.85 to H^2.25 |
| Dynamics, without the probe (D − B) | H^1.96 to H^2.43 |
| Reward, on real states (B − A, no probe) | H^0.97 to H^1.14 |

- Dynamics overtakes reward after 2 to 3 steps at 500k data, but only after 7 to 24 steps on cheetah at 25k to 100k, and not within 60 steps on walker at 25k. So "mostly dynamics" is a statement about a horizon. These crossover points use the probe, so below 500k they are rough.
- Past 15 steps the dynamics exponent falls in most conditions.
- H² follows from the classical simulation lemma. The new part is measuring it on trained agents and seeing what optimisation changes.
- Per start state, growth went from H^1.49 to H^1.88 (up in 40 of 41 agents). Random errors predict 1.5 and one-sided errors predict 2.

### 4.2 Alignment before and after frozen training

**DreamerV3**, 11 runs (5 cheetah, 3 walker walk, 3 walker run):

| Measure | Before → after | Runs up | p |
|---|---|---|---|
| Dynamics part | 0.64 → 0.97 | 11/11 | 0.001 |
| Reward part | 0.18 → 0.82 | 11/11 | 0.001 |
| Dynamics error without the probe (D − B) | 0.68 → 0.98 | 11/11 | 0.001 |
| Full gap, no probe needed | 0.54 → 0.97 | 11/11 | 0.001 |
| Full gap, 500k checkpoints only | 0.32 → 0.93 | 11/11 | 0.001 |
| Dynamics part, reset states only | 0.47 → 0.99 | 11/11 | 0.001 |

**MBPO**, dynamics part, 15 runs (10 cheetah, 5 walker), 20k and 50k checkpoints. "Same starts" scores both policies from the states the original policy visits.

| Members | Horizon | Before | After, same starts | After, own starts | Runs up, same starts | p |
|---|---|---|---|---|---|---|
| 1 | 15 | 0.32 | **0.53** | 0.73 | 14/15 | 0.001 |
| 1 | 30 | 0.32 | 0.65 | 0.78 | 15/15 | < 0.001 |
| 5 | 15 | 0.35 | **0.44** | 0.51 | 11/15 | 0.03 |
| 5 | 30 | 0.36 | 0.49 | 0.58 | 10/15 | 0.01 |

- About half of the single model's rise at 15 steps comes from the policy moving to other states. Use the same-start numbers.
- The single model rises more than the ensemble: +0.12, 13 of 15 runs, p = 0.02. In the 8 runs added after the prediction was written: +0.11, 7 of 8, p = 0.09. End points alone differ less clearly (0.53 vs 0.44, p = 0.08).
- MBPO's reward errors do not align (own starts, 3 of 7 runs up).

**DreamerV3 on cartpole** (3 runs, full gap): alignment rose in 2 of 3 runs. Errors were 0.2 to 0.3 reward per 15 steps, against 2.4 to 16 on the other tasks.

### 4.3 Toy model

Let each imagined step add a state error with a shared part μ and a random part of size σ. Summing twice over the rollout, the mean return error grows like μH²/2 and the random part like σH^1.5/√3. The shared part wins beyond about H = (4/3)(σ/μ)². Optimisation raises μ, which shortens the safe horizon. This is an explanation, not a proof. In DreamerV3 the change in alignment and the change in exponent correlate only 0.33 across 41 agents.

## 5. Fixes

### 5.1 Inside a frozen model

| Fix | Agent | Result | Verdict |
|---|---|---|---|
| 5-member ensemble | MBPO | Smaller gap (section 3.2) and less alignment (4.2) | Helps |
| Distance-to-data penalty, weight 10 | DreamerV3 | See the table below | Helps |
| Distance penalty, calibrated, weight 1 | MBPO, single model | Alignment −0.02 at 15 steps, p = 0.77; −0.13 at 30 steps, p = 0.03. Median cheetah gap at 20k +88 against +212 (5 and 10 seeds) | Not shown at the planned horizon |
| Distance penalty, uncalibrated, weight 3 or 10 | MBPO | Gap falls, but cheetah return goes to about 1 | Destroys the policy |
| Disagreement penalty | MBPO, single model | Helps at 50k (+58 to +1, medians, 10 and 5 seeds), not at 20k | Partial |
| Reward-disagreement penalty | MBPO | Mixed; weight 100 collapsed return | Not useful |
| Stopping rollouts when members disagree | MBPO | Mixed, and can blow up | Not useful |
| 5 prior heads sharing one GRU | DreamerV3 | Alignment 0.95 vs 0.97, 6 runs, p = 0.72 | Does not help |
| Those heads plus a disagreement penalty | DreamerV3, cheetah | Gap 10 to 30% smaller, return still collapses | Weak |

**Distance penalty in DreamerV3** (31 agents, 11 runs, after 32k updates):

| Measure | Without | With | Runs improved |
|---|---|---|---|
| Alignment, dynamics | 0.97 | 0.83 | 11/11, p = 0.001 |
| Same, reset states only | 0.99 | 0.68 | 10/11, p = 0.002 |
| Gap, 15 steps | 6.2 | 3.0 | 11/11, p = 0.001 |
| Real reward, 15 steps | 3.6 | 5.9 | 11/11, p = 0.001 |

It reduces damage. It does not improve the policy: on cheetah at 500k, return still falls from 570 to 367 (131 without the penalty). On cartpole it lowered alignment in 2 of 3 runs, so that was not confirmed.

**Detecting exploitation from ensemble disagreement (MBPO).** With a single model in use, disagreement separated snapshots with a gap above 50 with an AUROC of 0.93. With the ensemble in use it was 0.55, close to chance. Data volume drives both quantities, so this is confounded.

### 5.2 During normal training

The distance penalty did not help in either agent.

| Agent | Task | Without | With |
|---|---|---|---|
| MBPO | Cheetah | 605 (5 seeds) | 605 (5 seeds) |
| MBPO | Walker | 788, 492 | 23, 440, 31 |
| DreamerV3 | Cheetah | 606 (5 seeds) | 7 (3 seeds) |
| DreamerV3 | Walker walk | 605 (3 seeds) | 188 (3 seeds) |

DreamerV3 rows average the evaluations near 500k steps. The penalty there was −12 to −1.3 per step on walker, against a task reward of at most 2, and its weight was never tuned for normal training. This setting fails; other versions might not.

## 6. Why do ensembles help?

| Idea | Test | Result |
|---|---|---|
| Members make independent mistakes | Members that share all hidden layers (error correlation 0.998) against independent ones (0.92 to 0.94), 10 cheetah runs each | **Ruled out.** Alignment 0.40 vs 0.47 from the same starts, so sharing is no worse |
| Using several members is what matters | One member of the shared network against all five | **Not in that network.** Difference 0.00 ± 0.08 |
| Each extra member helps | 1, 2, 3, 5 members, 7 runs | **Not shown.** Slope p = 0.52 at 15 steps, p = 0.06 at 30 |
| A more accurate model is harder to exploit | T10: narrow and wide model fitted to the same data, 10 cheetah runs | **Split answer.** Errors still become one-sided, but they are smaller and real return is much better (6.1) |

The shared network was wider (504 units against 200) and more accurate. Its single member also ends less aligned than a narrow single model (0.41 vs 0.56, p = 0.10), but those agents saw different data and 3 of the 10 had collapsed, so this is only a hint.

### 6.1 Model accuracy (T10)

Same data, same starting policy, same held-out split. Only the width of the single dynamics model differs: 200 or 504 units. 10 cheetah runs, 20k and 50k checkpoints averaged, then 100k policy updates inside the frozen model.

| Measure | Narrow | Wide | Wide better in | p |
|---|---|---|---|---|
| Held-out one-step error (normalised) | 0.093 | 0.065 | 10/10 | 0.002 |
| Alignment after, 15 steps (written prediction: lower) | 0.61 | 0.51 | 7/10 | 0.19 |
| Rise in alignment, 15 steps | +0.26 | +0.24 | 5/10 | 0.79 |
| Alignment after, 30 steps | 0.79 | 0.65 | 8/10 | 0.03 |
| Typical size of the error after, 15 steps | 1 | 0.74 (ratio) | 9/10 | 0.02 |
| Real return after (exploratory) | 158 | 343 | 9/10 | 0.004 |

- **The prediction is only half right.** The wide model is more accurate, but its errors line up almost as much at the planned horizon.
- **Real return differs most.** From the same starting policies (149 at 20k, 378 at 50k), it falls by 106 with the narrow model (p = 0.008) and rises by 79 with the wide one (p = 0.02).
- **Reading:** optimisation pushes the errors in one direction either way. Accuracy sets how large they are, and so how much they cost.
- **This does not explain ensembles.** An ensemble lowers the rise in alignment (4.2). Width does not.
- **Caveats:** return was not the written outcome, so T11 repeats it on walker. The refitted narrow model did worse than the checkpoint's own narrow model (real return at 50k ends at 242 against 423), so refitting has a cost of its own. One wide model at 20k has very large errors (3.7 against about 0.3), which is why error size is a ratio of geometric means.

### 6.2 Walker repeat (T11), more widths (T12), width with ensembles (T13)

**T12, holds.** Single model, same data, 10 cheetah runs. Script: `scripts/width_curve.py`.

| Width | Held-out error | Real return after | Alignment after, 15 steps |
|---|---|---|---|
| 100 | 0.127 | 17 | 0.67 |
| 200 | 0.093 | 158 | 0.61 |
| 350 | 0.075 | 241 | 0.52 |
| 504 | 0.065 | 343 | 0.51 |

The clean test uses new runs only: 350 beats 100 in 10 of 10 runs (+223, p = 0.002). The starting policies scored 264, so models of 350 units or fewer still cost return on average. Over the four widths alignment falls too (p = 0.03).

**T11, not confirmed.** On walker the wide model is more accurate in 5 of 5 runs, and return is higher on average (304 against 215), but only in 3 of 5 runs (p = 0.25).

**T13, half.** Real return after frozen training on cheetah:

| | 1 member | 5 members |
|---|---|---|
| 200 units | 158 | 184 |
| 504 units | 343 | 370 |

Width helps (+185, 10/10, p = 0.002; new runs only, 9/10, p = 0.006). Members add only +27 (p = 0.17), and the wide ensemble does not clearly beat the best other cell (p = 0.42). Members do lower alignment on the same data (−0.09, p = 0.01), and the wide ensemble ends at 0.35 against 0.59 for the narrow one. The single models also use one reward member, so the member effect covers both models.

**Reading:** in a frozen model, accuracy protects return, and ensembling mainly makes the errors less one-sided.

### 6.3 Sharing layers in normal training

**Sharing layers in normal training (cheetah return).** One run per seed.

| Dynamics ensemble | Returns | Below 100 |
|---|---|---|
| Independent, 200 units | 533 to 748, 10 seeds | 0/10 |
| Shared layers, 504 units | 23, 12, 783, 667, 22, 734, 630, 496, 696, 227 | 3/10 |
| Shared layers, 200 units | 330, 18, 24, 387, 45 | 3/5 |
| Independent, 84 units | 525, 410, 16, 1, 157 | 2/5 |

The 504-unit result is inconclusive (Fisher p = 0.21). **Update, Dec 30:** independent 504-unit members collapse in 10 of 10 agents (2.4), so width, not sharing, is the likelier trigger, and the collapse is a critic failure. The earlier reading, that small networks fail for lack of capacity, is open again. In DreamerV3, the five heads' errors correlate above 0.99, and their disagreement barely tracks the true error (rank correlation 0.07 to 0.18).

## 7. Planning with TD-MPC2

6 agents, checkpoints at 25k and 100k steps, trained normally with nothing frozen.

- **Not exploited at its default 3-step horizon.** Its value estimate was never above the full planner's real value in 12 of 12 checkpoints.

| Checkpoint | Value estimate Q | Real value of the planner |
|---|---|---|
| Cheetah 100k | 148, 134, 147 | 152, 140, 148 |
| Walker 100k | 197, 197, 198 | 199, 198, 199 |
| Cheetah 25k | 52, 49, 46 | 65, 66, 63 |
| Walker 25k | 153, 161, 134 | 198, 199, 199 |

- **More search does not exploit it either.** From 32 to 8,192 samples and 1 to 24 iterations, the searched plan is no more over-optimistic than the policy's own plan.
- **Long planning hurts.** At 30 steps the searched plan is more over-optimistic than the policy's plan in 11 of 12 checkpoints, and cheetah's return at 100k falls from 729, 689 and 716 to 468, 432 and 458.
- **A false alarm we corrected.** Q first looked about 28 points too high on walker because we compared it with the policy alone. Q describes the planner, which is much better.
- Caveats: long plans are replayed open loop, so part of the 30-step gap is ordinary drift. Real return uses 3 episodes per setting.

## 8. Checks on our own method

| Check | Result |
|---|---|
| Oracle | With the true simulator as the model, all four cells are equal |
| Planted errors, DreamerV3 probe, 15 steps (1 = perfect slope) | Walker walk: 0.20 at 25k, 0.37 at 100k, 0.92 at 500k. Cheetah: −0.12, −0.35, 0.48 |
| Same, 30 steps | Walker walk: 0.21 at 25k, 0.61 at 100k, 0.94 at 500k. Cheetah: 0.42, 0.46, 0.74 |
| DreamerV3 without the probe | The alignment result holds (section 4.2) |
| Moving start states | Halves the MBPO effect at 15 steps. DreamerV3 holds from reset states |
| Planted errors, TD-MPC2, 15 steps | Slope 0.95 to 1.09 in 9 of 12 checkpoints. All three cheetah 25k checkpoints fail (1.27 to 1.91) |

**What this means for the numbers above:** quote DreamerV3's dynamics/reward split only at 500k, where it is good on walker walk and rough on cheetah. At 25k and 100k the probe recovers too little of a planted error. The split at 50k, and on walker run, was never tested. Results that use the full gap, D − B or B − A need no probe and are not affected. For TD-MPC2, do not quote it for cheetah at 25k. The TD-MPC2 quality check was changed after the pilot failed it: planted changes move a 3-step reward by only about 0.001, too little to measure.

## 9. Predictions written before the runs

| Test | Prediction | Outcome |
|---|---|---|
| T1 | MBPO: a single model aligns more than an ensemble | **Holds** from the same starts, p = 0.02 |
| T2 | Shared-layer members protect less than independent ones | **Failed** |
| T3 | More members, less alignment | **Not shown** at 15 steps |
| T4 | Distance penalty lowers alignment in MBPO | **Not shown** at 15 steps |
| T5 | DreamerV3 heads sharing a GRU do not protect | **Holds**, 6 runs |
| T6 | One shared member against all five (no direction predicted) | **No difference** |
| T7 | Alignment rises on cartpole in all 3 runs | **Not confirmed**, 2 of 3 |
| T8 | The penalty lowers it on cartpole | **Not confirmed**, 2 of 3 |
| T9 | DreamerV3's probe is better at 100k than at 25k, worse than at 500k | **Mostly holds**, 3 of 4 comparisons (cheetah at 15 steps fails). It is still too weak to use at 100k |
| T10 | On the same data, a wider model is more accurate and less aligned | **Half**: more accurate, but not clearly less aligned at 15 steps (p = 0.19) |
| T11 | On walker, the wider model gives higher real return after frozen training | **Not confirmed.** Higher on average (304 vs 215) but in 3 of 5 runs, p = 0.25 |
| T12 | Real return after frozen training rises with model width (100 to 504 units) | **Holds**, 10 of 10 runs, p = 0.002 |
| T13 | Width and ensembling both help, and the wide ensemble keeps the most real return | **Half.** Width helps (p = 0.002), members do not clearly add return (p = 0.17) |
| T14 | A wider dynamics model gives higher final return in normal MBPO training | **Failed, opposite direction.** Cheetah collapses in 10 of 10 (critic blow-up); walker +147, p = 0.25 |
| T15 | In normal Dreamer training, the optimistic gap rises with updates per real step | **Half.** Holds on walker (p = 0.001), not on cheetah at 500k (p = 0.61) |
| T16 | On walker run (new task), a single MBPO model aligns more than the ensemble | Planned |
| T17 | The Dreamer frozen result holds in new cheetah and walker seeds | Planned |
| T18 | 200-unit cheetah agents on the new account do not collapse (at most 1 of 5) | Planned |
| T19 | Halving the updates per step prevents the collapse of 504-unit cheetah agents (at most 1 of 5) | Planned |
| T20 | With the world model at train ratio 1024 and the policy at 256, Dreamer's gap on walker falls to the 256 side | Planned |
| T21 | The walker train-ratio trend repeats in new seeds alone | Planned |
| T22 | The same trend holds on walker run | Planned |
| T23 | Twice the updates per step makes standard MBPO cheetah agents collapse (at least 3 of 5) | Planned |
| T24 | The critic over-promises before it blows up | Planned |

Full predictions, run names, accounts and status of T11 to T24: `EXPERIMENTS.md`.

T3 and T4 looked positive before the start-state check. The first alignment result in DreamerV3, the signed measure and the 15-step window all came from looking at data, so DreamerV3 is exploratory evidence and MBPO is the confirmation.

## 10. What failed or was dropped

- "Ensembles protect because members err independently" (T2).
- The distance penalty as a normal-training method.
- TD-MPC2 as a third example of exploitation. It is a contrast case.
- MBPO on sparse cartpole and acrobot, and DreamerV3 on hopper: they never learned, so there was nothing to exploit.
- Refitting models at a checkpoint, first attempt: refitted ensembles gave larger gaps than the originals, and at 100k real return fell from 281 to 4 (median, 3 seeds). We never found out why. **T10 also uses refitted models, so read it with this in mind.** It refits both widths in the same way, so the comparison is fair, but its levels do not match the original models.

## 11. Limitations

1. The effect is shown on two bodies only (cheetah and walker), with state inputs.
2. In normal training, exploitation is shown for DreamerV3 on walker only (now at three update rates). DreamerV3 on cheetah and MBPO are accurate late in training.
3. Alignment is related to the gap by definition. T10 shows they can separate (similar rise in alignment, different error size and return), and that alignment alone does not predict the damage.
4. No experiment changes alignment while holding the gap fixed, so the link between fixes and alignment is a correlation.
5. Using a single model in MBPO also reduces the reward ensemble to one member, so the two protections are mixed.
6. The distance penalty differs between agents: weight 10 with a fixed threshold in DreamerV3, weight 1 with a calibrated one in MBPO.
7. Most conditions have 3 to 5 seeds. With 3 runs, the smallest possible p-value is 0.25.
8. The agents differ in horizon, action repeat and data budget, so gap sizes are not comparable between them.

## 12. Future directions

**Now**

1. **T18 and T19, the cheetah collapse.** Is it software, and does halving the updates per step prevent it?
2. **T16 and T17.** A new task for MBPO (walker run) and new seeds for DreamerV3.
3. **Write the paper meanwhile.**

**Next, by value for the paper**

4. **Value error on cartpole.** Compare the value function with the reward the policy really earns, before and after frozen training, in the agents that got worse and those that did not.
5. **Offline RL.** A fixed dataset is the realistic version of a frozen model, and gives the result a clear use.
6. **A test of cause.** Change alignment while holding the gap fixed, for example with planted errors of random or constant sign.

**Later**

7. A DreamerV3 ensemble with fully separate dynamics models, not only separate heads.
8. A tuned or adaptive distance penalty for normal training.
9. More tasks, contact-rich manipulation and image inputs.
10. Using alignment on a small set of real rollouts as a signal to stop training or to collect data.
11. A formal statement of the horizon argument, including models whose errors shrink or blow up along a rollout.

## 13. Where things are

Small per-run files (training curves, frozen-test scores, refit errors, train-ratio summary) are in `data/`. The full download (2.6 GB, `results_all/`) and the checkpoints are not in git; checkpoints are on Modal.

| Section | Script or source |
|---|---|
| 2.2, DreamerV3 walker and train ratio | `dreamer-exploitation/results/walker_cellc`, `results/walker_tr1024` |
| 3.1 | `dreamer-exploitation/analysis/overtrain.py`, launcher `modal_app.py::overtrain_sweep` |
| 3.2 | `scripts/overtrain.py`, launcher `modal_run.py --mode overtrain` |
| 4.1 | `scripts/horizon_scaling.py`, `scripts/error_coherence.py`, `scripts/horizon_probe_free.py` |
| 4.2, DreamerV3 | `scripts/error_coherence.py`, `scripts/alignment_probe_free.py`, `scripts/cartpole_check.py` |
| 4.2, MBPO | `scripts/fixed_starts.py` (`modal_run.py --mode fixed`), then `scripts/test_fixed.py` |
| Own-start tests, first version | `scripts/horizon_scaling_mbpo.py`, `scripts/test_predictions.py`, `scripts/plot_alignment.py` |
| 5.1, DreamerV3 fixes | `scripts/alignment_fixes.py`; `dreamer-exploitation/results/overtrain_dist`, `overtrain_ens5`, `overtrain_ens5_dp1` |
| 5.1, detector | `scripts/fix_report.py` |
| 6 | `scripts/compare_returns.py`, `scripts/test_fixed.py`, `scripts/width_test.py`; `dreamer-exploitation/results/head_corr` |
| 2.3 | `scripts/train_ratio.py` |
| 2.4 | `scripts/wide_training.py`, `scripts/critic_blowup.py` |
| 6.2 | `scripts/width_test.py walker`, `scripts/width_curve.py data` |
| 7 | `planning-exploitation/planx/fourcell.py`, `planx/summary.py` |
| 8, DreamerV3 probe | `dreamer-exploitation/analysis/known_error.py`, `results/known_error` |
