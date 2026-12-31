# Experiment registry

Every experiment, on which account, with which run names, what we predicted and where it stands. Update this file **before** launching and again when results arrive. Results themselves are in `RESULTS.md`. Every launch is logged in `launch_log.csv` and every download in `sync_log.csv`. `scripts/sync_results.py` prints any run on Modal whose name is not in this file.

## Accounts

| Name here | Modal profile | What it owns |
|---|---|---|
| barath | `bbasavar` | MBPO checkpoints (cheetah s0-9, walker s0-4) |
| yousha | `yousha` | DreamerV3 checkpoints (walker walk, walker run, cheetah, cartpole) |
| friend | `friend` (workspace `adarshra`) | New agents trained from scratch |

Checkpoints stay on the account that trained them, so follow-up jobs must run on the same account.

## Current round (T11 to T17 written Dec 29, 2026, before launch)

Main horizon is 15 steps. One trained agent counts as one run. Every outcome is reported, whatever it is.

| Test | Question | Prediction and main outcome | Runs | Account, stage | Status |
|---|---|---|---|---|---|
| T11 | Does a wider dynamics model limit the damage on walker too? | Real return after frozen training is higher with 504 units than with 200 | walker s0-4, 20k and 50k, `hz_rf200`, `hz_rf504` | barath, launched by hand, then 2 | done: not confirmed (3 of 5 runs, p = 0.25) |
| T12 | Is there a smooth curve from model size to damage? | Real return after frozen training rises with width. Clean test: 350 units beats 100, since 200 and 504 were already known | cheetah s0-9, 20k and 50k, `hz_rf100`, `hz_rf350` | barath 1, then 2 | done: holds (p = 0.002) |
| T13 | Do model size and ensembling add up? | Both effects are positive, and the wide 5-member ensemble has the highest real return. Clean test: wide beats narrow with 5 members | cheetah s0-9, 20k and 50k, `hz_rf200e`, `hz_rf504e` | barath 1, then 2 | done: half (width yes, members unclear) |
| T14 | Does the wider model help **normal** MBPO training? | Higher final return on cheetah, 10 seeds against 10. Walker (5 against 5) is secondary | `cheetahwide` s0-9, `walkerwide` s0-4 | friend 1 | done: failed on cheetah, critic blow-up in 10 of 10 |
| T15 | Do more updates per real step cause more exploitation in **normal** Dreamer training? | The optimistic gap (D - A) at 500k rises with train ratio, 256 < 512 < 1024, on both tasks. Walker 512 and 1024 were already known, so walker 256 and all of cheetah are the new evidence. Secondary: return falls at 1024 | `dmc_walker_walk_tr256`, `dmc_cheetah_run_tr256`, `dmc_cheetah_run_tr1024`, s0-2 each; baselines `dmc_walker_walk`, `dmc_cheetah_run`, `dmc_walker_walk_tr1024` | yousha 1, then 2 | done: holds on walker, not on cheetah |
| T16 | Does the MBPO frozen-model result hold on a task we have never used? | On walker run, alignment rises more with a single model than with the ensemble, from the same starts | `walkerrun` s0-4, 20k and 50k, `hz_single`, `hz_ens` | friend 1, 2, 3 | trained (s4 still finishing Dec 30); frozen tests to launch |
| T17 | Does the Dreamer result hold in new seeds? | Alignment of D - B at 15 steps ends higher than it started in at least 11 of 12 new agent and checkpoint pairs | `dmc_walker_walk` and `dmc_cheetah_run` s3-4, 25k, 100k, 500k | friend 1, 2 | trained; frozen tests to launch |
| T18 | Is the cheetah collapse in T14 caused by the new account or its software? | No: at most 1 of 5 agents with the standard 200 units collapses there (written Dec 30) | `cheetahctl` s0-4 | friend 4 | to launch |
| T19 | Do fewer updates per real step prevent the collapse? | Yes: at most 1 of 5 agents with 504 units and 5 instead of 10 updates per step collapses (written Dec 30) | `cheetahwidelow` s0-4 | friend 4 | to launch |
| T20 | **Is it the policy or the world model?** The train ratio changes both | World model at ratio 1024, actor and critic at 256: the gap at 500k falls below the midpoint between the 256 agents (+0.7) and the 1024 agents (+5.6). If it stays near +5.6, "the policy searches too hard" is wrong | `dmc_walker_walk_wm1024ac256` s0-4 | yousha 3, then 4 | to launch |
| T21 | Does the walker train-ratio result (T15) repeat in seeds nobody has seen? | Gap at 500k rises 256 < 512 < 1024 in seeds 3-4 alone, and return falls | `dmc_walker_walk_tr256`, `dmc_walker_walk_tr1024` s3-4 (yousha); `dmc_walker_walk` s3-4 (friend) | yousha 3, 4; friend 7 | to launch |
| T22 | Does it hold on a third task? | Same trend on walker run | `dmc_walker_run`, `dmc_walker_run_tr256`, `dmc_walker_run_tr1024` s3-5 | friend 6, then 7 | to launch |
| T23 | Do more updates per step break the standard MBPO cheetah agent? | With 20 instead of 10 updates per step, at least 3 of 5 agents collapse (0 of 10 do at 10) | `cheetahhigh` s0-4 | barath 3 | to launch |
| T24 | Does the critic promise too much before it blows up? | At the last checkpoint before the critic loss passes 10, the wide agents' critic over-promises more than the same-seed standard agent's at the same step, 10 pairs | `cheetahwide`, `cheetah` s0-9; also `cheetahshw`, `walkerwide`, `walker` | barath 3, friend 8 | to launch |

**T17 change, Dec 30, before any frozen result:** cheetah seeds 3 and 4 already existed on yousha's account. The friend copies are separate trainings with different curves, but they share the seed number, so seeds 5 and 6 are added (friend 4, then 5). The prediction becomes at least 16 of 18 pairs, and is also reported without cheetah 3 and 4.

**T18 to T24 were written on Dec 30, before their launch.** T20 uses a new option in the Dreamer code (`model.ac_every`, off by default): actor, critic and slow critic are updated on every 4th update only. Tested: with the option off, six updates give exactly the same weights as the old code.

**Known weak points, written before launch:** the reward model has 1 member in the single tests and 5 in the ensemble tests, so T13's member effect covers both models. In T15 the ratio changes how often the world model and the policy are updated, not the policy alone. T16 has 5 runs, so its smallest possible p-value is 0.06. If the walker run agents do not learn, T16 is reported as uninformative. Seven tests at once make a chance success likely: judge them together, and do not lead the paper with a single p-value near 0.05.

## Launch and collect

```
bash scripts/launch_parallel.sh <barath|yousha|friend> <stage>
MODAL_PROFILE=<profile> python3 scripts/sync_results.py
```

| Test | Analysis |
|---|---|
| T11 | `python3 scripts/width_test.py walker` |
| T12, T13 | `python3 scripts/width_curve.py` |
| T14, T18, T19 | `python3 scripts/wide_training.py`, `python3 scripts/critic_blowup.py` |
| T15 | `python3 scripts/train_ratio.py` |
| T16 | `python3 scripts/test_fixed.py results_dec23/fixed_starts walkerrun_` |
| T20, T21, T22 | `python3 scripts/train_ratio.py` (to extend with the new runs) |
| T24 | `value_check/*.csv` from `scripts/value_check.py` |
| T17 | `python3 scripts/alignment_probe_free.py` (needs the new seeds added to its input folders) |

## Finished

| Tests | Run names | Account |
|---|---|---|
| Normal MBPO training | `dense`, `sparse`, `acrobot`, `cheetah`, `walker`, `hopper` | barath |
| Shared-layer ensembles in training | `cheetahsh`, `cheetahshw` | barath |
| Distance penalty in training | `cheetahdpen`, `walkerdpen` | barath |
| T1 to T4, T6, T10 (frozen MBPO) | `hz_single`, `hz_ens`, `hz_el2`, `hz_el3`, `hz_dist`, `hz_shared`, `hz_shsingle`, `hz_rf200`, `hz_rf504` | barath |
| Normal Dreamer training | `dmc_cartpole_swingup`, `dmc_cartpole_swingup_sparse`, `dmc_cheetah_run`, `dmc_walker_walk`, `dmc_walker_run`, `dmc_hopper_hop` | yousha |
| Dreamer with 5 heads (T5) | `dmc_cheetah_run_ens5`, `dmc_walker_walk_ens5` | yousha |
| Dreamer, train ratio 1024 | `dmc_walker_walk_tr1024` | yousha |

T7 and T8 (cartpole) and T9 (planted errors at 100k) reuse the Dreamer checkpoints above. Definitions and outcomes of T1 to T10 are in `RESULTS.md`, section 9. The first sync may list a few older pilot names that are not here: add them.
