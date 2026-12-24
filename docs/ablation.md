# Which part of the driver made the biggest difference?

We ran the same 54 simulated starts with different parts switched on and off. **LanePreview and its steering controller passed 41 runs on their own.** Adding the v9 policy brought that to 42. Using the online planner instead gave 39.

This experiment used a separate visual network. The later [B+ controller](geometry_world.md) shares its encoder. Here, “preview” means the entire combination of visual estimates, obstacle tracking and Pure Pursuit steering.

![Success with and without preview](../results/ablation/preview.png)

## What happens when we change how the car drives?

The policy picks an action directly. Model Predictive Path Integral control (MPPI) tries many sequences and executes the first action of the selected plan. Both use the same [v9 weights](../weights/obstag_v2_candidate_128.pt). The policy-only path still uses an encoder trained alongside the world model.

| Controller | Passes / 54 | Success | Crashes | Exits (heading) | Mean m | Median ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Policy | 17 | 31.48% | 6 | 29 (22) | 7.18 | 18.8 |
| MPPI | 12 | 22.22% | 23 | 14 (10) | 7.74 | 256.1 |
| Preview alone | 41 | 75.93% | 1 | 2 (0) | 12.13 | 11.2 |
| Policy + preview | **42** | **77.78%** | **0** | 2 (0) | 12.16 | 20.1 |
| MPPI + preview | 39 | 72.22% | 1 | 3 (0) | 12.01 | 218.6 |

Exits include lane departures, invalid simulator poses and excessive heading error. Parentheses count the heading cases. Timings are local CPU observations during concurrent runs, including detection and control but excluding simulation steps and communication. We took the median of episode medians.

| Paired change | Gained passes | Lost passes | Change in points | 95% interval |
|---|---:|---:|---:|---:|
| Add preview to policy | 27 | 2 | +46.30 | +31.48 to +61.11 |
| Add preview to MPPI | 27 | 0 | +50.00 | +37.04 to +62.96 |
| Policy → MPPI without preview | 5 | 10 | −9.26 | −22.22 to +3.70 |
| Policy → MPPI with preview | 0 | 3 | −5.56 | −11.11 to 0.00 |
| Add policy to preview | 2 | 1 | +1.85 | −3.70 to +7.41 |
| Add MPPI to preview | 1 | 3 | −3.70 | −9.26 to +1.85 |

These changes have different starting points, so they cannot be added together.

- **Preview** increased mean travel by 4.99 m for the policy. Crashes fell from six to zero, heading failures from 22 to zero and mean absolute steering change per frame from 0.0414 to 0.0183. Smoother steering coincided with fewer heading failures.
- **Planning** without preview prevented 15 exits but added 17 crashes. Crashes per 100 m rose from 1.55 to 5.50. With preview, the three extra failures were a crash on `ETH_large_loop` 1901, an unfinished stop on `udem1_empty` 783 and an exit on that map at 1983. Both planning intervals include zero.
- **Adding the policy** to preview gained `ETH_large_loop` 1901 and `4way` 1901 but lost `udem1_empty` 742 to a lane exit. The net gain was one run. Zero crashes in this sample cannot guarantee safe driving.

![Changes in paired success rates and their intervals](../results/ablation/effects.png)

## Does training a world model help the policy?

We trained 12 new models from scratch. Each row combines seeds 31, 67 and 103 at the same 54 starts. To isolate the training change, compare `free` with `wm`. Behavior cloning (BC) and Soft Actor-Critic (SAC) use other objectives.

| Training | Passes without preview | Crashes | Exits | Mean m | Passes with preview | Crashes | Exits | Mean m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BC | 0/162 | 94 | 61 | 3.15 | 123/162 | 1 | 8 | 12.02 |
| Fixed-replay SAC | 0/162 | 11 | 151 | 0.69 | 104/162 | 32 | 9 | 10.16 |
| `free` | 2/162 | 118 | 35 | 3.67 | 122/162 | 1 | 8 | 12.06 |
| `wm` | 1/162 | 51 | 110 | 2.04 | 122/162 | 1 | 8 | 12.07 |

Without preview, `free` passed 0, 2 and 0 runs by seed. `wm` passed 0, 0 and 1. The difference was −0.62 percentage points (−2.47 to +1.23). Both were near the floor. Although there were 67 fewer crashes, 69 crashes turned into exits or heading failures. Combined events rose from 153 to 161 and mean distance fell by 1.62 m. Ending a run early can hide collision risk.

With preview, both passed 42, 40 and 40. Every matched pass, crash and exit flag agreed. Trajectories still differed by 0.013 m on average in favor of `wm`. Preview takes over most steering and can mask policy weaknesses, though SAC still crashed 32 times.

This short offline experiment found no clear success benefit from dynamics training. It cannot tell us what would have happened if we had repeated the full v9 curriculum without it. The [frozen encoder experiment](frozen_and_signs.md) tests what each network learned more directly.

## What exactly did we switch?

- [MPPI settings](../configs/v82_overlay.yaml) use the policy as a prior, three dynamics models, predicted rewards, risks and terminal values. Each decision samples 128 sequences over eight steps for four rounds.
- [LanePreview](../weights/lane_preview_64.pt) reads one 64 × 64 frame. [LaneRecovery](../models/lane_recovery.py) tracks obstacle distance and shifts targets at 0.19 and 0.31 m. The original controller supplies speed, a steering adjustment capped at ±0.072 and optional MPPI emergency braking. Standalone `pursuit` skips TD-MPC2, sets the input to 0.65 (nominal straight speed 0.716) and drops that adjustment. It still uses a learned network.
- In the [training update](../models/risk_tdmpc2.py), `wm` rolls forward predicted states and learns consistency, reward and risk. `free` takes detached encodings of observed next frames. This also changes how gradients reach the encoder. Both keep value targets, auxiliary labels, imitation and Lagrange updates.
- BC fits weighted expert actions. SAC uses twin critics, entropy weight 0.03 and reward minus 0.5 times cost, without demonstrations as targets, online interaction or specialized offline regularization.

## How we matched the runs

[Collection](../scripts/collect_ablation.py) recorded 4,800 transitions each on `loop_empty`, `ETHZ_loop`, `zigzag_dists`, `4way` and `udem1_empty`. A noisy PID controller drove among random static obstacles and signs. Clean PID commands supplied labels. The last episode per map supplied 486 validation transitions, leaving 23,514 for training. Stacks never crossed resets. Two town maps overlap evaluation and some scenes informed v9 tuning.

[Training](../scripts/train_ablation.py) used 2,000 MPS updates, batches of 16 and three-step sequences. Hashes matched the initial encoder, policy, data and sampling order within each seed. We kept each final model. The pretrained v9 and preview weights were outside this budget.

Six maps used starts 701, 742, 783, 1901, 1942, 1983, 2601, 2642 and 2683. Every controller kept sign rules, red-line braking, turn limits and command clipping. This differs from the [older baseline](lane_recovery.md). [Scoring](../scripts/benchmark_metrics.py) requires a lap, an overtake, a STOP and a red-line stop in town. Collisions, exits, violations and outstanding stops fail a run.

The [report](../scripts/report_ablation.py) checked all 29 × 54 = 1,566 runs. Both v9 preview arms reproduced all 108 archived outcomes, poses, distances, events and step counts. The 10,000 bootstrap samples resample starts within each map, keeping seeds together. These intervals reflect 54 starts on fixed maps. A zero-width interval cannot establish equivalence.

Of the policy + preview driver's 12 failures, two were exits, one ended during a stop and nine lacked a completed STOP. Six had no detections. Three on `4way` had 30, 27 and 51 detected frames. That distinction led to the [sign audit](frozen_and_signs.md).

[Episodes](../results/ablation/episodes.csv) · [Summary](../results/ablation/summary.csv) · [Maps](../results/ablation/by_map.csv) · [Seeds](../results/ablation/by_seed.csv) · [Contrasts](../results/ablation/contrasts.csv) · [Training](../results/ablation/training.json) · [Weights](../weights/ablation/) · [Preview PDF](../results/ablation/preview.pdf) · [Effects PDF](../results/ablation/effects.pdf)

## Reproduce the results

Rebuild tables and plots from the archive without a simulator.

```bash
python -m unittest discover -s tests
python -m scripts.report_ablation
python -m scripts.plot_ablation
```

To drive with the supplied weights, use the [simulation environment](experiment_audit.md) and local ARM64 image `duckietown-daffy-m4:v6`. One process runs per map. Completed batches resume after validation. Use fresh directories for changed experiments.

```bash
ABLATION_WEIGHTS=weights/ablation ABLATION_OUT=runs/recheck bash scripts/run_ablation.sh
python -m scripts.report_ablation --source runs/recheck --weights weights/ablation --output runs/tables
python -m scripts.plot_ablation runs/tables
```

For retraining, first collect under Xvfb with gym-duckietown, then run the training steps on the host. The 1.1 GiB replay and Docker image are separate dependencies. Rendering, PyTorch and hardware can affect reproducibility.

```bash
for name in loop_empty ETHZ_loop zigzag_dists 4way udem1_empty; do
  python -m scripts.collect_ablation "$name"
done
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m scripts.train_ablation --device mps --out runs/retrain/weights
ABLATION_WEIGHTS=runs/retrain/weights ABLATION_OUT=runs/retrain/eval bash scripts/run_ablation.sh
python -m scripts.report_ablation --source runs/retrain/eval --weights runs/retrain/weights --output runs/retrain/results
python -m scripts.plot_ablation runs/retrain/results
```
