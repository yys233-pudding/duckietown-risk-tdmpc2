# How the car finds its lane again after passing an obstacle

In the [earlier experiment](experiment_audit.md), the car often avoided a collision only to drift off the road. We kept the [TD-MPC2 checkpoint](../weights/obstag_v2_candidate_128.pt) frozen and trained a separate visual network to estimate where the lane goes next. We also changed steering, red-line braking and speed control during restricted turns.

On six simulated maps this raised passes from **21/108 to 81/108** and cut crashes from 30 to one. The scoring rules and original robot defaults stayed the same.

![Paired outcomes across all three sets](../results/lane/pooled/comparison.png)

| Controller | Passes | Crashes | Exits including heading | Heading alone | Line violations |
|---|---:|---:|---:|---:|---:|
| Previous policy | 12/54 | 5 | 35 | 25 | 3 |
| Policy with recovery | 42/54 | 0 | 2 | 0 | 0 |
| Previous MPPI | 9/54 | 25 | 16 | 9 | 8 |
| MPPI with recovery | 39/54 | 1 | 3 | 0 | 0 |
| Previous total | 21/108 | 30 | 51 | 34 | 11 |
| Final total | 81/108 | 1 | 5 | 0 | 0 |

[All pairs](../results/lane/pooled/pairs.csv) · [By map and mode](../results/lane/pooled/summary.csv) · [Final set](../results/lane/final/pairs.csv) · [Reruns](../results/lane/pooled/rerun/) · [Preview weights](../weights/lane_preview_64.pt)

Each mode drove the same 54 starts. In 62 pairs a failure became a pass, 19 passed twice and 25 failed twice. Two policy runs regressed on `small_loop` at 783 and 1901. The sole remaining crash also occurred in the baseline. Total distance grew from 705.37 to 1,305.28 m.

## What went wrong before?

We replayed the original 36 episodes, matching archived fields except detection timing. We recorded the last 16 frames of road segment, pose errors, obstacle distance, signs and requested versus executed commands. [Failure records](../results/lane/baseline/failures.csv) describe the end state. A task left unfinished by an early exit may be a consequence of that exit.

| Termination | Runs | What we saw |
|---|---:|---|
| Heading error over 1.2 radians (about 69°) | 11 | Eight ended on bends. In nine, the final six steering commands had the opposite sign to the heading error, tending to increase the deviation. The road tangent also changes on bends. |
| Right offset above 0.13 m | 5 | All ended at T-junctions. Three final readings jumped by over 0.11 m. None crossed the left limit of −0.34 m. |
| Simulator ended without a distance collision | 2 | On `Montreal_loop` 742 and 783 a right-turn rule capped left steering at +0.08 during the last 16 frames. |

Only three of those 18 runs recorded a nearby obstacle within 0.35 m during the final window. Increasing the close-range collision penalty alone would miss most of them.

![Examples of the last steering commands before failure](../results/lane/failure_examples.png)

On `Caltech_loop01` 742, the car was 0.19 m left with a −1.16 rad heading error and still commanded a +0.46 left turn. Start 701 looked similar. Another issue was the lane reference itself. The simulator’s `closest_curve_point` selects curves by heading. Two runs each on `4way` and `small_loop` showed roughly 3 rad jumps. On `4way` MPPI 701 the offset jumped from −0.152 to +0.158 m. A curve switch can cause such readings. We counted all flags as failures but cannot infer that each was actual wrong-way driving.

A [straight-line check](../results/lane/dynamics.txt) measured +0.001121 m offset change after 0.013955 m travel at +0.0804 rad. The training cost now uses `d + 0.40 v sin(phi)`. Only future training uses this correction. The frozen model could not benefit from it here.

## How we taught the car to look ahead

[Data generation](../scripts/lane_data.py) sampled 60 layouts per map and 120 frames per layout on `loop_empty`, `ETHZ_loop`, `zigzag_dists`, `4way` and `udem1_empty`. We varied heading and offset, resized 480 × 480 images to 64 × 64 and labeled obstacles in each directed lane using an approximate viewing cone. Holding out six layouts per map gave 32,400 training and 3,600 validation frames. The four evaluation loops were absent from training. The two towns were present.

[LanePreview](../models/lane_recovery.py) estimates lateral offset, heading, three target positions and tangents, plus obstacle occupancy and distance on each side. [Training](../scripts/train_lane.py) used AdamW on MPS for 32 epochs of 254 updates. Epoch 31 had the best combined validation score. At 19, 31 and 44 cm ahead, mean lateral errors were 5.4, 6.2 and 8.4 mm. For obstacles 18–68 cm away, distance error averaged 2.04 cm. At threshold 0.5 the miss rate was 3.30% and the false-positive rate 0.33%. These are single-frame checks.

![Validation errors by epoch](../results/lane/training.png)

Pure Pursuit steers toward the first two points. Repeated observations tell the controller when to shift left. It uses the previous speed command to estimate the remaining gap once an obstacle disappears, then returns early and damps excessive heading changes. The policy or MPPI contributes speed and a small steering correction. Emergency caps and sign overrides stay active. Red-line braking shares the image threshold and timer with the environment, so red objects can interfere.

On development seeds 300 and 341, the first two-lane version passed 5/12 with two exits. Revised passing, recovery and speed gave 7/12 without crashes or exits. A sharper-turn variant crashed three times and was discarded. One fixed controller ran across all maps and starts.

## Which changes helped?

We first introduced preview and braking together. Each row covers 36 runs.

| Starts | Version | Passes | Crashes | Exits | Heading | Violations | Total m |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Previous | 6 | 9 | 18 | 11 | 4 | 232.97 |
| Original | Preview | 21 | 0 | 6 | 0 | 0 | 395.45 |
| Additional | Previous | 8 | 11 | 14 | 9 | 3 | 237.13 |
| Additional | Preview | 20 | 1 | 5 | 0 | 0 | 404.22 |

Across 72 pairs there were 30 gains and three losses. The remaining crash occurred on `ETH_large_loop` MPPI 1901 after 1.50 laps. The return target narrowed too early on the second approach, leaving about −0.138 m offset.

[Original pairs](../results/lane/pairs.csv) · [Additional pairs](../results/lane/holdout/pairs.csv) · [Additional plot](../results/lane/holdout/comparison.png)

![Original paired comparison](../results/lane/comparison.png)

Eight of 11 remaining exits clustered near Montréal’s right-turn sign. With `--turn-brake`, speed falls in proportion to the permitted fraction of requested steering. Sign rules and emergency limits stay in force. On [12 Montréal pairs](../results/lane/turn/pairs.csv), passes rose from four to 12 with no crashes. We designed this rule after seeing those failures and reran all maps with it.

## What still failed?

The three sets used starts (701, 742, 783), (1901, 1942, 1983) and (2601, 2642, 2683). Each covered 18 poses and two modes. Pass counts rose from 6, 8 and 7 to 25, 24 and 32. Only the last set was fresh after tuning. It missed the harder direction on two small loops, so 32/36 overstates performance across starts.

Of 27 failures, 18 missed a sign stop despite meeting driving requirements, three owed a stop, five exited at `udem1_empty` junctions and one crashed. On `small_loop` and `Caltech_loop01` the two directions, grouped by the sign of the cross product of radial position and heading, split 24/24 versus 0/12. All 12 lacked a completed sign stop. [Final-set failures](../results/lane/final/candidate/failures.csv) came from `udem1_empty` 2642 (exit within 40 steps) and `4way` 2601 (tag 1 detected but no completed stop) in both modes.

[ObsTag-v2](../scripts/benchmark_metrics.py) requires a net lap, an overtake, a STOP and a red-line stop in town. Crashes below 0.14 m, exits, violations and outstanding stops fail a run. Flags can overlap. Stops use command frames. The [next study](ablation.md) separates preview from policy and planner choices.

## Reproduce the results

Use the [original environment](experiment_audit.md). The local ARM64 image `duckietown-daffy-m4:v6` is separate. Skip generation and training to check existing weights. Run dynamics and data collection under Xvfb with gym-duckietown, then train on the host.

```bash
python -m scripts.check_lane_dynamics
for name in loop_empty ETHZ_loop zigzag_dists 4way udem1_empty; do
  python -m scripts.lane_data "$name"
done
python -m scripts.train_lane --device mps --out runs/lane/lanes.pt
```

Training used PyTorch 2.1 on MPS with some CPU fallback. Use `--device cpu` elsewhere and expect numerical differences. Run from the repository root with fresh outputs. The comparison checks starting poses.

```bash
for seed in 701 1901 2601; do
  root="runs/replication/$seed"
  args=(--mode both --seed "$seed" --n_eps 3 --ckpt weights/obstag_v2_candidate_128.pt)
  bash scripts/run_maps.sh "$root/baseline" "${args[@]}"
  bash scripts/run_maps.sh "$root/candidate" "${args[@]}" --preview weights/lane_preview_64.pt --turn-brake
  python -m scripts.report_lane "$root"
done
```

Omit `--turn-brake` for the intermediate version. To isolate the Montréal test use `--maps Montreal_loop` with a fresh `--out_dir` in `python -m scripts.eval_unseen_obs_apriltag`.

Rebuild the archived comparisons without a simulator.

```bash
python -m unittest discover -s tests
python -m scripts.report_lane results/lane --original results/full/candidate
python -m scripts.report_lane results/lane/holdout
python -m scripts.report_lane results/lane/final
python -m scripts.plot_lane_failures
python -m scripts.plot_lane_training
```
