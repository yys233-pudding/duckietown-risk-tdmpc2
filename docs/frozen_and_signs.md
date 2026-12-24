# What did the encoder learn, and why did the car miss STOP signs?

We ran two separate tests. In the first, we replaced the policy and kept the encoder fixed to see what information survived. In the second, we kept the entire v9 driver fixed and changed what its sign detector could see.

## Can a new policy use the learned features?

An encoder turns an image stack and state into 256 numbers. We kept the encoder fixed, discarded the old policy and trained a new one on the same features. We also fitted simple linear models to read road measurements from the features.

The key comparison is between two models from the [previous experiment](ablation.md). Only `wm` learned how actions change future states. `free` used the next recorded observation. Random weights and behavior cloning (BC) give reference points. Preview and MPPI stayed off.

![Prediction errors and driving outcomes with frozen encoders](../results/probes/frozen.png)

| Encoder | Speed error | Turn error | Offset cm | Heading ° | Obstacle cm | Passes | Crashes | Exits | Mean m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.03184 | 0.06388 | 3.46 | 7.08 | 45.17 | 0/162 | 1 | 161 | 0.42 |
| BC | 0.01905 | 0.05344 | 2.42 | 5.53 | 29.33 | 2/162 | 122 | 29 | 3.51 |
| `free` | 0.02093 | 0.04880 | 2.00 | 4.83 | 26.24 | 3/162 | 137 | 6 | 4.59 |
| `wm` | 0.01892 | 0.04566 | 2.06 | 4.82 | 25.77 | 8/162 | 138 | 9 | 4.45 |

Errors are mean absolute errors (MAE). Speed and turn use normalized actions. The obstacle target `block_fwd` caps distance at 2 m, including clear roads. Exits include excessive heading errors.

- **Imitation improved.** With `wm`, the new policy reduced speed error by 9.6% and steering error by 6.4%. Steering improved for every seed, by 0.00314 on average (paired 95% difference −0.00472 to −0.00178).
- **Geometry was mixed.** Lateral error rose by 0.057 cm. Heading and obstacle errors fell by 0.008° and 0.47 cm. Both latter intervals included zero.
- **Looking three steps ahead.** Given the frozen features and three recorded actions, ridge regression predicted offset, heading and obstacle distance on 5,946 windows. Errors were 1.82 cm, 4.92° and 26.40 cm for `free` versus 1.87 cm, 4.93° and 26.03 cm for `wm`. Using just state and actions gave 3.61 cm, 7.24° and 50.09 cm. This tests what a linear model can read. We never rolled out dynamics or observed outcomes for other actions.
- **Driving remained unreliable.** The three `free` policies passed one run each. `wm` passed 0, 5 and 3. Eight gains and three losses gave +3.09 points (0 to +6.17). Crashes remained high at 137 and 138. Even the random encoder crashed only once because 161 runs ended in exits.

### How we kept the comparison fair

For seeds 31, 67 and 103 we matched original initializations and loaded only the pretrained encoder where applicable. Each new policy started identically within its seed. We used the same 23,514 labels, sample order and steering-weighted squared error for 2,000 updates with batch size 64 and learning rate 0.0002. Hashes confirmed the policy changed and the frozen encoder stayed fixed.

Test seeds 18300–18304 produced 27 fresh trajectories on the same five maps, 1,200 transitions each. All groups shared those 6,000 held-out observations. Windows stayed within episodes. Ridge regularization was 1. Closed-loop scoring reused 54 checked starts across six maps and the same traffic rules. We resampled whole trajectories for offline errors and starts for driving, within maps, keeping seeds together. The 10,000 paired bootstrap samples exclude new-map and retraining uncertainty. We made no multiple-comparison adjustment.

[Per-seed results](../results/probes/probes_by_seed.csv) · [Error differences](../results/probes/probe_deltas.csv) · [Forecasts](../results/probes/forecast.json) · [Episodes](../results/probes/frozen_episodes.csv) · [Paired comparisons](../results/probes/frozen_contrasts.csv) · [12 checkpoints](../weights/frozen/)

## Was the sign invisible, unreadable or too far away?

The [frame audit](../scripts/sign_trials.py) reproduced all 54 original policy + LanePreview runs, including pose, steps, distance, laps, passes, stops and detection counts. Nine runs met the driving requirements but missed a STOP.

- At starts 783, 1901 and 1983 on both `small_loop` and `Caltech_loop01`, no frame contained all four corners of a front-facing STOP tag.
- At starts 783, 1942 and 2601 on `4way`, the detector read the tag in 30, 27 and 51 frames. Its closest estimates were 1.046, 1.031 and 1.021 m. All exceeded the 0.95 m trigger.

Frame 60 at `small_loop` start 783 shows the same pose with two lenses. The gray sign back on the left faces another direction. The wide image reveals the actual STOP.

| Original 75° | Additional 120° |
|---|---|
| ![Front view showing the back of a sign](../results/probes/front75.png) | ![Wider view with a front-facing STOP](../results/probes/wide120.png) |

### Three changes, tested in order

1. **Calibrate distance.** A 480 × 480 camera at 75° has a focal length of 312.77 pixels. The black square spans 184/256 of an 88 mm sign, or 63.25 mm. We replaced 375 pixels and 65 mm. This affects distance estimates for every tag type.
2. **Retry a crop.** When no STOP appears, double the size of rows 64–271 every third frame and correct the camera coordinates. Accept only a STOP within range with two same-source, same-ID estimates within six frames and less than 0.25 m apart.
3. **Add a wider view.** Render an extra 480 × 480, 120° pinhole image at the same pose for STOP recovery only. Driving keeps its original 75° image. This costs computation and requires extra optical coverage. The later [B+ study](bplus.md) uses a single wide render with a center crop.

A completed stop requires 30 consecutive zero speed and turn commands at 15 Hz, followed by a seven-second cooldown. The simulation records true poses only after the decision. Projected corners test framing, which cannot guarantee visibility through occlusion. Distance error uses centers matched within five pixels. Frames may repeat during a hold and are not matched across conditions. Commands do not measure wheel motion.

| Starts | Detector | Runs with STOP | Passes | Crashes | Exits | Unfinished | Distance MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| Original 54 | Original | 43 | 42 (77.78%) | 0 | 2 | 1 | 14.84 cm |
| Original 54 | Calibrated | 46 | 44 (81.48%) | 0 | 2 | 2 | 1.40 cm |
| Original 54 | Add retry | 46 | 44 (81.48%) | 0 | 2 | 2 | 1.40 cm |
| Original 54 | Add wide view | 52 | 50 (92.59%) | 0 | 2 | 2 | 1.60 cm |
| New 36 | Original | 33 | 31 (86.11%) | 1 | 1 | 2 | 14.27 cm |
| New 36 | Full | 34 | 32 (88.89%) | 1 | 1 | 1 | 1.58 cm |

![Runs completing a stop versus passing the full task](../results/probes/sign.png)

On the original starts the full version gained eight passes (+14.81 points, interval +7.41 to +24.07). All nine missed stops were recovered. At `4way` 2601 another stop began at step 983 with only 17 frames left. Start 701 ended during a red-line stop. `udem1_empty` 742 and 2642 still left the lane. The crop retry alone gained no passes.

The 36 new starts used 3801, 3842, 3883, 4701, 4742 and 4783 with no overlapping poses. Only `Caltech_loop01` 4742 gained a pass (+2.78 points, 0 to +8.33). Neither set lost a previous pass. Both versions crashed at `small_loop` 4742 and exited at `4way` 3842. On `udem1_empty`, 4701 owed a stop and 4783 fell short of a lap. The layouts stayed fixed.

The wide version completed 99/100 triggered stops on original starts and 56/56 on new starts. The extra view triggered 59 and 29 respectively. All 156 matched front-facing signs within 0.944 m. A real sign can still belong to another lane. The [later route audit](stop_control.md) checks that separately. These options were opt-in and left the original ROS configuration unchanged.

[Original episodes](../results/probes/sign_episodes.csv) · [Stops](../results/probes/sign_stops.csv) · [Contrasts](../results/probes/sign_contrasts.csv) · [New episodes](../results/probes/held_episodes.csv) · [New stops](../results/probes/held_stops.csv) · [New contrasts](../results/probes/held_contrasts.csv)

## Reproduce the results

Use the repository root. The archives include weights and audit records sufficient to rebuild the plots. They omit most raw camera images.

```bash
python -m unittest discover -s tests
python -m scripts.report_probes
python -m scripts.plot_probes
```

For simulation, use the [local ARM64 environment](experiment_audit.md) with `duckietown-daffy-m4:v6`. Start with empty directories. Preserve each sequence of three resets. Starting from the middle may change poses.

```bash
ABLATION_WEIGHTS=weights/frozen ABLATION_OUT=runs/reprobe/frozen bash scripts/run_frozen.sh
SIGN_OUT=runs/reprobe/sign bash scripts/run_sign_trials.sh
SIGN_OUT=runs/reprobe/held SIGN_SEEDS="3801 4701" bash scripts/run_sign_trials.sh baseline wide
mkdir -p runs/reprobe/tables
cp results/probes/forecast.json runs/reprobe/tables/
python -m scripts.report_probes --subset probes --output runs/reprobe/tables
for group in frozen sign held; do
  python -m scripts.report_probes --subset "$group" --source "runs/reprobe/$group" --output runs/reprobe/tables
done
python -m scripts.plot_probes runs/reprobe/tables
```

For retraining, first rebuild the [training replay](ablation.md) under Xvfb. The local image, 1.1 GiB training replay and 283 MiB test replay are separate dependencies. The steps below collect fresh test data, extract features on MPS and fit the policy and regressions on CPU. If the replay hash changes, retrain the comparison models on the same new data and keep those results separate.

```bash
for name in loop_empty ETHZ_loop zigzag_dists 4way udem1_empty; do
  python -m scripts.collect_ablation "$name" --seed-base 18300 --steps 1200 --out runs/frozen/data
done
python -m scripts.train_frozen
python -m scripts.frozen_forecast
bash scripts/run_frozen.sh
mkdir -p runs/frozen/tables
cp runs/frozen/forecast.json runs/frozen/tables/
python -m scripts.report_probes --subset probes --weights runs/frozen/weights --output runs/frozen/tables
python -m scripts.report_probes --subset frozen --source runs/frozen/eval --weights runs/frozen/weights --output runs/frozen/tables
```

[Policy training](../scripts/train_frozen.py) · [Forecast probe](../scripts/frozen_forecast.py) · [Detector](../perception/sim_stop.py) · [Projection](../scripts/sign_trials.py) · [Statistics](../scripts/report_probes.py)
