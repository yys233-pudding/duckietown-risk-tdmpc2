# Why did B+ miss STOP signs and leave the lane at junctions?

In 18 runs the car met every requirement except stopping at a sign. Nine were on `small_loop` and nine on `Caltech_loop01`. We projected the four corners of each front-facing tag into every frame. In all 18 runs, **the whole tag never fit inside the 75° camera view**.

Here is frame 90 from `small_loop`, seed 31, start 1901. Both images come from the same exposure.

| Center crop used for driving | Full frame used to look for STOP signs |
|---|---|
| ![Central road and a duck, with the sign outside the crop](../results/bplus/center.png) | ![The missing STOP sign appears on the right](../results/bplus/side.png) |

We kept the [three B checkpoints](../weights/joint/), steering controller and policy fixed. The new version, called `both` in the scripts, adds a wider view for detection and changes how the car turns at junctions. We trained no new weights and kept MPPI off.

## What changed in six-map simulation?

| Starts | Controller | Passes | Success | Crashes | Lane exits | Line violations | Runs with a STOP |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | B+ | 124/162 | 76.54% | 1 | 6 | 3 | 138 |
| Original | Both changes | 147/162 | 90.74% | 1 | 0 | 4 | 162 |
| Additional | B+ | 85/108 | 78.70% | 3 | 3 | 3 | 97 |
| Additional | Both changes | 95/108 | 87.96% | 2 | 0 | 1 | 107 |

![Passes and safety events across six maps](../results/bplus/comparison.png)

We tuned on the original starts. There were 26 gains and three losses, up 14.20 percentage points (paired 95% interval +5.56 to +23.46). The additional starts on the same layouts produced 11 gains and one loss, up 9.26 points (+0.93 to +18.52). Both sets later entered the tuning pool for [stop control](stop_control.md).

Across 270 pairs, collisions fell from four to three. No new collision appeared. Both versions crashed on `ETH_large_loop` (seed 103, start 1942). The new one passed `Montreal_loop` (31, 6742) after the original crashed. There are too few crashes to establish a lower underlying risk.

Three passes became failures because a stop was still in progress at timeout, on `Montreal_loop` (31 and 103, 2683) and `small_loop` (31, 6701). On `4way` (31, 701) a wide-view stop began at step 3. After the restart the car violated a red line at step 48. Hold times, speed limits and episode budgets stayed fixed.

[Changed episodes](../results/bplus/changes.csv) · [Maps](../results/bplus/by_map.csv) · [Seeds](../results/bplus/by_seed.csv) · [Paired intervals](../results/bplus/contrasts.csv) · [Summary](../results/bplus/summary.csv)

## How the wide view works

1. The [simulated camera](../scripts/bplus_camera.py) renders one 1440 × 480 image with 75° vertical and about 133° horizontal coverage. The central 480 × 480 still feeds the network, ordinary tag detector and red-line logic. A narrow image cannot supply missing pixels. The [real camera](../deploy_ros1_daffy/bplus/README.md) covers an estimated 117° horizontally.
2. If the center has no STOP, [SideStop](../perception/side_stop.py) scans rows 64–319 every third frame. It corrects the optical center for pose estimation. Two sightings within six frames must match side and ID, differ by less than 20 cm in distance and 170 pixels horizontally, and lie within 0.95 m. This experiment changed visibility and detection together.
3. The [audit](../results/bplus/stops.csv) matched all 500 triggers to a projected front-facing STOP within five pixels in the evidence frame. Side detection supplied 299. One used a recent detection from memory. In 492 cases the controller issued 30 consecutive zero commands. Eight holds were unfinished. This checks commands and sign presence. Wheel motion, lane ownership and duplicate stops require separate checks.

At least one STOP was completed in 269/270 runs. The exception ended in a collision at step 205 on `ETH_large_loop` (67, 5701). This is episode coverage. It cannot tell us what fraction of visible tags the detector read.

## Why did the car turn too far left?

On `udem1_empty`, all three models left the lane from starts 742 and 2642. Steering through a T-junction and shifting left around a cone added up before the car had aligned with the exit. Some steering predictions also reversed abruptly. The simulator selects a reference curve by heading, so the recorded lateral error can jump when the reference changes. All six triggered the lateral limit. None was classified as wrong-way driving or an invalid pose. We kept the original scores.

| The white curb across the junction | The cone near the exit |
|---|---|
| ![White curb at the T-junction](../results/bplus/curb.png) | ![Cone near the exit](../results/bplus/cone.png) |

[JunctionRecovery](../models/junction.py) projects the white curb onto the ground using camera pitch and height. After two consistent fits, if both steering and preview indicate a left turn, it estimates the turn radius, caps speed and limits extra steering for about 0.52 m. The projected base of an orange cone helps set clearance at the exit. The rule also fired 12 times on `4way`. It uses no map ID, start ID, simulator pose or true obstacle positions. Camera calibration, colors and motion scaling need checking under different conditions.

| Original `udem1_empty` starts | Passes | Crashes | Lane exits |
|---|---:|---:|---:|
| B+ at 75° | 15/27 | 0 | 6 |
| Junction control alone at 75° | 21/27 | 0 | 0 |
| Add wide detection | 21/27 | 0 | 0 |

Junction control alone fixed all six exits. On the 18 additional runs here, the full version improved from six to nine passes and from three exits to zero. All nine remaining failures involved unfinished stops.

## Reproduce the comparison

Each map had nine original and six additional starts. We matched poses across seeds 31, 67 and 103. There were 270 runs per main version plus 27 junction-only runs, 567 in total. The 10,000 bootstrap samples resample starts within maps, keeping the three models together.

Median controller times rose from 10.03 to 14.61 ms on original starts and 11.50 to 15.55 ms on additional ones. These are medians of episode medians, including detection and rules but excluding rendering and simulator steps. Parallel workloads varied and the simulator waited for each action. These numbers do not estimate robot latency.

[Episodes](../results/bplus/episodes.csv) · [Frame archive](../results/bplus/audit.jsonl.gz) · [Vector plot](../results/bplus/comparison.pdf) · [Evaluation](../scripts/eval_bplus.py) · [Report code](../scripts/report_bplus.py)

Check weights, starts, scores, detections and holds from the repository root.

```bash
python -m unittest discover -s tests
python -m scripts.report_bplus
python -m scripts.plot_bplus
```

For fresh runs, use Docker, Xvfb, the local `duckietown-daffy-m4:v6` image and empty output directories. Keep each three-episode reset sequence intact. Set `BPLUS_MAPS` to reduce concurrency.

```bash
set -e
for mode in base both; do
  for packet in 701 1901 2601 5701 6701; do
    bash scripts/run_bplus.sh "$mode" --out runs/replay-bplus --packets "$packet"
  done
done
BPLUS_MAPS=udem1_empty bash scripts/run_bplus.sh turn --out runs/replay-bplus --packets 701 1901 2601
python -m scripts.report_bplus --source runs/replay-bplus --folder runs/tables-bplus
python -m scripts.plot_bplus runs/tables-bplus
```
