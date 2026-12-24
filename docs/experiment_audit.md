# How we checked the original driving results

The first fine-tuned model crashed less often but left the lane more often. A run ends on a lane exit, so the car can miss the next obstacle simply because it stopped driving. We kept the checkpoint for research and investigated [lane recovery](lane_recovery.md) before considering deployment.

## Fine-tuning on matched starts · 22 December 2026

Each model drove six maps in two modes from three starting positions per map. All 36 pairs matched exactly in initial pose and v8.2 inference settings. Both models scored 0/12 in town.

![Paired outcomes for original and fine-tuned weights](../results/full/comparison.png)

| Weights | Mode | Passes | Crashes | Lane or heading failures | Line flags |
|---|---|---:|---:|---:|---:|
| v8.2 | Policy | 1/18 | 10/18 | 6/18 | 3/18 |
| Fine-tuned | Policy | 3/18 | 1/18 | 13/18 | 1/18 |
| v8.2 | MPPI | 3/18 | 12/18 | 2/18 | 3/18 |
| Fine-tuned | MPPI | 3/18 | 8/18 | 5/18 | 3/18 |
| v8.2 | Total | 4/36 | 22/36 | 8/36 | 6/36 |
| Fine-tuned | Total | 6/36 | 9/36 | 18/36 | 4/36 |

Five failures became passes, three passes became failures, one pair passed twice and 27 failed twice. Seven of the 13 avoided crashes became exits. The combined crash or exit count changed from 30 to 27. Line flags can overlap other events. The two modes share starts.

`ETH_large_loop` improved from 1/6 to 4/6, `small_loop` fell from 2/6 to 1/6 and `Caltech_loop01` stayed at 0/6.

[Pairs](../results/full/pairs.csv) · [Baseline](../results/full/baseline/) · [Fine-tuned runs](../results/full/candidate/) · [Configuration](../results/full/training.yaml) · [Log](../results/full/training.txt)

![Recorded training batches without interpolation](../results/full/training.png)

Starting at v8.1 step 44,500, training took 9,765 seconds for 4,400 updates. With seed 82 we gathered 12,000 steps over 44 episodes with six crashes and three exits. The 1,600 offline updates sampled 382 terminal entries including repeats and truncations. The next 4,000 online steps gave 2,000 updates. We froze the encoder for the last 800. Training, data collection and replay all changed together.

Both models report step 48,900, so identify them by SHA-256. The [inference export](../weights/obstag_v2_candidate_128.pt) retains identical model and target tensors, dual variable and configuration.

| Fine-tuned file | SHA-256 |
|---|---|
| Local `runs/repaired/full/model/latest.pt` | `f1c93a50d14154ac23aee7042aada3938745901964c5d8b03308bba05f8381a9` |
| Inference export | `a9c5c3ff7392182bdcb598d5eb2b6ef888454806de0dbbc431dad2768aee2600` |

## Why earlier numbers differ

The historical [policy](../results/legacy/v82_policy_report.json) and [MPPI](../results/legacy/v82_mppi_report.json) reports each show 3/18 passes, all on the four loop maps. The old script hard-coded v81 in report names, but the evaluation log recorded v8.2 weights. We removed only local video paths. Starts and simulator seeds were missing, so we cannot pair these older runs. The maps had already informed development.

![Historical v8.2 outcomes by map](../results/legacy/outcomes.png)

| Map | Policy | MPPI | What the old logs show |
|---|---:|---:|---|
| Montreal_loop | 1/3 | 1/3 | Two crashes per mode. The video shows the successful MPPI run. |
| ETH_large_loop | 2/3 | 2/3 | The 1.80-lap run covered 14.15 m. A different run reached 14.30 m in 1.77 laps. |
| small_loop | 0/3 | 0/3 | MPPI crashed in all three, including the 1.15-lap run. |
| Caltech_loop01 | 0/3 | 0/3 | All six crashed. |
| udem1_empty | 0/3 | 0/3 | The 11.93 m policy run had a line flag. |
| 4way | 0/3 | 0/3 | All MPPI runs completed a lap without collision or exit but had line flags. |

A historical line flag recorded whether an image threshold and timer fired at least once. No frame or lane direction was saved. We cannot assign the flags to opposing traffic. Old overtakes counted disappearing blockage flags. The old summaries lack enough detail to rescore under the new protocol.

## What changed in ObsTag-v2?

- [Scoring](../scripts/benchmark_metrics.py) requires a net angular sweep of at least 360° around the drivable center, one forward pass, a completed STOP and, in town, a red-line stop. A lap need not cover every junction. A crash, exit, excessive heading error, violation or pending stop fails the episode.
- A pass moves from at least 0.15 m behind an obstacle to 0.15 m ahead in its coordinate frame while meeting heading and lateral limits. Line stops require 30 consecutive zero speed and turn commands. At 15 Hz that is two seconds of commands. Sign rules run separately. Neither test measures physical wheel speed or ensures every sign was seen.
- Evaluations save poses, raw laps, violation steps and weight hashes. Reports check matching starts and recompute pass flags. Selected videos illustrate individual episodes.
- Image and latent replay keep final observations. Windows may end on a terminal action but never cross resets. Hazard sampling checks every action. Truncation and termination both stop value bootstrapping.
- Expert labels and noisy collection maintain separate PID integrators. Stage four respects the randomization setting. Emergency braking scales speed by 0.4 without a minimum that could start a stationary car. The lowest candidate risk can differ from the executed action’s risk.
- Historical figures combine multiple runs, manually transcribed metrics and selected video frames. [Source data](../results/history/) includes parsed training curves and 20 frames. Cross-version plots cannot isolate one component.

## Pilot before the full run

Both modes used seed 300 on each map. All 12 pairs matched in pose. Each denominator spans six maps.

| Weights | Mode | Passes | Crashes | Exits | Line flags |
|---|---|---:|---:|---:|---:|
| [v8.2](../results/baseline/summary.csv) | Policy | 1/6 | 2/6 | 3/6 | 2/6 |
| v8.2 | MPPI | 3/6 | 2/6 | 1/6 | 2/6 |
| [Pilot](../results/pilot/summary.csv) | Policy | 0/6 | 0/6 | 6/6 | 2/6 |
| Pilot | MPPI | 1/6 | 3/6 | 2/6 | 2/6 |

Only the MPPI pass on `ETH_large_loop` survived. We excluded this pilot from deployment. It used v8.1, 2,400 collection steps, batches of 16 and 160 + 200 + 40 updates to step 44,900. The simulator seed was uncontrolled and the PID integrator was shared. The full run corrected both. The local pilot SHA-256 is `655853058c85f3daf7527067a238b1c882104b41dcf935fdb118dd33fa6b3c62`.

## Reproduction environment

From the repository root, all commands except the final line use the supplied artifacts. Plotting needs matplotlib. The final line needs the local Linux ARM64 image `duckietown-daffy-m4:v6` with gym-duckietown 6.2.0, PyTorch 2.5.1, OpenCV 4.11 and Xvfb. The repository and requirements file do not include the simulator image.

```bash
python -m unittest discover -s tests
python -m scripts.report_obstag results/full/candidate --baseline results/full/baseline
python -m scripts.plot_paired results/full
python deploy_ros1_daffy/test_node_offline.py --ckpt weights/obstag_v2_candidate_128.pt
python -m scripts.report_obstag results/legacy --plot
python -m scripts.report_obstag results/baseline --plot
python -m scripts.report_obstag results/pilot --baseline results/baseline --plot
python -m scripts.plot_paper_figures
python -m scripts.plot_fig4_generalization
bash scripts/run_repaired.sh runs/repaired/repeat
```

The full run evaluates final weights at 701, 742 and 783 for each mode and map. It writes `model/latest.pt`, `pipeline.log`, paired JSON, CSV and plots to a separate directory. `DONE` appears only after pair checks pass. Released weights stay untouched.
