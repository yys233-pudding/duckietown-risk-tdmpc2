# Earlier experiments and the original ROS1 driver

**Looking for the current model?** Start with [B+ route](v10.0.md) and its [camera-only robot test](../deploy_ros1_daffy/bplus/README.md). This page covers the earlier TD-MPC2 checkpoints. Their ROS1 node expects a full checkpoint and cannot load B_31.

## How to read the older results

The first experiments asked whether the car could learn individual skills. Later we asked whether it could finish a lap, pass an obstacle and obey signs in the same run. That change matters. A perfect score on an empty loop says little about a junction with a cone and a STOP sign.

Figures 1–4 mix runs from several versions. Some values were transcribed from logs and the filmstrip shows selected examples. The [experiment audit](experiment_audit.md) explains the revised scoring rules. For a comparison that changes one part of the controller at a time, see the [matched experiments](ablation.md).

## From lane following to moving obstacles

![Training traces from the four stages](../figures/fig1_training_curves.png)

The initial [training plan](architecture_design.md) introduced one difficulty at a time. The following entries come from different checkpoints. Returns depend on the task’s reward function.

| Stage | Task | Historical observation | Best return |
|---|---|---|---:|
| 1 | Follow `loop_empty` | 400/400 steps, no exits, 3.6 cm lateral RMSE | 375.94 |
| 2 · v6.1 | Pass four stationary obstacles | 83.3% policy success and 66.7% MPPI success. The example reached 1.19 laps. | 432.02 |
| 3 · v3 | Stop at red lines on `4way` | The selected sequence showed three junctions with full two-second holds. | 243.73 |
| 4 · v6.2 | Moving obstacles with randomized appearance | 33.3% success over six runs. Selected laps ranged from 1.15 to 1.26. | 169.56 |

![Historical task scores and model timing](../figures/fig2_benchmark_and_ablation.png)

The v1 stop test recorded 0% compliance before the timing and braking changes. The v3 test recorded 100%. The earlier static task required a lap and two passes. Its v5.3/v6 baseline scored 0% before changes to value scaling and training. In the dynamic task, the earlier wide sampling distribution produced 66.7% exits, versus 50% without planning and 0–16.7% with the narrower v6.2 setup. Sampling, data and training changed together.

![Selected frames from lane following, passing, stopping and moving obstacles](../figures/fig3_qualitative_filmstrip.png)

The [archived plot data and frames](../results/history/) let you inspect the examples. The [video folder](../showcase_videos/) contains the selected clips still shipped with this repository.

## v6.3 and v7 · Smoother passing and new maps

![Speed, steering changes and transfer across maps](../figures/fig4_smoothness_and_generalization.png)

We tried a raised-cosine lane change and smoothed planning outputs over time. The car passed obstacles faster in both stages. Steering changes fell in stage 4 but rose slightly in stage 2. Speed is normalized. The change columns report mean absolute changes between commands.

| Version | Passing speed | 10th percentile | Speed change | Turn change | Exits | Example laps |
|---|---:|---:|---:|---:|---:|---:|
| Stage 2 · v6.1 | 0.46 | 0.39 | 0.0099 | 0.0434 | 25% | 1.19 |
| Stage 2 · v6.3 | 0.74 | 0.67 | 0.0246 | 0.0478 | 0% | 1.75 |
| Stage 4 · v6.2 | 0.58 | 0.44 | 0.0522 | 0.0888 | 25% | 1.15 |
| Stage 4 · v6.3 | 0.76 | 0.66 | 0.0268 | 0.0442 | 0% | 1.71 |

v7 trained on more maps and varied the vehicle dynamics. The distances below are historical means. A dash means there was no recorded baseline.

| Test | v6.3 m | v7.0 m | What happened in v7.0 |
|---|---:|---:|---|
| `small_loop` | 0.7 | 13.6 | 3.28 laps, 100% success |
| `Montreal_loop` | — | 14.4 | 1.38 laps, 100% |
| `Caltech_loop01` | — | 14.0 | 3.04 laps, 100% |
| `ETHZ_loop` | 1.4 | 13.2 | 1.46 laps, 75% |
| `zigzag_dists` | 4.1 | 13.2 | 0.89 laps, 100% under the original task rules |
| `udem1_empty` | 4.2 | 7.4 | Up to 1.44 laps, 50% |
| Shifted obstacles | 4.8 | 7.2 | 0.67 laps, no exits |
| Six obstacles | 2.8 | 3.4 | Mean blockage clearances rose from 0.5 to 2 |
| Motor gain ×1.15, trim +0.08 | 1.6 | 4.3 | Exits fell from 100% to 75% |
| Light ×0.68, Gaussian noise σ = 10 | 2.0 | 4.3 | Up to 0.91 laps, 25% exits |

v7.1 and v7.2 added a minimum red stripe width of 40% and sampled hazardous sequences more often (`hazard_frac=0.50`). Red-line success on `udem1_empty` rose from 0% to 25% and then 75% (3/4). v7.1 passed three of three `4way` runs. v7.2 kept 100% on the two empty loops `small_loop` and `Montreal_loop`. With a red car just beyond a blind bend, collisions still occurred in 50% of shifted-layout runs, down from 100% and 75%.

## v8 · Can a sharper image help?

The [128 × 128 setup](../configs/v8_hires.yaml) has about 2.32 times as many pixels as 84 × 84. We also changed corner-exit speed and the return to the home lane.

| v8.0 task | Mode | Success | Other observations |
|---|---|---:|---|
| Shifted obstacles | Policy | 1/4 or 1/6 by batch | Up to 1.31 laps, 33.3% collisions in the six-run batch |
| Standard four obstacles | Policy | 2/6 | 1.21 laps at best, 16.7% collisions, 50% exits |
| `udem1_empty` red lines | Policy | 3/4 | 2.25 holds per run, 25% line flags |
| Same town | Light MPPI | 2/4 | 2.25 holds per run, up to 1.40 laps |
| Empty `small_loop`, `Montreal_loop` and `Caltech_loop01` | Policy, also MPPI on the first two | 100% | No reported exits or collisions in these tests |

### v8.1 · Relearning how to score a maneuver

[Value and risk fine-tuning](../scripts/train_v81_qcost.py) kept the v8.0 encoder and policy fixed. The simulator used a −10 collision penalty and collected 10,000 steps including deliberate collision examples, four to six obstacles, red lines and sharp turns. The model received 2,200 offline and 800 online updates to dynamics, reward and cost estimates.

At one pose 0.44 m before an obstacle, the rightward candidate’s predicted risk rose from 0.12 to 0.60 and its return fell from 52.0 to 36.8. The planner chose a left turn. These are scores for one observation. They do not predict the overall probability of a crash.

| [Obstacle test](../scripts/eval_v81_obstacles.py) | Policy | MPPI |
|---|---|---|
| S0 · Four stationary objects | 50% success, best 1.17 laps | 25–75% across batches, best 1.39 |
| S1 · Blind bend and shifted cone | 0%, best 1.18 laps | 25%, best 1.39 |
| S2 · Two cars and two cones | 75%, best 1.29 laps | 25%, best 1.24 |
| S3 · Six stationary objects | Best 0.61 laps | Best 0.27 |
| D1 · Four moving objects at 0.16 m/s | 0%, mean 0.20 laps | 25%, mean 0.65 |
| D2 · Shifted objects at 0.24 m/s | 0%, 100% collisions | 25%, 50% collisions |
| D3 · Six moving objects at 0.20 m/s | Best 0.28 laps, 50% exits | Best 0.59, no exits |
| R1 · `udem1_empty` stops | 4/4, mean 3 holds | 3/4, mean 2.5 |
| R2–R4 · Three empty loops | 9/9 | 9/9 |

[Watch the faster moving obstacles](../showcase_videos/v81_mppi_shifted_fast_dyn024.mp4) · [Watch the AprilTag demo](../showcase_videos/v81_mppi_apriltag_demo.mp4)

### Signs, obstacles and red lines together

The [sign detection demo](../scripts/demo_apriltag_closedloop.py) detected four tags over 1.48 laps and 14.53 m. The [combined evaluation](../scripts/eval_unseen_obs_apriltag.py) was harder. The following examples come from the earlier combined tests, before the v8.2 audit.

| Map | Example from the earlier tests |
|---|---|
| `Montreal_loop` | Four obstacles and four sign types. A passing run reached 1.36 laps with a sign stop. |
| `ETH_large_loop` | An MPPI run reached 1.72 laps with two sign stops. |
| `small_loop` | A policy run reached 1.95 laps with two sign stops. |
| `Caltech_loop01` | A policy run reached 1.97 laps with two sign stops. |
| `udem1_empty` | An MPPI run drove 12 m and completed four line holds but still received a line flag. |
| `4way` | The best run reached 0.88 laps. No run passed. |

In the separate **v8.2** six-map log, the policy and MPPI each passed **3/18**. MPPI completed a lap in all three `4way` runs, yet every one had a red-line flag. All six MPPI runs on the two small loops crashed. See the [map-by-map audit](experiment_audit.md) for what the logs can establish.

[Montréal](../showcase_videos/v82_mppi_unseen_Montreal_obstag.mp4) · [ETH](../showcase_videos/v82_mppi_unseen_ETH_large_obstag.mp4) · [4way](../showcase_videos/v82_mppi_4way_redline_obstag.mp4) · [udem1](../showcase_videos/v82_policy_udem1_redline_obstag.mp4)

## How the original ROS1 driver works

The [ROS1 package](../deploy_ros1_daffy/) uses the front camera twice. A square crop preserves the road’s proportions when resized for the model. The [sign reader](../perception/apriltag_signs.py) keeps the full-resolution image, decodes `tag36h11` and uses the camera calibration and known tag size to estimate pose. It looks up IDs in the [552-entry database](../configs/apriltagsDB.yaml).

```mermaid
flowchart TD
    C["Front camera"] --> I["Square crop and frame stack"]
    C --> T["Full image and camera calibration"]
    I --> E["TD-MPC2 encoder"]
    E --> P["Direct policy or MPPI"]
    T --> S["AprilTag ID and distance"]
    S --> R["Traffic rules and stop timer"]
    P --> R
    R --> W["Camera watchdog and command limits"]
    W --> F["ROS1 command switch"]
    S --> L["LED feedback and debug image"]
```

| Sign | Original response |
|---|---|
| STOP | Red LEDs and a two-second hold |
| Crossing, pedestrian or yield | Yellow LEDs and lower speed |
| Intersection or traffic light ahead | Blue LEDs and a junction speed cap |
| One-way or prohibited turn | Green direction indicator and a turn restriction |
| Do not enter or parking | Magenta LEDs with a stop or speed reduction |
| Localization or street name | Cyan LEDs and pose information |

[Dockerfile](../deploy_ros1_daffy/Dockerfile) · [Inference node](../deploy_ros1_daffy/packages/risk_tdmpc2_driver/src/risk_tdmpc2_node.py) · [Launch parameters](../deploy_ros1_daffy/packages/risk_tdmpc2_driver/launch/risk_tdmpc2_driver.launch) · [Build script](../deploy_ros1_daffy/build_and_run.sh) · [Offline tests](../deploy_ros1_daffy/test_node_offline.py)

### How much time is available?

At 15 Hz each cycle has 66.7 ms. The historical offline CPU readings below exclude parts of the full camera-to-wheel loop. They are unsuitable for predicting a specific board’s frame rate. The default ROS planner uses 64 samples, five steps and two iterations.

| Input | Policy | MPPI |
|---|---:|---:|
| 84 × 84, 2.93M parameters | 1.06 ms | 20.54 ms |
| 128 × 128, 3.39M parameters | 4.76 ms | 64.63 ms |

### Check a legacy checkpoint first

From the repository root, this command exercises the original driver without connecting to a vehicle.

```bash
python deploy_ros1_daffy/test_node_offline.py --ckpt weights/obstag_v2_candidate_128.pt
```

The remaining steps apply to a ROS1 Daffy setup with a configured command switch. **These launch modes can publish motion commands.** Keep the wheels raised, start in manual mode and check the physical emergency stop before engaging autonomy. Use the [B+ camera test](../deploy_ros1_daffy/bplus/README.md) for the current release.

### Prepare a ROS1 robot

Set `BOT` to the robot name in each terminal. Confirm name resolution on the shared network. The original Daffy tooling used these calibration commands. Camera calibration needs its target and wheel calibration can move the robot, so follow the calibration procedure for the installed Duckietown version in a controlled area.

```bash
BOT=duck1
ping -c 3 "$BOT.local"
dts calibrate_intrinsics "$BOT"
dts calibrate_extrinsics "$BOT"
dts duckiebot calibrate_wheels "$BOT"
```

Use `dts duckiebot keyboard_control "$BOT"` in a separate terminal if supported by the installed FSM. Verify its actual manual and stop bindings first. The original configuration used `a` for lane following and `s` to return to manual control. Keep the hardware stop available.

### Choose one place to run inference

**Laptop over Wi-Fi.** The script builds a host image, mounts the selected weights and connects to the robot’s ROS master. Verify that ROS can reach the host in both directions. Run from the repository root.

```bash
cd deploy_ros1_daffy
./build_and_run.sh offload "$BOT" v82 policy
```

**Onboard ARM64.** Build on the development machine with Docker Buildx. For a robot with a matching repository checkout and weights, transfer the image and run the onboard command there. These steps assume an existing SSH setup and an ARM64 Docker host.

```bash
# Development machine, from the repository root
cd deploy_ros1_daffy
./build_and_run.sh build-arm64
docker save risk-tdmpc2-daffy:arm64v8 | gzip | ssh "duckie@$BOT.local" 'gunzip | docker load'
```

```bash
# Robot, from the matching repository root
BOT=duck1
cd deploy_ros1_daffy
./build_and_run.sh run-onboard "$BOT" v82 policy
```

In either mode, substitute `mppi` only after checking compute time and command freshness. The wrapper sets speed and turn limits of 0.30 m/s and 4.5 rad/s. These differ from the B+ adapter.

### Inspect the live topics before any track test

Run each command separately in a ROS terminal with `BOT` set. Look for a fresh camera stream, regular commands near 15 Hz and timely debug updates.

```bash
rostopic hz "/$BOT/camera_node/image/compressed"
rostopic hz "/$BOT/lane_controller_node/car_cmd"
rostopic echo "/$BOT/risk_tdmpc2_driver_node/debug_state"
```

| Symptom | First check |
|---|---|
| Turns overshoot | Check wheel gain, trim and actual speed. Reduce `max_v_phys` during supervised testing. |
| Too much wall or ceiling | Check camera pitch and calibration before adjusting `crop_top_ratio`. |
| False or missed red lines | Inspect `red_ratio` and the debug image under track lighting. The default `red_ratio_thresh` is 0.09. |
| Obstacle checkpoint ignores a line | Review `force_stop_at_red_line` and verify the full hold in a controlled test. |
| Commands arrive but the robot stays still | Check the FSM and `car_cmd_switch_node`. Keep the safety switch in the path. |
| Image stream stalls | The original watchdog checks image age before and after inference with a default 0.5 s timeout. Verify a zero command and actual wheel response. |

Camera, command and wheel logs from supervised manual driving could support a future transfer study. No powered validation of B+ is claimed here.
