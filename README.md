# Risk-Aware TD-MPC2 for Duckietown · v10.0

This project teaches a small self-driving robot car, a [Duckiebot](https://duckietown.com/), to follow lanes, avoid obstacles, and obey traffic signs using only its single front camera.

We started from **TD-MPC2**, a reinforcement learning method that learns a compact "world model" of how the car's surroundings change, then plans actions with it. We added risk awareness on top: the agent learns to predict danger (collisions, leaving the road, running a stop line) and to stay away from it. All training happens in the Duckietown simulator. The repo also includes a ROS1 package for running the trained model on a real Duckiebot.

[Release notes](docs/v10.0.md) · [Weights and robot package](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/releases/tag/v10.0) · [Architecture overview](docs/architecture/README.md) · [6-page architecture PDF](output/pdf/duckietown-architecture.pdf)

## What's new in v10.0: the "B+" route

We tried switching parts of the system on and off to see what helped. On our six maps, most of the gain came from a simpler setup:

- **Input:** the last 4 camera frames (64×64 RGB) plus a 4-number state vector.
- **Network:** a shared image encoder with a driving policy and a small "geometry head" that estimates where the lane is.
- **Control:** the geometry head's lane estimate feeds a classic Pure Pursuit steering controller. Junctions and STOP signs are handled from the current observation.
- **Not used at run time:** world-model rollouts and MPPI planning.

[![How B+ uses the center crop for steering and the wider image to find a STOP sign on the right](docs/architecture/bplus.png)](docs/architecture/README.md)

The yellow box shows what the network sees. If we only looked there, we'd miss the STOP sign on the right. So we also check the wider image for STOP signs. We use the sign’s angle and the lane estimate to work out whether it’s meant for us.

We call this the **B+ route**. The full TD-MPC2 training and planning code is still in the repo so you can compare against it.

Wondering where MPPI fits in? It's the planner we tried in the [comparison runs](docs/architecture/04-planning.svg). It uses the world model to try out different moves before picking one. B+ skips that search.

### Results at a glance

All numbers come from closed-loop simulation on six Duckietown maps with matched starting positions.

| Test set | Runs passed | Success rate | Collisions | Stop-line violations |
|---|---:|---:|---:|---:|
| Known starts (used during tuning) | 257 / 270 | 95.19% | 2 | 0 |
| New starts on the same maps | 46 / 54 | 85.19% | 2 | 0 |

The 95% figure holds only for the starting positions we tuned on. On a real Duckiebot (Jetson Nano), we've tested camera-only inference on 120 frames at about 12.7 Hz. **We haven't yet tested real driving with the motors running.**

## How we got here

Each step below has its own report with per-episode data and instructions for reproducing it.

1. **Lane recovery** ([report](docs/lane_recovery.md)): we added a small 64×64 "lane preview" network and forward-looking steering. In 108 paired simulation runs, success rose from 19.4% to 75.0% and collisions fell from 30 to 1.
2. **Ablation: what actually helps?** ([report](docs/ablation.md)): on 54 fixed starts, lane preview + Pure Pursuit reached 41 successes. Adding the policy gave 42, while switching to MPPI planning gave 39. In this short offline experiment, training the world model gave no clear gain in success rate.
3. **Frozen encoders and AprilTag stops** ([report](docs/frozen_and_signs.md)): we tested whether a pretrained world-model encoder helps a new policy (only slightly) and improved stopping at sign-marked junctions.
4. **Geometry supervision vs. world model** ([report](docs/geometry_world.md)): with MPPI off, the success rates were 38% for the base policy, 62% with geometry supervision, 45% with world-model training, and 60% with both. Geometry supervision alone was the strongest option, which led to B+.
5. **STOP detection and junctions** ([report](docs/bplus.md)): we added a wider view for spotting STOP signs and limited swerving during left turns.
6. **Stop control** ([report](docs/stop_control.md)): we added a check for which lane a STOP sign belongs to, earlier braking before red lines, and smoother restarts. This round produced the v10.0 numbers above.

![Lane recovery paired results](results/lane/pooled/comparison.png)

## The original TD-MPC2 system

Here's how the original model works. In v9.0, we also tried it with a separate lane preview network.

- **A compact world model (3.39M parameters, no image decoder).** It encodes 4 stacked 128×128 frames into a 256-D latent state. An ensemble of 3 dynamics networks estimates uncertainty. Separate heads predict reward, value, and safety cost, and a Lagrangian method keeps expected cost under a limit.
- **Planning** with risk-filtered MPPI, or acting directly from the learned policy.
- **Training** with a 4-stage curriculum and a replay buffer that oversamples dangerous situations.
- **AprilTag sign reading** ([perception/apriltag_signs.py](perception/apriltag_signs.py)). The car detects `tag36h11` tags on the full-resolution image, estimates their distance in 3D, and reacts. For example, at a STOP tag it brakes for 2 s and shows a red LED, and at a yield tag it slows down.
- **ROS1 deployment** ([deploy_ros1_daffy/](deploy_ros1_daffy/)) as a Docker container for the Duckietown `daffy` / ROS1 Noetic stack. It keeps the native emergency-stop switch and adds a watchdog that brakes if the camera stream drops.

## Repository layout

```text
models/              World model, Lagrangian update, risk-filtered MPPI
envs/                gym-duckietown wrappers: risk penalties, red-line logic, expert driver
buffers/             Hazard-prioritized replay buffer
perception/          AprilTag detection, distance estimation, LED and rule logic
configs/             Training configs and the AprilTag database
deploy_ros1_daffy/   ROS1 Docker images, catkin package, offline tests (B+ package in bplus/)
scripts/             Training, evaluation, and plotting scripts
weights/             Released model weights
results/             Per-episode CSVs and plots for every experiment
docs/                Experiment reports and design documents
showcase_videos/     Simulation videos (first-person and top-down)
train.py             Main training and evaluation entry point
```

## Getting started

### Run checks offline

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
PYTHONPATH=. python deploy_ros1_daffy/bplus/test_offline.py
```

### Try the B+ model on a Duckiebot

See the [B+ robot guide](deploy_ros1_daffy/bplus/README.md). It uses the [B_31 weights](weights/joint/B_31.pt). Start with the camera-only test (`./test-bplus.sh 120`). Before the first run with motors on, lift the wheels off the ground and confirm that the emergency stop and connection-loss stop both work.

### Train or evaluate the original model

Real simulation needs gym-duckietown (`daffy`) and a working OpenGL display (the scripts can start Xvfb for you). The original ROS nodes can't load B+ weights.

```bash
# quick smoke test with a mock environment
python train.py --mock --stage 2 --warmstart_steps 48 --batch_size 4 \
  --pretrain_updates 2 --total_steps 8 --eval_every 0 --save_dir runs/mock

# evaluate on unseen maps with obstacles and AprilTags
python -m scripts.eval_unseen_obs_apriltag --mode both --out_dir runs/v82_eval
```

To run the original model on the robot or offload it to a laptop, see the [ROS1 setup and safety checks](docs/deployment_and_results.md#how-the-original-ros1-driver-works).

There's also a [Colab notebook](colab_quickstart.ipynb) for GPU training of early versions.

## Limitations

- All performance claims come from simulation or offline tests. We haven't verified end-to-end safety on a real car.
- The full B+ setup uses a simulated wide view (about 133°). The real camera covers about 117°, so it can't see everything the simulator shows.
- Results apply to the six maps and fixed scenarios we tested.

## Version history

[Original v8.2](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/tree/v8.2-original) · [v9.0](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/tree/v9.0) · [Changes from v9.0 to v10.0](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/compare/v9.0...v10.0) · [Deployment history](docs/deployment_and_results.md)
