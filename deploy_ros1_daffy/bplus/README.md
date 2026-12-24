# Run B+ route on a Duckiebot

**Start with the camera test.** It reads images and logs the commands the controller would choose. It never creates a velocity publisher. The only onboard result so far is this test. We haven’t tested powered driving, physical STOP signs, braking or obstacle avoidance on the robot.

This adapter runs separately from the [original ROS1 driver](../). It uses the encoder, policy and geometry head from [B_31](../../weights/joint/B_31.json), plus the junction, sign detection and stop controllers. See the [architecture guide](../../docs/architecture/README.md) for the full path.

## Prepare the package

The tested robot was named `duck1`. It ran ROS1 Noetic on a Jetson Nano with Python 3.8, the local Docker image `risk-tdmpc2-daffy:arm64v8` and ARM64 NumPy 1.24.4 in `~/tdmpc2/np/`. The package depends on that image and NumPy installation. The scripts use the robot name in their topics. Check those names before using another robot.

Use the [v10.0 release archive](https://github.com/yys233-pudding/duckietown-risk-tdmpc2/releases/tag/v10.0) or build it from the repository root. The offline test runs on the development machine.

```bash
PYTHONPATH=. python3 deploy_ros1_daffy/bplus/test_offline.py
bash deploy_ros1_daffy/bplus/package.sh > bplus.tar.gz
```

Unpack the archive into the prepared directory on the robot. The root should contain `SHA256SUMS`, `test-bplus.sh`, `weights/` and the separately installed `np/` directory. The container mounts the directory read-only and bypasses the old entry point. This setup does not start autonomous driving on boot.

## Run the camera test on the robot

```bash
cd ~/tdmpc2
sha256sum --quiet -c SHA256SUMS
./test-bplus.sh 120
```

Check the final log entry for `"command_publisher": false` and 120 processed frames. The controller uses its previous proposed command to update its internal state. The logged `proposed_v` and `proposed_w` describe what the controller would request. The test does not measure wheel motion.

| Measurement | [Recorded camera test](onboard.jsonl) |
|---|---:|
| Camera stream / controller limit | 30 Hz / 15 Hz |
| Frames processed per second | 12.67 |
| Median / 95th percentile compute time | 61.82 / 105.67 ms |
| Processed frames rejected as stale | 0 |

The controller always takes the newest available frame. A zero stale count does not mean it processed every incoming image.

## How much of the road can it see?

| Image | Horizontal view | Vertical view |
|---|---:|---:|
| Real 640 × 480 JPEG, estimated from default calibration | 116.97° | 86.71° |
| Simulated center crop, 480 × 480 resized to 64 × 64 | 75° | 75° |
| Simulated side detector, 1440 × 480 | 133.04° | 75° |

We used `/duck1/camera_node/camera_info` and `/duck1/camera_node/image/compressed`. Only `default.yaml` was available. We inverted the five-parameter plumb-bob model with the camera matrix K at the horizontal and vertical image edges. A calibration board is still needed to measure this particular camera.

At the simulated focal length of 312.77 pixels, the entire center crop fits. About 70.93% of the virtual wide image has source pixels. The rest stays black. A sign hidden there cannot be recovered by resizing. The driver converts the tag normal because the onboard dt-apriltags and simulated IPPE conventions point in opposite directions. It assumes 65 mm tags. Verify tag size and orientation, camera height and pitch before testing on a track.

## What changes in drive mode?

**Keep the wheels off the ground for the first powered checks.** Verify the physical emergency stop, loss of input, direction and motor response under supervision. The following safeguards have only been checked offline.

1. `start-fsm.sh` starts a separate mode switch in manual mode. Skip it if a finite-state machine (FSM) is already running.
2. Only `drive-bplus.sh` enables velocity publication to `/duck1/lane_controller_node/car_cmd`. The ROS `car_cmd_switch_node` decides which source controls the robot.
3. The driver must observe manual mode first, then `LANE_FOLLOWING` with fresh joystick messages holding button 7. Button 6 takes priority. A hold signal older than 0.4 s or an image older than 0.35 s commands zero.
4. The driver scales normalized commands by 0.10 m/s and 0.638 rad/s. A STOP or red-line hold lasts at least 30 control cycles, longer than two seconds below 15 Hz.

## Why this checkpoint?

In the [simulation breakdown](../../results/stop/by_seed.csv), seed 31 passed 86/90 known starts and 16/18 new starts with no collisions in either set. We picked it after seeing those scores. They cannot serve as an independent test of the chosen model.

B_31 SHA-256 is `aee1251d52a3d235fc97ffc9f3928130e39a4174774d1ac796adacc90e904122`.
