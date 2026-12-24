# How B+ drives a Duckiebot

Imagine a cone in your lane and a STOP sign across the junction. You need to steer around the cone, but should you stop for that sign? B+ uses the same camera for both decisions. The network estimates the road ahead. A separate detector reads the black-and-white AprilTag on the sign. The controller checks whether the sign faces the lane the car is taking.

[See the example frame](bplus.svg) · [Download the six-page PDF](../../output/pdf/duckietown-architecture.pdf) · [Offline viewer](index.html)

![Blue shows training and the two network outputs. Green follows the road. Orange checks traffic rules. The lower arrow returns the next frame and the previous command.](overview.png)

## Follow the arrows

**Start with the green loop.** Every step, the network reads four small images and four numbers. Those numbers tell it the last speed and turn commands and how far the car has progressed through a red-line stop. The encoder turns those inputs into 256 features shared by two small networks called heads.

- The **policy** suggests a speed and turn rate.
- The **geometry head** estimates the lane, its direction and nearby obstacles. Pure Pursuit aims at points on the lane, shifting them sideways to pass an obstacle. The points are 19, 31 and 44 cm ahead on the road. These distances describe the current view.
- The **orange path** reads signs and red stripes at higher resolution. It can slow the car down, block a turn or hold the car still. The next image and the command the car actually received feed the next step.

**Then read the blue row.** The simulator knows the true shape of the road. During training we use it to label images and demonstrate actions. When the car drives, it must estimate the shape from the camera.

## Pick a diagram

Open any SVG to zoom in. For the interactive version, save the HTML locally, open it in a browser and use the arrow keys. The diagrams and the [original simulator frame](../../results/bplus/side.png) are embedded in the file.

| Diagram | Question | Where to look in the code |
|---|---|---|
| [1 · System](01-system.svg) | How do trained weights become a driver? | [Load a checkpoint](../../scripts/eval_joint.py#L28) · [Build the controller](../../scripts/eval_bplus.py#L12) |
| [2 · Training](02-training.svg) | What does each head learn? | [Collect examples](../../scripts/collect_joint.py#L75) · [Encoder](../../models/risk_tdmpc2.py#L103) · [Losses](../../scripts/train_joint.py#L64) |
| [3 · Control](03-control.svg) | Who gets the final say on steering and stops? | [Control loop](../../scripts/eval_unseen_obs_apriltag.py#L301) · [Side view](../../perception/side_stop.py#L20) · [Stops](../../perception/route_stop.py#L115) · [Steering](../../models/lane_recovery.py#L119) · [Junctions](../../models/junction.py#L38) |
| [4 · Planning](04-planning.svg) | Which experiments predict the future? | [Choose an action](../../scripts/eval_joint.py#L58) · [Score a trajectory](../../models/risk_tdmpc2.py#L362) · [Plan](../../models/risk_tdmpc2.py#L424) · [Results](../geometry_world.md) |
| [5 · Evaluation](05-evaluation.svg) | What ran on the robot? | [Scoring](../../scripts/benchmark_metrics.py#L5) · [Stop audit](../../scripts/stop_audit.py#L43) · [Matched results](../../scripts/report_stop.py#L104) · [B+ driver](../../deploy_ros1_daffy/bplus/driver.py) |
| [6 · Earlier models](06-repository.svg) | How did the training setup change? | [Original loop](../../train.py#L301) · [Replay](../../buffers/replay_buffer.py#L14) · [Frozen encoders](../frozen_and_signs.md) · [Original ROS node](../../deploy_ros1_daffy/packages/risk_tdmpc2_driver/src/risk_tdmpc2_node.py#L302) |

## What do the names mean?

**B** learns to estimate road geometry. **B+** uses those estimates for steering. **both** adds the wide STOP detector and junction controller. **route** adds [lane-specific stopping and restart logic](../stop_control.md). Each of these B variants loads one B checkpoint. The original 128 × 128 checkpoints and the B+ 64 × 64 weights use different inputs and loaders.

In the comparison runs, C and D train a world model to predict three steps ahead. E and E+ use D’s weights to plan eight steps ahead with MPPI, a method that samples and scores candidate action sequences. B+ uses neither of those rollouts.

[Simulation scores](../../results/stop/summary.csv) measure closed-loop driving. The [robot test](../../deploy_ros1_daffy/bplus/README.md) measured inference on camera images with velocity publication disabled.
