# The original risk-aware TD-MPC2 design

Suppose a duck blocks the right lane just before a bend. Going straight is dangerous. Turning left might work, but only if the car can get back into its lane. The original controller learned to predict what each option would do, then compared short sequences of actions before moving.

This is the design behind the early experiments. [Measured outcomes](experiment_audit.md) and [the v10.0 driver](architecture/README.md) are documented separately. B+ uses its estimates of the current road directly for steering. The world model and planner below remain available for comparison.

![Original training loop, world model and later experiments](architecture/06-repository.svg)

## What goes into the model?

The [environment wrapper](../envs/duckietown_risk_wrapper.py) keeps four consecutive RGB frames. Stacking them gives the network clues about motion. Four more numbers record the previous speed and turn commands, normalized time spent stopped at a red line and a completion flag. The last two help the driver distinguish arriving at a line from pulling away.

The original design considered 64 × 64 and 84 × 84 images. Later v8 weights use 128 × 128. Use the resolution stored with the checkpoint. The output is a pair of normalized commands, forward speed $v$ in $[0,1]$ and turn rate $\omega$ in $[-1,1]$. The simulator or the robot’s kinematics node maps them to the wheels.

## How can the car predict motion without drawing future images?

The [model](../models/risk_tdmpc2.py) encodes the camera stack and state into a compact vector $z$. A **policy** proposes an action from that vector. A **world model** predicts how the vector will change if the car takes that action. A **planner** can call the model many times to compare alternatives.

| Component | What it does |
|---|---|
| Encoder | Four convolutional layers with 32, 64, 64 and 64 channels extract visual features. A projection combines them with the state. SimNorm normalizes small groups of the 256 features. Training can shift images slightly for augmentation. |
| Dynamics ensemble | Three networks predict the next state from the current state and action. The mean becomes the next input. Disagreement signals uncertainty. |
| Reward and value | A reward head estimates immediate progress. Five critics estimate longer-term return using 101 bins. |
| Cost and cost value | A cost head estimates immediate danger. Two cost critics estimate future accumulated risk. The larger estimate is used conservatively. |
| Auxiliary supervision | Simulator labels encourage the encoder to retain small road features. Early proposals included a semantic mask or a six-value geometry estimate. The later [B experiment](geometry_world.md) uses 12 road and obstacle values. |

The policy can run on its own after training. Doing so skips future predictions and online search. It still uses the trained encoder. The [frozen encoder study](frozen_and_signs.md) tests how useful those features are to a new policy.

## Eight ways a camera-based driver can fail

These were design concerns. Each response is a mitigation to test.

| What can go wrong? | Proposed response |
|---|---|
| An obstacle vanishes under the camera. | Remember recent frames and start moving aside before the gap shrinks to 25–35 cm. |
| The car stays in the opposing lane after passing. | Penalize road departures and prolonged time away from the home lane. |
| A moving duck changes direction. | Use disagreement between dynamics predictions as a warning. |
| A large obstacle hides a second one or a sign. | Limit speed during the pass to leave room for another decision. |
| The car rolls through a line or keeps stopping for it. | Track stop progress and whether the stop is complete. |
| Sudden commands cause slip and image blur. | Penalize abrupt changes and limit each command increment. |
| Planning misses a deadline or makes a confident mistake. | Measure complete control cycles, bound the search and check stale inputs independently. |
| Lighting, camera tilt or motor response differs on the robot. | Vary lighting, motor gain, trim and delay in simulation, then measure the actual robot. |

## How learning separates progress from risk

A reward encourages forward motion along the lane and penalizes lateral error $d$, heading error $\phi$ and abrupt command changes. The design includes a one-time bonus for completing a stop.

$$
r_t = w_v v_t\cos\phi_t - w_d |d_t| - w_\phi |\phi_t| - w_s \|a_t-a_{t-1}\|^2 + r_{\mathrm{stop}}
$$

A separate cost combines events with an early warning as the car approaches an obstacle. For example, with a safe distance of 0.30 m, an obstacle at 0.15 m gives a proximity cost of 0.5. Exact shaping varies by [configuration](../configs/default.yaml).

$$
c_t = \max\left(I_{\mathrm{crash}}, I_{\mathrm{off}}, I_{\mathrm{violation}}, \mathrm{clip}\left(1-d_{\mathrm{obs}}/d_{\mathrm{safe}},0,1\right)\right)
$$

### Training objectives

For a window of $H$ transitions the model combines several losses. The coefficients control their relative weights. Later experiments use their own settings.

$$
\mathcal L = \sum_{t=0}^{H-1}\lambda^t \left(\alpha_1 L_{\mathrm{cons}} + \alpha_2 L_R + \alpha_3 L_Q + \alpha_4 L_C + \alpha_5 L_{Q_c} + \alpha_6 L_{\mathrm{aux}}\right)_t
$$

**Consistency** compares each predicted state with the encoding of the actual next observation. The target is detached, so the error updates the prediction side.

$$
L_{\mathrm{cons}} = \frac{1}{M}\sum_{m=1}^M \left\|\hat z_{t+1}^{(m)}-\mathrm{sg}(E(o_{t+1}))\right\|_2^2
$$

**Reward and cost** use distributional cross-entropy for reward and binary cross-entropy for immediate cost. Reward critics fit a discounted target using the smaller estimate in a sampled set. Cost critics fit a squared-error target using the larger cost estimate. For a continuing transition and next policy action $a'$ the targets are

$$
y_Q=r_t+\gamma\min_{j\in S}\bar Q_j(z',a'),\qquad y_{Q_c}=c_t+\gamma_c\max_j \bar Q_{c,j}(z',a').
$$

Terminal transitions drop the future term. **Auxiliary labels** compare the road estimate with simulator measurements. They are available during training. The driver has to infer the road from its own observations.

**Policy learning** trades expected return against cost with a nonnegative multiplier $\nu$. An entropy term encourages exploration. The simplified objective is

$$
L_\pi = -\mathbb E_z [ Q(z,\pi(z)) - \nu Q_c(z,\pi(z)) + \beta \mathcal H(\pi(\cdot\mid z)) ].
$$

The training code also supports expert imitation. See the [actual update](../models/risk_tdmpc2.py) for scaling, masks and the dual update.

## How MPPI chooses one command

![Experiments A to E and the MPPI search loop](architecture/04-planning.svg)

Model Predictive Path Integral control (MPPI) samples short sequences, scores them and refines the distribution. In the [v8.2 evaluation](../configs/v82_overlay.yaml), it tries 128 sequences over eight steps for four rounds. The robot driver uses a smaller default budget.

1. Propose sequences from the policy and a noisy action distribution. Roll each forward through the dynamics ensemble.
2. Sum discounted rewards, subtract squared changes in speed and steering, and add the mean terminal reward value.
3. Average predicted costs and weighted model disagreement, then add half the largest terminal cost value scaled by $1-\gamma_c$. This score has no calibration as a crash probability.
4. Prefer candidates under the risk threshold and rank them by return minus half the configured risk penalty. If none qualify, rank all candidates using the full penalty. Up to 32 high-scoring sequences update the mean and spread using temperature weights.
5. Apply the first command and plan again after the next image. In evaluation, if even the least risky final candidate exceeds the emergency threshold, speed is multiplied by 0.4. This can leave the car moving. The planner does not recheck the risk of the final blended command.

## Revisit the original training plan

The [Colab notebook](../colab_quickstart.ipynb) covers the early v3 curriculum. Use a GPU runtime, store checkpoints in Drive and install the `daffy` branch of [gym-duckietown](https://github.com/duckietown/gym-duckietown/tree/daffy). Headless rendering uses Xvfb, OpenGL, `pyglet==1.5.11` and pyvirtualdisplay. The [dependency list](../requirements.txt) alone cannot supply the simulator.

For a local check of tensor shapes and updates, run this from the repository root. Mock observations cannot measure driving quality.

```bash
python train.py --mock --stage 2 --warmstart_steps 48 --batch_size 4 \
  --pretrain_updates 2 --total_steps 8 --eval_every 0 --save_dir runs/mock
```

The initial plan used around 20,000 clean demonstration steps and 20,000 perturbed steps near hazards, followed by 5,000–10,000 offline updates. The wrapper supplies reward, cost and auxiliary labels. The [replay buffer](../buffers/replay_buffer.py) samples continuous windows, including hazardous transitions. Later studies used smaller, documented budgets.

| Planned stage | Approximate steps | Target at the time |
|---|---:|---|
| 1 · Follow an empty lane | 80–100k | Three clean laps and lateral RMSE below 4 cm |
| 2 · Pass stationary obstacles | 100k | Over 95% successful passes and a return to the right lane |
| 3 · Stop and restart | 100k | Two-second holds, over 92% compliance and no deadlock |
| 4 · Moving obstacles and randomization | 120–150k | Under 5% collisions in the proposed tests |

These were goals. The [historical record](deployment_and_results.md) gives the observed results. Original planning estimates for 450,000 steps at batch size 256 were 2–3 hours on an A100, 3–4.5 on an L4 and 6–8 on a T4, with about 3.5–5 GB of GPU memory. Rendering and update frequency can dominate. The [timing experiment](geometry_world.md) documents the actual hardware and measured inference budget for the later models.

The proposed evaluation called for 50–100 runs on held-out maps with varied obstacle seeds, recording completion, speed, collisions, exits, stop compliance, lateral error, smoothness and planning time. Suggested comparisons included SAC or PPO, plain TD-MPC2, removing auxiliary labels and removing ensemble disagreement. The [experiments we actually ran](ablation.md) used matched starts and a narrower set of questions.

Before any transfer to a physical robot, check camera intrinsics, mounting angle, motor gain and trim. Adapting a small part of the encoder or dynamics model from 5–10 minutes of manually driven data was a proposed follow-up. The [B+ robot guide](../deploy_ros1_daffy/bplus/README.md) lists what has been verified so far.
