# Does learning to predict the future make the car drive better?

We trained four policies on the same examples and gave one of them a planner. The largest gain came from asking the network to estimate the road it could already see. That took the policy from 62 to 100 passes in 162 runs. Adding a world model and future geometry brought it to 98. We then tried using the road estimates directly for steering.

![Success, collisions and single-thread inference time on six maps](../results/joint/comparison.png)

[Vector plot](../results/joint/comparison.pdf) · [Summary](../results/joint/summary.csv) · [Paired intervals](../results/joint/contrasts.csv) · [Maps](../results/joint/by_map.csv) · [Seeds](../results/joint/by_seed.csv) · [Episodes](../results/joint/episodes.csv)

## Five ways to train or run the car

For A–D the same kind of policy chooses speed and steering directly. During training, some groups also learn to estimate the road now or predict how the scene will change. E uses D’s exact weights and searches for a good action at each step with Model Predictive Path Integral control (MPPI). All groups share traffic rules, turn limits and red-line braking.

| Group | Change | Passes | Success | Crashes | Crash rate | Lane exits | Median / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Base policy | 62/162 | 38.27% | 70 | 43.21% | 11 | 1.305 / 1.396 |
| B | A + current geometry | 100/162 | 61.73% | 31 | 19.14% | 6 | 1.297 / 1.335 |
| C | A + world model | 73/162 | 45.06% | 59 | 36.42% | 10 | 1.295 / 1.363 |
| D | Both + future geometry | 98/162 | 60.49% | 34 | 20.99% | 5 | 1.298 / 1.339 |
| E | D with online MPPI | 17/162 | 10.49% | 106 | 65.43% | 33 | 152.907 / 184.435 |

**Geometry.** B gained 23.46 percentage points over A (paired 95% interval +17.90 to +29.01). With dynamics, adding current and future labels gained 15.43 points over C (+8.02 to +23.46).

**World model.** C gained 6.79 points over A (+1.24 to +12.35). D versus B changed success by −1.23 points (−4.94 to +2.47) and collisions by +1.85 points (−1.23 to +5.56). The three seeds changed by −5, +2 and +1 passes. The interaction (D−B)−(C−A) was −8.02 points (−14.81 to −1.23). We saw no extra benefit from combining these losses. Only D has future geometry supervision, so its independent effect remains unknown.

**Planning.** From D to E, four failures became passes but 85 passes became failures. Crashes per 100 m rose from 1.95 to 11.44. The planner scored 128 candidates over eight steps for four rounds using predicted return, risk and terminal value. It had no explicit lane cost. Training covered three steps and only seven of 27,022 transitions were terminal. Long rollouts and actions far from the demonstrations are plausible failure modes. We did not isolate them. The simulator waits for commands, so slow wall-clock inference alone cannot explain the crashes.

## What does the plus sign mean?

A plus means we read 12 road estimates from the same encoder while driving. Pure Pursuit aims at points ahead, shifting them to pass obstacles. The policy or MPPI helps set speed and can adjust steering by at most ±0.072. This changes both the information used and the steering rule. There is no separate LanePreview network.

| Group | Passes | Success | Crashes | Crash rate | Lane exits | Line violations | Median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| B+ | 124/162 | 76.54% | 1 | 0.62% | 6 | 3 | 1.395 / 1.447 |
| D+ | 126/162 | 77.78% | 2 | 1.23% | 6 | 1 | 1.417 / 2.203 |
| E+ | 128/162 | 79.01% | 3 | 1.85% | 9 | 0 | 152.215 / 156.546 |

We took **B+** forward because it ran quickly and had the fewest observed crashes. D+ gained two passes over B+ (interval −2.47 to +4.94 points), with two fewer line violations and one more crash. E+ gained another two passes (−1.85 to +4.32), with one more crash and three more exits. These counts are too small for a safety ranking.

D to D+ gained 17.28 points and cut crashes from 34 to two. On `4way` alone, passes rose from 7/27 to 23/27 and crashes fell from 17 to zero. All six D+ exits occurred on `udem1_empty`.

In 17 of 36 D+ failures, the only missing requirement was a STOP. Nine occurred on `Caltech_loop01` and eight on `small_loop`. No STOP appeared in the detection logs. B+ had 18 similar failures. This led to the [visibility study](bplus.md). A newly detected stop changes the later trajectory, so the [miss list](../results/joint/tag_only_misses.csv) cannot predict the number of recoverable passes.

## What we held fixed

- [Data collection](../scripts/collect_joint.py) produced 6,000 transitions on each of five maps. A Pure Pursuit expert used true geometry. We added noise to executed actions and retained the expert targets. A and C still see geometry indirectly through those targets. The final three trajectories per map supplied 2,978 validation transitions, leaving 26,790 three-step training windows.
- [Training](../scripts/train_joint.py) matched initialization and batch order for seeds 31, 67 and 103. Each run used 4,000 updates with batches of 32 and kept the final weights. Four RGB frames at 64 × 64 plus four state values feed a 256-dimensional representation. Common loss weights were 25 for imitation, 0.1 for the risk-aware policy and 0.25 for the sum of reward and cost critic losses.
- B and D learn lane offset, heading, positions and tangents at 19, 31 and 44 cm, occupancy on both sides and distances to present obstacles. C and D train three dynamics models on state consistency, reward and risk over three steps. D adds geometry loss on predicted states with weight 0.5.
- [Checkpoint metadata](../weights/joint/) records data, initialization, batch order and file hashes. C exports just encoder and policy. D retains planning modules for E. Online curriculum fields in the base configuration do not set offline training length. [Validation errors](../results/joint/training.csv)
- [Evaluation](../scripts/eval_joint.py) used a 480 × 480 camera at 75°, fixed obstacles, nine starts on each of six maps and three seeds. The 810 main and 486 supplementary runs reuse 54 physical starts. [ObsTag-v2](../scripts/benchmark_metrics.py) requires a lap, an overtake, a STOP and a red-line stop in town, with no collision, exit, violation or unfinished stop. Crash rates count episodes. Excluding the two training maps `4way` and `udem1_empty`, B passed 80/108 and D passed 77/108.
- The [paired analysis](../scripts/report_joint.py) checks starting poses and scores. We resampled starts within each map 10,000 times, keeping seeds and controllers together. Percentile intervals apply to these maps and models. Earlier 128 × 128, independent preview and wide-camera tests used different setups.

## How we timed inference

The [timing script](../scripts/latency_joint.py) ran after simulation in an ARM64 Linux container on an Apple M4 with PyTorch 2.5.1, one CPU thread and batch size one. We shuffled 24 controller/seed combinations, warmed each up 12 times and used ten stacks from each of 15 validation trajectories. That gives 450 readings per group.

The timer covers tensor conversion, encoding, policy or planning and optional geometry. It excludes camera capture, resizing, tags, steering, rules, communication and simulation. Every E and E+ call exceeded the 66.7 ms budget at 15 Hz. All other calls fit. Small A–D differences reflect timing noise. `parallel_control_ms` includes rules and perception during concurrent simulation. Neither figure measures end-to-end robot latency. [Samples](../results/joint/latency.csv) · [Timing metadata](../results/joint/latency.json)

## Reproduce the results

Check the archive from the repository root without a simulator.

```bash
python -m unittest discover -s tests
python -m scripts.report_joint
python -m scripts.plot_joint
```

For closed-loop runs with released weights, use Docker, Xvfb and the local `duckietown-daffy-m4:v6` image. This example reuses recorded timing.

```bash
bash scripts/run_joint.sh --weights weights/joint --out runs/replay-joint --resume
mkdir -p runs/tables
cp results/joint/inputs.npz results/joint/latency.csv results/joint/latency.json runs/tables/
python -m scripts.report_joint --source runs/replay-joint --folder runs/tables
python -m scripts.plot_joint runs/tables
```

For retraining, start in a clean run directory. The raw replay and local image are separate dependencies. Collect under Xvfb first, then train on the MPS host. Different devices may produce slightly different weights.

```bash
for name in loop_empty ETHZ_loop zigzag_dists 4way udem1_empty; do
  python -m scripts.collect_joint "$name"
done
```

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m scripts.train_joint
bash scripts/run_joint.sh
python -m scripts.latency_joint --export --inputs runs/new/inputs.npz
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  -e LP_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 -e OPENBLAS_NUM_THREADS=1 \
  duckietown-daffy-m4:v6 python -m scripts.latency_joint \
  --inputs runs/new/inputs.npz --output runs/new/latency.csv
python -m scripts.report_joint --source runs/joint/eval --weights runs/joint/weights --folder runs/new
python -m scripts.plot_joint runs/new
```
