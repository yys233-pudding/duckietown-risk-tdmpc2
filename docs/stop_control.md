# When should the car stop, and when should it go again?

A STOP sign can stay in view after the car starts moving. A second sign might face another lane. Both cases fooled the [earlier controller](bplus.md). We kept its camera, detector, junction controller and three B checkpoints, then changed how the car approaches a stop and pulls away. No retraining or online planning was involved.

![Passes by map for known and new starts](../results/stop/comparison.png)

## Did it work?

Each arrow compares the earlier controller (`both`) with the new one (`route`). Counts refer to episodes. An unfinished stop means the run ended while the car still owed a stop.

| Starts | Earlier passes | New passes | Collisions | Lane exits | Red-line violations | Unfinished stops |
|---|---:|---:|---:|---:|---:|---:|
| Original 162 | 147 (90.74%) | 159 (98.15%) | 1 → 0 | 0 → 0 | 4 → 0 | 9 → 0 |
| Additional 108 | 95 (87.96%) | 98 (90.74%) | 2 → 2 | 0 → 0 | 1 → 0 | 11 → 8 |
| **All 270 used in tuning** | **242 (89.63%)** | **257 (95.19%)** | 3 → 2 | 0 → 0 | 5 → 0 | 20 → 8 |
| **54 new runs** | **43 (79.63%)** | **46 (85.19%)** | 2 → 2 | 1 → 1 | 1 → 0 | 5 → 2 |

On known starts, 20 failures became passes and five passes became failures. The gain was 5.56 percentage points (paired 95% interval +0.74 to +10.74). Collisions fell from 1.11% to 0.74% (change −1.11 to 0 points). Before both remaining crashes, the estimated probability of an obstacle in the lane was near zero and the avoidance offset had reset. These occurred on `ETH_large_loop` (seed 67, start 5701) and `small_loop` (103, 6783).

`udem1_empty` improved most, from 30/45 to 40/45. On `4way`, all five violations disappeared but five runs ended mid-stop, leaving 40/45 passes, up from 38. Of 13 known failures, eight ended mid-stop (two signs and six lines), two crashed and three reached only 0.54 laps from `udem1_empty` start 1983.

**The new starts fell short of 95%.** Three failures became passes with no losses. The gain was 5.56 points (0 to +12.96). Both versions crashed in the same two runs. Combining both sets gives 285 → 303 passes out of 324 (87.96% → 93.52%) and 5 → 4 collisions. That total includes tuning data.

| New start | Failures | What happened |
|---|---:|---|
| `small_loop / 7901` | 2 | Seeds 67 and 103 collided in both versions. |
| `udem1_empty / 7942` | 3 | All three passed an obstacle and stopped correctly but reached only about 0.43 laps. |
| `4way / 7942` | 3 | Seeds 31 and 103 still owed a red-line stop. Seed 67 left the lane instead of timing out during a stop. The earlier exit on `udem1_empty / 7983` disappeared. |

Even fixing both unfinished stops would give at most 48/54. Branch choice and obstacle tracking after turns deserve the next review.

## Four changes to the controller

1. **Remember the approach.** The old logic remembered a sign for 12 frames and blocked new stops for 105. On a slow bend the car could still be approaching the same sign when that timer expired. We now integrate commanded speed and turn rate. After a stop we suppress a matching ID if the lane positions differ by less than 0.52 m, the heading cosine exceeds 0.25 and travel is under 1.6 m. A fresh detection must start a stop. Losing sight of the sign cannot cancel the 30-frame hold.
2. **Check the lane.** From the tag pose, an 8° sign angle and 0.175 m roadside offset, we infer the lane direction. We compare it with the turn arc and the predicted near and far lane. The usual trigger distance is 0.50 m. On sharp, offset approaches it extends to 0.65 or 0.74 m because the wide detector runs every third frame. Only the first STOP in the list gets checked. Overlapping signs remain a limitation.
3. **Brake earlier.** A distant red stripe lowers the normalized speed cap toward 0.275 and scales steering with speed. After one completed line stop, a partial stripe at the right edge can also count as an early warning. The original stop zone, timer and violation test stay fixed.
4. **Restart in the right direction.** Steering follows the speed the car can reach, with a maximum speed increase of 0.22 per step. If a reliable ground projection of the red stripe shows a heading error above about 24°, the car straightens over the first 0.20 m. This assumes a calibrated camera, level ground and the simulated motion model.

[Stop controller](../perception/route_stop.py) · [Evaluation](../scripts/eval_bplus.py) · [Frame logging](../scripts/stop_trial.py)

## How often did the car stop for the right sign?

A pass requires at least one valid STOP. It can still hide a missed sign. We checked each approach separately using simulator poses recorded **after** the controller chose an action.

- **Known starts.** Triggers fell from 500 to 485. Pairs separated by at most 190 steps fell from five to zero. The earlier log lacks poses to prove those five were duplicates. All 485 new triggers had current visual evidence, 483 completed the hold, 460 matched a later crossing and 25 lacked enough subsequent travel to tell. We found no repeated trigger for a matched crossing. The car stopped for 460 of 469 directed crossings. All nine misses occurred in the first 0.95 m.
- **New starts.** Of 101 earlier triggers, 87 matched, four diverged and ten were inconclusive. Of 97 new triggers, 89 matched, none diverged and eight were inconclusive. Neither version showed confirmed repeats. Short intervals fell from one to zero. The new car covered 89 of 95 crossings, missing six within the first 0.95 m.

A crossing requires forward motion past the sign, heading within 60° of its lane and lateral error below 0.29 m. A projected detection must match a unique true sign within 0.12 m. We look up to 1.6 m ahead for the corresponding crossing. Multiple triggers for one crossing count as repeats. These checks are diagnostic and never change the score.

## How to reproduce the comparison

We tested 90 known and 18 new physical starts across six fixed layouts with seeds 31, 67 and 103. We resampled starts within each map 10,000 times, keeping all seeds together. The intervals describe these maps and models. Zero observed violations cannot establish zero risk.

[ObsTag-v2](../scripts/benchmark_metrics.py) keeps the 800–1,100 step limits. A pass requires one net lap, an overtake, a STOP and, on town maps, a red-line stop. Crashes, lane exits, line violations and outstanding stops fail the episode.

All known starts ran in simulation during this round. For late rule changes we reused episodes only where the logs ruled out any changed action, allowing for rounding. The last 0.65 m rule could affect 26 runs on `ETH_large_loop`. We reran all 45 there. The other 225 were unaffected. Both versions ran in full on fresh starts. Slower restarts and faster straight approaches each caused more unfinished stops in trials. Concurrent loads differed, so these timings cannot predict robot latency.

[Summary](../results/stop/summary.csv) · [By map](../results/stop/by_map.csv) · [By seed](../results/stop/by_seed.csv) · [Paired changes](../results/stop/contrasts.csv) · [Failures](../results/stop/changes.csv) · [Episodes](../results/stop/episodes.csv) · [Stops](../results/stop/stops.csv) · [Audit logic](../scripts/stop_audit.py)

Rebuild the tables and plots from the archive at the repository root.

```bash
python -m scripts.report_stop
python -m scripts.plot_bplus results/stop
python -m unittest discover -s tests
```

For a new simulation, use an empty directory and the local `duckietown-daffy-m4:v6` image. The known baseline comes from the earlier archive. Both versions run on the new starts.

```bash
export STOP_OUT=runs/stop/reproduction
STOP_PACKETS="701 1901 2601 5701 6701 7901" bash scripts/run_stop.sh
STOP_PACKETS=7901 STOP_MODE=both bash scripts/run_stop.sh
python -m scripts.report_stop --source "$STOP_OUT" --out "$STOP_OUT/report"
python -m scripts.plot_bplus "$STOP_OUT/report"
```
