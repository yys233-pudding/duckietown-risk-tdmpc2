#!/usr/bin/env bash
# One worker per map. Release GL contexts and model memory between arms.
set -eu
mkdir -p runs/ablation
log=$(mktemp -d runs/ablation/logs-XXXXXX)
echo "$log"
if [ "$#" = 0 ]; then
  set -- pursuit policy policy+ mppi mppi+
  for seed in 31 67 103; do
    for algo in bc sac free wm; do set -- "$@" "${algo}_$seed" "${algo}_$seed+"; done
  done
fi
pids=()
for map in ${ABLATION_MAPS:-Montreal_loop ETH_large_loop small_loop Caltech_loop01 udem1_empty 4way}; do
  docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
    -e PYTHONDONTWRITEBYTECODE=1 -e LP_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 \
    -e OPENCV_FOR_THREADS_NUM=1 -e OPENBLAS_NUM_THREADS=1 -e DISPLAY=:99 \
    -e ABLATION_WEIGHTS="${ABLATION_WEIGHTS:-runs/ablation/weights}" \
    -e ABLATION_OUT="${ABLATION_OUT:-runs/ablation/eval}" \
    -e WAIT_TRAINING="${WAIT_TRAINING:-0}" \
    duckietown-daffy-m4:v6 bash -ec '
      Xvfb :99 -screen 0 640x480x24 >/tmp/display.log 2>&1 &
      sleep 1
      map=$1
      shift
      for arm in "$@"; do
        if [[ "$WAIT_TRAINING" == 1 && "$arm" == *_* ]]; then
          while [ ! -s "$ABLATION_WEIGHTS/${arm%+}.json" ]; do
            if grep -q "^Traceback" runs/ablation/training.log; then exit 2; fi
            sleep 15
          done
        fi
        echo "Running $map $arm"
        python -u -m scripts.ablation_eval "$map" "$arm" --resume --weights "$ABLATION_WEIGHTS" --out "$ABLATION_OUT"
      done
    ' run "$map" "$@" > "$log/$map.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
