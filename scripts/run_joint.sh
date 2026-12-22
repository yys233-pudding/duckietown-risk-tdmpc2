#!/usr/bin/env bash
# One independent, single-threaded CPU worker per map.
set -eu
mkdir -p runs/joint
log=$(mktemp -d runs/joint/logs-XXXXXX)
echo "$log"
pids=()
for map in ${JOINT_MAPS:-Montreal_loop ETH_large_loop small_loop Caltech_loop01 udem1_empty 4way}; do
  docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
    -e JOINT_ARMS="${JOINT_ARMS:-D D+ E B B+ A C E+}" -e JOINT_SEEDS="${JOINT_SEEDS:-31 67 103}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e LP_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 \
    -e OPENCV_FOR_THREADS_NUM=1 -e OPENBLAS_NUM_THREADS=1 -e DISPLAY=:99 \
    duckietown-daffy-m4:v6 bash -ec '
      Xvfb :99 -screen 0 640x480x24 >/tmp/display.log 2>&1 &
      sleep 1
      map=$1; shift
      # Reclaim renderer contexts and model memory after each arm.
      for seed in $JOINT_SEEDS; do
        for arm in $JOINT_ARMS; do
          python -u -m scripts.eval_joint "$map" "$@" --seeds "$seed" --arms "$arm"
        done
      done
    ' run "$map" "$@" > "$log/$map.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
