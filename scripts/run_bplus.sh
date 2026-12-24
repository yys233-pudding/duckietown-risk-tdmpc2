#!/usr/bin/env bash
set -eu
mkdir -p runs/bplus
log=$(mktemp -d runs/bplus/logs-XXXXXX)
echo "$log"
pids=()
for map in ${BPLUS_MAPS:-Montreal_loop ETH_large_loop small_loop Caltech_loop01 udem1_empty 4way}; do
  docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
    -e BPLUS_SEEDS="${BPLUS_SEEDS:-31 67 103}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e LP_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 \
    -e OPENCV_FOR_THREADS_NUM=1 -e OPENBLAS_NUM_THREADS=1 -e DISPLAY=:99 \
    duckietown-daffy-m4:v6 bash -ec '
      Xvfb :99 -screen 0 640x480x24 >/tmp/display.log 2>&1 &
      sleep 1
      map=$1; mode=$2; shift 2
      for seed in $BPLUS_SEEDS; do
          python -u -m scripts.eval_bplus "$map" "$mode" "$seed" "$@"
      done
    ' run "$map" "$@" > "$log/$map.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
