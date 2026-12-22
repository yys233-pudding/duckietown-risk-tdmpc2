#!/usr/bin/env bash
# Run from the repository root with the local daffy simulation image.
set -eu
out=${1:?Supply an output directory followed by evaluator arguments}
shift
mkdir -p "$out"
pids=()
for map in Montreal_loop ETH_large_loop small_loop Caltech_loop01 udem1_empty 4way; do
  docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
    -e LP_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 \
    -e OPENCV_FOR_THREADS_NUM=1 -e OPENBLAS_NUM_THREADS=1 -e DISPLAY=:99 \
    duckietown-daffy-m4:v6 bash -c '
      Xvfb :99 -screen 0 640x480x24 >/tmp/display.log 2>&1 &
      sleep 1
      exec python -u -m "$@"
    ' run scripts.eval_unseen_obs_apriltag --maps "$map" --out_dir "$out" "$@" \
    > "$out/$map.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
