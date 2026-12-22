#!/usr/bin/env bash
set -eu
mkdir -p runs/sign
log=$(mktemp -d runs/sign/logs-XXXXXX)
echo "$log"
if [ "$#" = 0 ]; then set -- baseline calibrated recover wide; fi
pids=()
for map in ${SIGN_MAPS:-Montreal_loop ETH_large_loop small_loop Caltech_loop01 udem1_empty 4way}; do
  (
    if [ "${WAIT_FROZEN:-0}" = 1 ]; then
      until [ -s "runs/frozen/eval/wm_103/${map}_2601.json" ]; do sleep 8; done
    fi
    docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
      -e PYTHONDONTWRITEBYTECODE=1 -e LP_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=1 \
      -e OPENCV_FOR_THREADS_NUM=1 -e OPENBLAS_NUM_THREADS=1 -e DISPLAY=:99 \
      -e SIGN_SEEDS="${SIGN_SEEDS:-701 1901 2601}" -e SIGN_OUT="${SIGN_OUT:-runs/sign/eval}" \
      duckietown-daffy-m4:v6 bash -ec '
        Xvfb :99 -screen 0 640x480x24 >/tmp/display.log 2>&1 &
        sleep 1
        map=$1
        shift
        for arm in "$@"; do
          echo "Running $map $arm"
          python -u -m scripts.sign_trials "$map" "$arm" --out "$SIGN_OUT" --seeds $SIGN_SEEDS
        done
      ' run "$map" "$@"
  ) > "$log/$map.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
