#!/usr/bin/env bash
set -eu
arms=()
for seed in 31 67 103; do
  for method in random bc free wm; do arms+=("${method}_$seed"); done
done
ABLATION_WEIGHTS=${ABLATION_WEIGHTS:-runs/frozen/weights} \
ABLATION_OUT=${ABLATION_OUT:-runs/frozen/eval} \
  bash scripts/run_ablation.sh "${arms[@]}"
