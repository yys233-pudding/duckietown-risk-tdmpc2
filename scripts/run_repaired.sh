#!/usr/bin/env bash
# Run from the repository root in an environment with gym-duckietown and Xvfb.
set -euo pipefail
out="${1:-runs/repaired/full}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec > >(tee "$out/pipeline.log") 2>&1
trap 'echo "Failed at line $LINENO" > "$out/FAILED"' ERR
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1
if [[ -z "${DISPLAY:-}" ]]; then
    export DISPLAY=:99
    Xvfb :99 -screen 0 640x480x24 >"$out/display.log" 2>&1 &
    display_pid=$!
    trap 'kill "$display_pid" 2>/dev/null || true' EXIT
    sleep 1
fi
python -m unittest discover -s tests
python -u -m scripts.train_v82_colab_l4 --out "$out/model"
for arm in baseline candidate; do
    ckpt=weights/v82_hires_overlay_128.pt
    if [[ "$arm" == candidate ]]; then ckpt="$out/model/latest.pt"; fi
    python -u -m scripts.eval_unseen_obs_apriltag --cfg configs/v82_overlay.yaml \
        --ckpt "$ckpt" --out_dir "$out/$arm" --mode both --seed 701 --n_eps 3
    python -m scripts.report_obstag "$out/$arm" --plot
done
python -m scripts.report_obstag "$out/candidate" --baseline "$out/baseline"
python -m scripts.plot_paired "$out"
echo "Complete" > "$out/DONE"
