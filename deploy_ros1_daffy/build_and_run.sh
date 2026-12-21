#!/usr/bin/env bash
set -euo pipefail

# Helper script to build and run the Duckietown (daffy / ROS1) Risk-Aware TD-MPC2 Docker node.
# Must be run from anywhere inside the repository.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<EOF
Usage:
  1) Laptop/Mac WiFi Offload (easiest! runs full MPPI on laptop, zero CPU load on Duckiebot):
     ./build_and_run.sh offload <DUCKIEBOT_NAME> [stage4|stage3|stage2|stage1] [mppi|policy]

  2) Cross-build ARM64 image for Duckiebot DB21M (Jetson Nano / Orin Nano / RPi4-64):
     ./build_and_run.sh build-arm64

  3) Run on-board directly on Duckiebot (SSH into Duckiebot first):
     ./build_and_run.sh run-onboard <DUCKIEBOT_NAME> [stage4|stage3|stage2|stage1] [mppi|policy]
EOF
}

resolve_ckpt() {
  local stage="${1:-v82}"
  case "${stage}" in
    stage1)         echo "${PROJECT_ROOT}/runs/stage1_a100/latest.pt" ;;
    stage2)         echo "${PROJECT_ROOT}/runs/v63_m4/stage2/best.pt" ;;
    stage2-v61)     echo "${PROJECT_ROOT}/backups/v62_verified_20261201/stage2_v61_best.pt" ;;
    stage3)         echo "${PROJECT_ROOT}/runs/v3_a100/stage3/best.pt" ;;
    stage4)         [[ -f "${PROJECT_ROOT}/weights/stage4_v63_smooth_84.pt" ]] && echo "${PROJECT_ROOT}/weights/stage4_v63_smooth_84.pt" || echo "${PROJECT_ROOT}/runs/v63_m4/stage4/best.pt" ;;
    stage4-v62)     echo "${PROJECT_ROOT}/backups/v62_verified_20261201/stage4_v62_best.pt" ;;
    v7|generalist)  echo "${PROJECT_ROOT}/runs/v7_m4/generalist/best.pt" ;;
    v71)            echo "${PROJECT_ROOT}/runs/v71_m4/allrounder/best.pt" ;;
    v72|allrounder) echo "${PROJECT_ROOT}/runs/v72_m4/allrounder/best.pt" ;;
    v8|hires)       echo "${PROJECT_ROOT}/runs/v8_m4/hires/latest.pt" ;;
    v81|hires-mppi) [[ -f "${PROJECT_ROOT}/weights/v81_hires_mppi_128.pt" ]] && echo "${PROJECT_ROOT}/weights/v81_hires_mppi_128.pt" || echo "${PROJECT_ROOT}/runs/v81_m4/hires_mppi/best.pt" ;;
    v82|overlay)    [[ -f "${PROJECT_ROOT}/weights/v82_hires_overlay_128.pt" ]] && echo "${PROJECT_ROOT}/weights/v82_hires_overlay_128.pt" || echo "${PROJECT_ROOT}/runs/v82_l4/hires_overlay/best.pt" ;;
    *)              echo "${stage}" ;;
  esac
}

CMD="${1:-}"
if [[ -z "${CMD}" ]]; then
  usage
  exit 1
fi

case "${CMD}" in
  offload)
    BOT_NAME="${2:?Missing <DUCKIEBOT_NAME>, e.g. db21m}"
    STAGE="${3:-stage4}"
    MODE="${4:-mppi}"
    CKPT="$(resolve_ckpt "${STAGE}")"
    if [[ ! -f "${CKPT}" ]]; then
      echo "ERROR: Checkpoint not found: ${CKPT}" >&2
      exit 1
    fi

    ARCH_TAG="amd64"
    if [[ "$(uname -m)" == "arm64" || "$(uname -m)" == "aarch64" ]]; then
      ARCH_TAG="arm64v8"
    fi

    echo "[1/2] Building Duckietown daffy ROS1 image (${ARCH_TAG})..."
    docker build \
      -f "${SCRIPT_DIR}/Dockerfile" \
      --build-arg "ARCH=${ARCH_TAG}" \
      -t "risk-tdmpc2-daffy:${ARCH_TAG}" \
      "${PROJECT_ROOT}"

    # Detect local LAN IP reachable by Duckiebot
    LOCAL_IP="$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || echo '127.0.0.1')"
    echo "[2/2] Launching offload container -> ROS_MASTER_URI=http://${BOT_NAME}.local:11311 (ROS_IP=${LOCAL_IP})"
    echo "      Checkpoint : ${CKPT}"
    echo "      Mode       : ${MODE} | Safe initial max_v=0.30 m/s"
    echo "      Tip        : Press 'a' in dts keyboard_control to engage autonomous mode, 's' for E-stop!"

    docker run --rm -it \
      --name "risk-tdmpc2-${BOT_NAME}" \
      --network host \
      -e "ROS_MASTER_URI=http://${BOT_NAME}.local:11311" \
      -e "ROS_IP=${LOCAL_IP}" \
      -e "VEHICLE_NAME=${BOT_NAME}" \
      -e "INFERENCE_MODE=${MODE}" \
      -e "MAX_V_PHYS=0.30" \
      -e "MAX_OMEGA_PHYS=4.5" \
      -e "MPPI_SAMPLES=64" \
      -e "MPPI_ITERS=2" \
      -v "${CKPT}:/weights/model.pt:ro" \
      "risk-tdmpc2-daffy:${ARCH_TAG}"
    ;;

  build-arm64)
    echo "[buildx] Cross-building linux/arm64 image for Duckiebot (Jetson / RPi4-64)..."
    docker buildx build \
      --platform linux/arm64 \
      -f "${SCRIPT_DIR}/Dockerfile" \
      --build-arg "ARCH=arm64v8" \
      -t "risk-tdmpc2-daffy:arm64v8" \
      --load \
      "${PROJECT_ROOT}"
    echo "Done! Transfer to Duckiebot via:"
    echo "  docker save risk-tdmpc2-daffy:arm64v8 | gzip | ssh duckie@<BOT>.local 'gunzip | docker load'"
    ;;

  run-onboard)
    BOT_NAME="${2:?Missing <DUCKIEBOT_NAME>, e.g. db21m}"
    STAGE="${3:-stage4}"
    MODE="${4:-policy}"
    CKPT="$(resolve_ckpt "${STAGE}")"

    docker run --rm -it \
      --name "risk-tdmpc2-onboard" \
      --network host \
      -e "ROS_MASTER_URI=http://localhost:11311" \
      -e "VEHICLE_NAME=${BOT_NAME}" \
      -e "INFERENCE_MODE=${MODE}" \
      -e "MAX_V_PHYS=0.30" \
      -e "MAX_OMEGA_PHYS=4.5" \
      -e "MPPI_SAMPLES=64" \
      -e "MPPI_ITERS=2" \
      -v "${CKPT}:/weights/model.pt:ro" \
      "risk-tdmpc2-daffy:arm64v8"
    ;;

  *)
    usage
    exit 1
    ;;
esac
