#!/bin/bash
set -eu
cd "$(dirname "$0")"
case "${1:-test}" in
  test) set -- --frames "${2:-60}" ;;
  drive) set -- --drive ;;
  *) echo "Use ./run.sh test [frame_count] or ./run.sh drive" >&2; exit 2 ;;
esac
test -f np/numpy/__init__.py
sha256sum --quiet -c SHA256SUMS
exec docker run --rm --name duck1-bplus --network host --entrypoint bash \
  -e ROS_MASTER_URI=http://localhost:11311 -e VEHICLE_NAME=duck1 \
  -e LD_PRELOAD=/usr/local/lib/python3.8/dist-packages/torch.libs/libgomp-804f19d4.so.1.0.0 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
  -v "$PWD:/app:ro" -w /app risk-tdmpc2-daffy:arm64v8 -ec '
   source /opt/ros/noetic/setup.bash
   source /code/catkin_ws/devel/setup.bash
   export PYTHONPATH=/app:/app/np:$PYTHONPATH
   exec python3 -u driver.py "$@"
  ' run "$@"
