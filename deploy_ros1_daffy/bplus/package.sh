#!/bin/bash
# Run in the source checkout. The robot's numpy 1.24.4 runtime lives beside the package.
set -eu
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
mkdir -p "$d"/{configs,envs,models,perception,weights/joint}
cp envs/{__init__,duckietown_risk_wrapper}.py "$d/envs/"
cp models/{__init__,risk_tdmpc2,junction,lane_recovery}.py "$d/models/"
cp perception/{__init__,apriltag_signs,side_stop,sim_stop,route_stop}.py "$d/perception/"
cp configs/apriltagsDB.yaml "$d/configs/"
cp weights/joint/B_31.{pt,json} "$d/weights/joint/"
cp deploy_ros1_daffy/bplus/{driver.py,controller.py,bplus_fsm.yaml,run.sh,start-fsm.sh,drive-bplus.sh,test-bplus.sh} "$d/"
(
 cd "$d"
 find . -type f ! -name SHA256SUMS | LC_ALL=C sort | while read -r p; do shasum -a 256 "$p"; done >SHA256SUMS
)
COPYFILE_DISABLE=1 tar --format=ustar -czf - -C "$d" .
