#!/bin/bash

set -eu
cd "$(dirname "$0")"
docker run --rm \
  --name duck1-fsm \
  --network host \
  -e ROS_MASTER_URI=http://localhost:11311 \
  -e VEHICLE_NAME=duck1 \
  -v "$PWD/bplus_fsm.yaml:/code/catkin_ws/src/dt-core/packages/fsm/config/fsm_node/bplus.yaml:ro" \
  duckietown/dt-core:daffy-arm64v8 \
  bash -c '
  set -e
  source /opt/ros/noetic/setup.bash
  source /code/catkin_ws/devel/setup.bash

  FSM_FILE=/code/catkin_ws/src/dt-core/packages/fsm/src/fsm_node.py

  sed -i "s/rospy.get_param(\"~nodes\")/rospy.get_param(\"~nodes\", {})/g" "$FSM_FILE"

  grep "get_param.*nodes" "$FSM_FILE"

  roslaunch fsm fsm_node.launch veh:=duck1 param_file_name:=bplus
  '
