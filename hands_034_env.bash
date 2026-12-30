#!/bin/bash
# This environment belongs only to the child process. No Apex domain or VR topics.
set -e
source /opt/ros/humble/setup.bash
source /home/nvidia/taccap_ws/install/local_setup.bash
unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE ROS_NAMESPACE APEX_ROS_NAMESPACE
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=86 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_LOG_DIR=/home/nvidia/Projects/umi_replay/runs/rs00/ros_logs OPENBLAS_NUM_THREADS=1
cd /home/nvidia/Projects/umi_replay
exec /usr/bin/python3 -B "$@"
