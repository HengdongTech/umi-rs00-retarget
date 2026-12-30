#!/bin/bash
# This environment belongs only to the child process. No Apex domain or VR topics.
set -e
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source /opt/ros/humble/setup.bash
source /home/nvidia/taccap_ws/install/local_setup.bash
unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE ROS_NAMESPACE APEX_ROS_NAMESPACE
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=86 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_LOG_DIR="$project_root"/runs/rs00/ros_logs OPENBLAS_NUM_THREADS=1
cd "$project_root"
exec /usr/bin/python3 -B "$@"
