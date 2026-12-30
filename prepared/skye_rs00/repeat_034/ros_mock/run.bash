#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1
build=/home/nvidia/taccap_ws/build/taccap_follower_sensors
src=/home/nvidia/taccap_ws/src/taccap_follower_sensors
sdk=/home/nvidia/Projects/taccap-gripper/cpp
ros=/opt/ros/humble
g++ -std=c++17 -O0 -DFMT_LOCALE -DFMT_SHARED -DSPDLOG_FMT_EXTERNAL \
    -Ilocal -I"$src/src" -I"$sdk/tests" -I"$sdk/include" -I"$build/sdk/cpp/include" \
    -I"$build/rosidl_generator_cpp" -I"$ros/src/gtest_vendor/include" -I/usr/include/opencv4 \
    -I"$ros/include"/{rosidl_runtime_cpp,rosidl_runtime_c,rcutils,rosidl_typesupport_interface,std_msgs,rmw,builtin_interfaces} \
    mock.cpp "$build/gtest/libgtest_main.a" "$build/gtest/libgtest.a" \
    -L"$build/sdk/cpp" "-Wl,-rpath,$build/sdk/cpp" -ltaccap_core -lfmt -lutil -pthread -latomic \
    -o mock
./mock 2>fake-sdk.log | tee results.log
