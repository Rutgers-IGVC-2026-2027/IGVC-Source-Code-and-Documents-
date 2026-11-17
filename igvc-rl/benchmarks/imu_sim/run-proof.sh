#!/usr/bin/env bash
set -eo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd -P)"
source "$source_dir/run-common.sh"
benchmark_paths "$@"
shift
source /opt/ros/jazzy/setup.bash
: "${DISPLAY:?Set DISPLAY for native RViz capture}"
export ROS_DOMAIN_ID=179 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION="${partition}-proof" ROS_LOG_DIR="$run_dir/proof-ros-log"
cd "$run_dir"
mkdir -p "$ROS_LOG_DIR"
cc -O2 -Wall -Wextra -fPIC -shared "$source_dir/rviz-window.c" -o rviz-window.so -lX11
timeout --signal=INT -k 12 150 python3 "$source_dir/rviz_proof.py" "$PWD" "$@"
