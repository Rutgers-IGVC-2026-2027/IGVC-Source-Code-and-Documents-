#!/usr/bin/env bash
set -eo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "$source_dir/../.." && pwd -P)"
source "$source_dir/run-common.sh"
benchmark_paths "$@"
shift
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
: "${DISPLAY:?Set DISPLAY for the Gazebo camera and GPU LiDAR}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_SIM_RESOURCE_PATH="$repo/sim/gazebo/igvc_blender_course/models"
for scene in "$@"; do
  case "$scene" in flat) domain=171;; straight) domain=172;; oblique) domain=173;; barrel) domain=174;; *) exit 64;; esac
  (
    dir="$run_dir/$scene"
    mkdir "$dir" "$dir/tmp" "$dir/ros-log"
    export ROS_DOMAIN_ID="$domain" GZ_PARTITION="${partition}-capture-$scene"
    export ROS_LOG_DIR="$dir/ros-log" TMPDIR="$dir/tmp"
    python3 "$source_dir/prepare.py" "$repo" "$dir" "$scene" > "$dir/prepare.log" 2>&1
    read -r world robot x yaw < <(python3 -c 'import json,math,sys; c=json.load(open(sys.argv[1])); print(c["world"],c["robot"],c["start_x"],math.radians(c["start_yaw_deg"]))' "$dir/scene.json")
    sim= bridge= capture=
    stop() {
      for pid in "$capture" "$bridge" "$sim"; do
        if [ -n "$pid" ]; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
      done
      wait || true
    }
    trap stop EXIT
    setsid timeout -k 5 67 gz sim -s -r -v 3 "$dir/$world" >"$dir/gazebo.log" 2>&1 & sim=$!
    setsid timeout -k 4 66 ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$dir/bridge.yaml" >"$dir/bridge.log" 2>&1 & bridge=$!
    setsid timeout -k 4 57 python3 "$source_dir/capture.py" "$dir" >"$dir/capture.log" 2>&1 & capture=$!
    timeout -k 3 27 ros2 run ros_gz_sim create -world igvc_blender_6200 -name igvc_robot -file "$dir/$robot" -x "$x" -y 1 -z .01 -Y "$yaw" >"$dir/spawn.log" 2>&1
    wait "$capture"
    cat "$dir/capture.log"
  )
done
