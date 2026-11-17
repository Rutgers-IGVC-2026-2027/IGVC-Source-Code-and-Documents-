#!/usr/bin/env bash
set -eo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd -P)"
source "$source_dir/run-common.sh"
benchmark_paths "$@"
shift
: "${IMU_ESTIMATOR_SETUP:?Set IMU_ESTIMATOR_SETUP to the FAST-LIO install setup.bash}"
: "${IMU_DETECTOR_BINARY:?Set IMU_DETECTOR_BINARY to the team obstacle_detector executable}"
detector_binary="$(realpath -e "$IMU_DETECTOR_BINARY")"
test -x "$detector_binary"
output_name="${IMU_BENCHMARK_OUTPUT:-benchmark}"
case "$output_name" in ""|.|..|*/*) exit 64;; esac
source /opt/ros/jazzy/setup.bash
source "$IMU_ESTIMATOR_SETUP"
estimator_binary="$(ros2 pkg prefix fast_lio)/lib/fast_lio/fastlio_mapping"
test -x "$estimator_binary"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for scene in "$@"; do
  case "$scene" in flat) domain=175;; straight) domain=176;; oblique) domain=177;; barrel) domain=178;; *) exit 64;; esac
  (
    dir="$run_dir/$scene"
    output="$dir/$output_name"
    mkdir "$output" "$output/ros-log"
    export ROS_DOMAIN_ID="$domain" GZ_PARTITION="${partition}-replay-$scene" ROS_LOG_DIR="$output/ros-log"
    cp "$source_dir/estimator.yaml" "$source_dir/detector.yaml" "$output/"
    cd "$output"
    estimator= truth= lio= player=
    stop() {
      for pid in "$player" "$lio" "$truth" "$estimator"; do
        if [ -n "$pid" ]; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
      done
      wait || true
    }
    trap stop EXIT
    setsid timeout -k 4 65 "$estimator_binary" \
      --ros-args --params-file estimator.yaml > estimator.log 2>&1 & estimator=$!
    detector() {
      exec timeout -k 4 65 "$detector_binary" --ros-args \
        --params-file detector.yaml -p input_topic:="/$1/input" -p target_frame:="${1}_body" \
        -p ground_fixed_frame:="${1}_level" -r /obstacles/status:="/$1/status" \
        -r /obstacles/clusters:="/$1/clusters" -r /terrain/inclined_ground:="/$1/incline" \
        -r /obstacles/filtered:="/$1/filtered" -r /obstacles/markers:="/$1/markers"
    }
    export detector_binary
    export -f detector
    setsid bash -c 'detector truth' > truth.log 2>&1 & truth=$!
    setsid bash -c 'detector lio' > lio.log 2>&1 & lio=$!
    setsid timeout -k 4 60 python3 "$source_dir/replay_benchmark.py" "$dir" "$output" > replay.log 2>&1 & player=$!
    wait "$player"
    cat replay.log
  )
done
