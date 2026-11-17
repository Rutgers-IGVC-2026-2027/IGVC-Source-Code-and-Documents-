# FAST-LIO2 IMU simulation benchmark

Compare Gazebo-truth leveling and FAST-LIO2 leveling with identical cloud
points, timestamps, and detector settings. The benchmark runs separately
from the normal navigation launch. It creates an isolated, simulation-only
drive for each scene and records LiDAR, IMU, ground truth, and camera frames.

## Requirements

Use the team ROS 2 Jazzy and Gazebo environment with Python NumPy, SciPy,
OpenCV, PyYAML and Matplotlib. The capture and video steps use an X11
display with working Gazebo and RViz rendering. Video capture also needs X11
development headers and a C compiler.

The estimator used FAST-LIO ROS 2 revision
`cc3c9e8b1469b33b8072764d6db2348ed6dc597f`. Build it externally with its
ikd-Tree submodule and the Livox ROS 2 message interfaces. The verified Jazzy
build uses C++17, removes legacy C++ standard flags, replaces the unused
`pcl_ros` dependency with `tf2_ros` in CMake and the manifest, and uses the
`tf2_ros/transform_broadcaster.hpp` header. Set `IMU_ESTIMATOR_SETUP` to
that install's `setup.bash` and
`IMU_DETECTOR_BINARY` to the team C++ `obstacle_detector` built from the
matching checkout. Gazebo provides both input streams.

## Run

From this directory, create a fresh external run directory and set the two
dependency paths. Use the available X11 session for capture and proof.

```sh
export IMU_ESTIMATOR_SETUP=/path/to/fast-lio/install/setup.bash
export IMU_DETECTOR_BINARY=/path/to/igvc/install/igvc_blender_course/lib/igvc_blender_course/obstacle_detector
run_dir=/path/to/recordings/imu-sim-run
mkdir "$run_dir"

bash run-capture.sh "$run_dir" straight oblique barrel flat
bash run-replay.sh "$run_dir" straight oblique barrel flat
python3 score.py "$run_dir"
bash run-proof.sh "$run_dir" straight oblique barrel flat
```

The runners reserve localhost ROS domains 171–179. Run one benchmark at a
time on the NUC. The generated worlds, recordings, logs, and videos stay in
the run directory. Set `IMU_BENCHMARK_OUTPUT=benchmark-repeat` for another
replay without replacing the first run. Each scene retains the exact detector
and estimator parameters, per-scan joins, and topic output.

The scorer writes a JSON summary and a scorecard. It returns status 1 when
a threshold fails. Continue to the proof command to inspect failed scenes.
The benchmark uses a 10 Hz Gazebo snapshot cloud, a 200 Hz simulated IMU,
and synthetic ring indices. Physical packet timing and rolling-scan
distortion require a separate dataset.

## Recorded baseline

At `75f0743`, each detector branch returned 603/603 post-startup results and
detected the barrel in all 77 visible scans. The highest FAST-LIO2
scene-level p95 was 0.32 degrees of pitch error, 4.7 cm of position error
after initial alignment, and 88 ms of scan-to-detector latency. Four oblique
frames had ramp points classified as obstacles in both branches. They
reproduced on the raw Gazebo input and on a repeat replay at the same
timestamps. The oblique scene is expected to fail until the shared
classification issue is fixed.
