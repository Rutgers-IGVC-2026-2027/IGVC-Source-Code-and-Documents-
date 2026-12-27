# FAST-LIO2 ramp-leveling benchmark (`imu_sim`)

Compares Gazebo ground-truth tilt against **FAST-LIO2** (external LiDAR + IMU estimator) on identical recorded point clouds, timestamps, and detector settings.

## Requirements

- ROS 2 Jazzy, Gazebo, X11 display, `numpy`, `scipy`, `opencv`, `pyyaml`, `matplotlib`
- External FAST-LIO2 build (`IMU_ESTIMATOR_SETUP=/path/to/install/setup.bash`)
- Built C++ `obstacle_detector` (`IMU_DETECTOR_BINARY=/path/to/obstacle_detector`)

## Run

```sh
run_dir=/path/to/recordings/imu-sim-run
mkdir -p "$run_dir"
bash run-capture.sh "$run_dir" straight oblique barrel flat
bash run-replay.sh  "$run_dir" straight oblique barrel flat
python3 score.py    "$run_dir"
bash run-proof.sh   "$run_dir" straight oblique barrel flat   # records side-by-side RViz videos
```

Uses localhost ROS domains `171`–`179`. Run one benchmark at a time.
