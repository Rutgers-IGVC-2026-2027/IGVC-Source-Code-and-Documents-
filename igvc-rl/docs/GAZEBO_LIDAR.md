# Gazebo 3D LiDAR and RViz2

The dynamic robot has a simulated GPU LiDAR with 640 horizontal samples over 360°,
32 vertical channels from -30° to +15°, a requested rate of 10 Hz, and a 0.1–20 m
range. Its nominal mounting height is 0.60 m. These are generic simulation settings,
not a calibrated model of a particular physical sensor.

Gazebo generates the 3D cloud directly. The ROS bridge exposes `/lidar/points` as
`sensor_msgs/msg/PointCloud2`, including XYZ, intensity, and ring fields. A complete
scan contains 20,480 samples arranged as 640 columns by 32 rows. Rays without valid
returns can contain nonfinite coordinates; downstream processing should exclude
those samples. The cloud is raw and may include ground and returns from the robot.
Coordinates are in `lidar_link`: X forward, Y left, Z up. On level ground, pavement
returns are approximately Z=-0.60 m in that frame; transform to `world` before
applying an absolute ground-height threshold.

## Build

On Ubuntu 24.04 / ROS 2 Jazzy / Gazebo Harmonic, from the repository root:

```bash
source /opt/ros/jazzy/setup.bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-rviz2 ros-jazzy-tf2-ros \
  ros-jazzy-sensor-msgs-py
colcon build --base-paths sim/gazebo/igvc_blender_course --symlink-install
source install/setup.bash
```

## Run with RViz2

```bash
export ROS_DOMAIN_ID=87
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION=igvc_lidar_3d
ros2 launch igvc_blender_course robot_sim.launch.py gui:=false rviz:=true
```

This runs the Gazebo server with headless sensor rendering and opens an interactive
RViz2 window. Use `gui:=true` to also open the Gazebo GUI. Both modes require working
graphics support. Add `navigation:=true` to let the A* controller drive while viewing
the cloud. With navigation disabled the robot remains at its starting pose.
The existing `ramp:=true` and `ramp_mode:=course` options can be combined with
`rviz:=true`; see [ramp instructions](../sim/gazebo/igvc_blender_course/RAMP.md).

The saved RViz configuration uses:

- Fixed frame: `world`.
- PointCloud2 topic: `/lidar/points`, best-effort reliability.
- A faint raw cloud colored by world Z height, plus bright obstacle clusters and boxes.
- A grid and TF axes, with the camera following `base_link`.

To open RViz separately for an already running robot simulation, source the same
setup files and use the same environment exports in another terminal:

```bash
ros2 launch igvc_blender_course rviz.launch.py
```

## Check the cloud and transforms

In another terminal with the same setup and environment:

```bash
ros2 topic info /lidar/points
ros2 topic echo /lidar/points --once --field header --qos-reliability best_effort
ros2 topic hz /lidar/points --use-sim-time
ros2 run tf2_ros tf2_echo world lidar_link
ros2 run igvc_blender_course verify_lidar.py --json-out work/lidar_check.json
```

The bounded verifier checks dimensions, binary layout, finite XYZ returns in
multiple vertical rows, advancing timestamps, and a `world` to
`lidar_link` transform at an actual cloud timestamp. It exits nonzero if these
checks fail or data does not arrive within 30 wall-clock seconds. Use
`--min-messages 20` for a longer rate sample, or `--timeout 60` on a slow renderer.
Reported message rate uses simulation timestamps; it is not a wall-time throughput
benchmark. If changing scan resolution, also pass the matching `--width`/`--height`.
The vertical extent is reported rather than required to be nonzero: a valid 3D
scanner can see only flat ground in an otherwise empty scene.

The TF chain is:

```text
world → base_link → lidar_link
        dynamic     static
```

Gazebo's OdometryPublisher provides the full 3D pose of `base_link`, including its
0.30 m offset above the model origin. Its `/ground_truth/tf` stream is bridged to
ROS `/tf`. The launch reads the LiDAR's pose from the SDF and publishes the static
mounting transform on `/tf_static`. This preserves height, roll, and pitch in RViz
as the robot moves. Local wheel `/odom` is separate and does not publish this chain.

If the display is empty, check that the robot was respawned after rebuilding, that
RViz and the simulator use the same ROS domain, and that the fixed frame is
`world`. An existing spawned model does not reload edited sensor settings.

## Relevant files

- `robot/description/igvc_robot.sdf`: authoritative spawned sensor and pose publisher.
- `robot/description/igvc_robot.urdf.xacro`: matching sensor configuration for URDF consumers.
- `configs/robot/provisional_skid_steer.yaml`: documented sensor settings.
- `sim/gazebo/igvc_blender_course/config/robot_bridge.yaml`: point-cloud and TF bridges.
- `sim/gazebo/igvc_blender_course/config/lidar.rviz`: installed viewer configuration.
- `src/igvc_rl/ros/verify_lidar.py`: cloud/TF verification probe.

The previous ROS `/scan` LaserScan bridge is replaced by `/lidar/points`; a 2D
LaserScan cannot represent all vertical channels. The standalone Gymnasium
environment still uses its separate 64-ray planar observation model. Navigation
still uses saved geometry; it does not build its map from the cloud. The robot
launch now includes [distance/height filtering and DBSCAN obstacle detection](OBSTACLE_DETECTION.md),
enabled by `obstacles:=true` (the default). Ramp classification remains unimplemented.

Implementation references: [Gazebo GPU LiDAR point-cloud publication](https://github.com/gazebosim/gz-sensors/blob/gz-sensors8/src/GpuLidarSensor.cc)
and [ROS/Gazebo message mappings](https://github.com/gazebosim/ros_gz/blob/jazzy/ros_gz_bridge/README.md).

## Earlier verification on November 3, 2026

The earlier implementation received 640×32 clouds with XYZ, intensity and ring
fields, finite returns in all 32 rows, and timestamped `world → lidar_link`
transforms. A navigation regression with RViz and the sensor running reached the
goal in about 72 wall seconds. RViz created its window and subscribed without
startup errors; screenshot inspection was unavailable because the WSL X11 capture
returned black pixels.

That host used llvmpipe software rendering. A 20-message probe received about
3 Hz in simulation time against the requested 10 Hz. Treat the configured rate as
a target and benchmark the rendering/bridge pipeline on the intended GPU host.
These are historical results from before the ramp integration. Current restoration
checks are recorded in [the verification record](verification/lidar_3d.json).

## Restoration verification on November 4, 2026

The package rebuilt, 46 targeted tests passed (including ramp geometry and asset
generation), and the Gazebo SDF parser accepted the model with its expected
`gz_frame_id` extension warnings. Fresh stationary probes in both the normal course
and `ramp:=true ramp_mode:=course` received 640×32 clouds with finite returns in all
32 rows and timestamped world transforms. These probes ran headless with RViz
disabled; no new driven ramp crossing or visual inspection was performed.
