# LiDAR obstacle detection

The native C++ `obstacle_detector` ROS node detects above-ground point clusters directly from
`/lidar/points`. It does not read the saved course map. Each scan is transformed
into `base_link` at the cloud timestamp, then processed in this order:

1. Discard nonfinite XYZ and points outside the configured distance band.
2. Select above-height candidates and suppress locally supported ground planes.
3. Run DBSCAN on the remaining XYZ points, using 3D Euclidean distance.
4. Publish filtered points, colored obstacle clusters, and RViz boxes/labels.

This repository uses X-forward, Y-left, **Z-up**. Thus the requested minimum-Y
ground filter is a minimum-**Z** filter for the current robot. The `height_axis`
parameter supports `y` for an actual Y-up target frame. Changing that parameter
alone does not change the coordinate convention of `base_link`.

The default simulation configuration additionally uses the timestamped rotation from
`base_link` to `world` to fit local ground planes. Low returns that connect to
nearby ground seed the fit. The normal is the eigenvector for the smallest
eigenvalue of the centred 3×3 covariance. A plane needs support in two directions
and grade within the configured limit. The perpendicular tolerance applies to
the fitted surface, so a barrel can still be clustered above the ramp.
For a well-supported incline, the detector measures a footprint along and
across the slope using nearby plane inliers. It extends that footprint by
12 cm along the slope and 28 cm across it to cover gaps between scan rows.
A return in that region must still pass the same perpendicular distance test.
The output stays in `base_link`. RViz shows supported inclined surface points
in green using `/terrain/inclined_ground`. By default a plane grade of at least
6.5% counts as inclined when the measured ground also spans enough elevation
along the slope. The green view is a diagnostic and does not change the costmap.
The detector requires no IMU topic.

The candidate cutoff is still Z=-0.20 m in `base_link`. Candidates without
usable plane support remain available to DBSCAN. The world frame should be
level and provided by a timestamped transform. In Gazebo that comes from the
simulator. A deployment with a different base height needs its own configuration.
Run the node without setting `ground_fixed_frame` to use the original cutoff
behavior.

## Build and launch

From the repository root, on ROS 2 Jazzy / Gazebo Harmonic:

```bash
source /opt/ros/jazzy/setup.bash
# Install if missing:
sudo apt install build-essential cmake libeigen3-dev python3-scipy python3-pytest \
  ros-jazzy-rclcpp ros-jazzy-tf2 ros-jazzy-ros-gz ros-jazzy-rviz2 \
  ros-jazzy-tf2-ros ros-jazzy-sensor-msgs-py ros-jazzy-visualization-msgs \
  ros-jazzy-ament-cmake-pytest
colcon build --base-paths sim/gazebo/igvc_blender_course --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash

export ROS_DOMAIN_ID=87
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION=igvc_obstacles
ros2 launch igvc_blender_course robot_sim.launch.py \
  gui:=false rviz:=true obstacles:=true ramp:=false
```

The detector starts by default with `robot_sim.launch.py`. `obstacles:=false`
disables it. Add `navigation:=true` to drive with the existing A* controller.
Both Python launch files select the compiled `obstacle_detector` executable.
The legacy `ros2 run igvc_blender_course obstacle_detector.py` command is retained
as a thin shim that replaces its process with that same native executable.
The detector publishes perception results; the controller still follows saved
geometry and does not consume these detections for avoidance.

RViz opens with a faint raw cloud, large colored cluster points, bright box
outlines, and white labels showing the cluster number and point count. Its fixed
frame is `world`, with the camera following `base_link`. Cluster IDs and colors
are assigned per scan; they are not persistent object tracks.

For a simulation started with `obstacles:=false`, launch the detector separately:

```bash
ros2 launch igvc_blender_course obstacles.launch.py rviz:=true
```

## Inspect and test

In another terminal, from the same repository root:

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=87
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION=igvc_obstacles

ros2 node info /obstacle_detector
ros2 topic echo /obstacles/status --once
ros2 topic echo /obstacles/clusters --once --field header --qos-reliability best_effort
ros2 topic echo /obstacles/markers --once
ros2 topic hz /obstacles/clusters --use-sim-time
```

Use Ctrl-C to stop the rate measurement. A healthy status has `state: "ok"`,
`frame_id: "base_link"`, advancing `stamp_sec`, and nonzero `clusters` when
obstacles are in range. At the retained course's spawn, the first barrel is in
range. Counts can change with visibility and DBSCAN settings. Zero clusters is a
valid result when there are no qualifying returns.

Run the automated filter, clustering, message, asset and ROS integration checks
without Gazebo (the ROS integration test uses its own synthetic cloud):

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ROS_DOMAIN_ID=97 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  PYTHONPATH=src:$PYTHONPATH python3 -m pytest -q \
  tests/perception tests/ros/test_obstacle_messages.py \
  tests/ros/test_obstacle_detector.py tests/test_sim_assets.py
```

The native parity and ROS integration checks are also registered with colcon:

```bash
colcon test --packages-select igvc_blender_course --return-code-on-test-failure
colcon test-result --verbose
```

The parity tests compare the actual C++ library with the Python/SciPy reference,
including random input orders, density, boundary points, shared border points,
duplicates and noise. ROS tests launch the compiled process and use Python
publishers/subscribers to check both the native command and the legacy alias.

The tests check ground/range rejection, a configurable Y height axis, separate
clusters, border-point behavior, noise, empty inputs, padded/big-endian clouds,
mount transforms, colors/boxes, preservation of scan timestamps, and clearing
outputs when scans stop arriving.

## Parameters

Defaults are in
[`obstacle_detector.yaml`](../sim/gazebo/igvc_blender_course/config/obstacle_detector.yaml).
Parameters are read at startup and are read-only while the node runs.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `input_topic` | `/lidar/points` | Native 3D cloud |
| `target_frame` | `base_link` | Robot-centered processing frame |
| `max_distance_m` | 8.0 | Maximum 3D distance from that frame's origin |
| `min_distance_m` | 0.6 | Inner exclusion to suppress robot returns; 0 disables it |
| `height_axis` | `z` | Vertical axis in the processing frame |
| `min_height_m` | -0.20 | Minimum accepted coordinate on that axis |
| `dbscan_eps_m` | 0.35 | Maximum neighbor distance for DBSCAN |
| `dbscan_min_samples` | 5 | Neighborhood size for a core point, including itself |
| `max_processing_hz` | 5.0 | Maximum processing rate; always use the newest scan |
| `stale_timeout_sec` | 1.5 | Wall time without input before clearing detections |

To tune a launch, copy the YAML, edit its values, then restart:

```bash
cp sim/gazebo/igvc_blender_course/config/obstacle_detector.yaml /tmp/igvc-obstacles.yaml
# Edit /tmp/igvc-obstacles.yaml, then:
ros2 launch igvc_blender_course robot_sim.launch.py gui:=false rviz:=true \
  obstacles:=true obstacle_config:=/tmp/igvc-obstacles.yaml ramp:=false
```

Alternatively, run the node directly against an existing simulation with its
automatic detector disabled:

```bash
ros2 run igvc_blender_course obstacle_detector --ros-args \
  --params-file sim/gazebo/igvc_blender_course/config/obstacle_detector.yaml \
  -p use_sim_time:=true -p max_distance_m:=6.0 \
  -p min_height_m:=-0.20 -p dbscan_eps_m:=0.30 -p dbscan_min_samples:=5
```

An epsilon that is too large merges nearby objects; one that is too small splits
objects or marks sparse returns as noise. The height cutoff misses objects below
the cutoff. The inner exclusion intentionally removes close points, including
obstacle returns within that band. Tune these engineering defaults for the real
sensor and robot.

## Published data and implementation

| Topic | Type | Contents |
| --- | --- | --- |
| `/obstacles/filtered` | `sensor_msgs/msg/PointCloud2` | Range/height-filtered XYZ, including DBSCAN noise |
| `/obstacles/clusters` | `sensor_msgs/msg/PointCloud2` | Clustered XYZ, packed RGB and integer `label`; noise excluded |
| `/obstacles/markers` | `visualization_msgs/msg/MarkerArray` | Outlined boxes and text, preceded by deletion of previous markers |
| `/obstacles/status` | `std_msgs/msg/String` | JSON counts, frame, scan timestamp, state and processing time |

Cloud outputs use best-effort QoS with depth 1. Markers/status use reliable QoS.
Clouds and markers retain the acquisition timestamp after transformation.
Empty scans immediately clear old detections; a wall-time watchdog clears stalled
input, even when simulation time is paused. If TF is missing, the scan waits for
its timestamped transform and previous detections are cleared. Invalid scans are
rejected and clear the display.

All detector implementation source stays under the existing `src/igvc_rl` package:

- `perception/cpp/obstacle_detection.cpp`: filtering and exact 3D DBSCAN.
- `perception/cpp/include/igvc_rl/obstacle_detection.hpp`: numerical API.
- `ros/cpp/obstacle_detector_node.cpp`: ROS subscriptions, timestamped TF,
  wall-time watchdog, point-cloud serialization and RViz markers.
- `ros/obstacle_detector_compat.py`: installed under the legacy command name.

CMake under `sim/gazebo/igvc_blender_course` builds these sources and installs the
executable; its Python launches, YAML and RViz configuration remain there.
The detector and DBSCAN execute on the CPU, with a balanced double-precision
KD-tree and neighborhoods queried as needed. No full pairwise distance matrix
is stored. The latest-scan queue and rate limit prevent a backlog; these do not
guarantee a processing deadline.

The Python numerical and message-conversion references live only in
`tests/support/obstacle_reference.py` and `tests/support/obstacle_messages.py`.
They are used by parity tests, not installed with the robot package. The active
compatibility shim still provides the legacy `obstacle_detector.py` command.
The filters retain their existing robot-relative `base_link` behavior.

This is above-ground geometric clustering. The inclined-ground cloud is an
observed surface diagnostic. The detector publishes no tracked objects,
semantic classes, distance-to-ramp estimates, pothole detections or occupancy map.

References: [SciPy radius queries](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_ball_point.html)
and [ROS Marker definitions](https://github.com/ros2/common_interfaces/blob/jazzy/visualization_msgs/msg/Marker.msg).

## Verification on November 4, 2026

The package built and 65 targeted tests passed across the numerical pipeline,
message conversions, assets, dynamics, geometry, planning, ramp regression and
ROS integration checks. The ROS test also verifies stale clearing while simulated
time is paused.

A fresh stationary Gazebo/RViz run detected the first barrel as one cluster of
120 points, all within the configured range/height bounds. Its three consecutive
cluster clouds had advancing scan timestamps, a matching outlined box, and
timestamped transforms. RViz started and subscribed to the raw cloud, colored
clusters and markers. These checks establish data and display wiring; no new
screenshot inspection or driven avoidance test was performed.
See [recorded results](verification/obstacles.json). The single-scene processing
time in that record is not a sustained CPU benchmark.

## C++ port verification on November 6, 2026

The release build and C++/Python parity and ROS integration checks passed.
The native code is under `src/igvc_rl`; both Python launches use its executable,
and the legacy Python command delegates to it. The numerical core also passed
18 address/undefined-behavior sanitizer parity cases. Across the targeted checks,
97 unique tests passed: 82 numerical/message/asset/planning/dynamics/ramp checks
(including 18 native parity cases), plus 15 Python-to-C++ ROS cases.

A fresh Gazebo/RViz run with the unchanged Python A* controller reached the goal
in about 70 wall seconds while receiving 212 obstacle cluster messages. It
verified detection of the first barrel, matching boxes, and RViz topic
subscriptions. No screenshot or physical-hardware inspection was performed.
See [the C++ verification record](verification/obstacles_cpp.json).
