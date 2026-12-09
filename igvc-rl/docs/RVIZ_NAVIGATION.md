# Combined navigation view

Build from the repository root, then run the saved-map A* controller with RViz:

```sh
cd /home/jiach/ros2_ws/igvc-rl
source /opt/ros/jazzy/setup.bash
colcon build --base-paths sim/gazebo/igvc_blender_course
source install/setup.bash
ros2 launch igvc_blender_course robot_sim.launch.py navigation:=true rviz:=true gui:=true
```

To include a physical ramp in the retained course, use this command instead:

```sh
ros2 launch igvc_blender_course robot_sim.launch.py \
  navigation:=true rviz:=true gui:=true ramp:=true ramp_mode:=course
```

The ramp layer contains detected inclined-ground returns. It becomes populated
when a supported incline is visible to the LiDAR; an empty layer is expected
when no incline is detected. `ramp_mode:=course` preserves the course obstacles
and white paint. The default ramp corridor replaces the course geometry.

These commands open both Gazebo and RViz. For a Gazebo server without its GUI,
use `gui:=false`; RViz still opens:

```sh
ros2 launch igvc_blender_course robot_sim.launch.py \
  navigation:=true rviz:=true gui:=false ramp:=true ramp_mode:=course
```

To attach the Gazebo GUI to that running server, open another terminal:

```sh
cd /home/jiach/ros2_ws/igvc-rl
source /opt/ros/jazzy/setup.bash
source install/setup.bash
gz sim -g
```

Use the same `GZ_PARTITION` value in both terminals if you have set one.

| RViz display | Topic / source | Appearance |
| --- | --- | --- |
| Obstacle Clusters | `/obstacles/clusters` | Distinct colors per cluster |
| Obstacle Boxes and Labels | `/obstacles/markers` | Colored boxes and labels |
| Inclined Ground | `/terrain/inclined_ground` | Green points |
| White Boundary Points | `/boundaries/points` | White points |
| Robot | `/robot_description`, `/joint_states`, TF | Blue chassis and dark wheels |
| Planned Path | `/astar_controller/path` | Cyan line |

Raw LiDAR, the ground grid and frame axes remain available. Toggle individual
displays in the left panel to reduce clutter. The fixed frame is `world`; the
camera follows `base_link`. The planned path display requests transient-local
durability so it receives a plan published before RViz starts.
Controllers also refresh the last published path once per wall-clock second
so RViz can restore the line after its simulation clock initializes or resets.
This republishes visualization data without replanning or changing commands.

To open the same view later, in another sourced terminal:

```sh
ros2 launch igvc_blender_course rviz.launch.py
```

For an already-running sensor controller, select its planned path instead:

```sh
ros2 launch igvc_blender_course rviz.launch.py path_topic:=/sensor_controller/path
```

That command only opens the viewer; it does not start a controller.

## White points and transforms

`white_line_detector.py` is a CPU Python node under `src/igvc_rl/ros`.
The independent NumPy/OpenCV projection code is in
`src/igvc_rl/perception/white_lines.py`. It:

1. Selects bright, low-saturation, elongated connected image components.
2. Pairs an image with a nearby LiDAR scan, using acquisition timestamps.
3. Reads live camera intrinsics from `/camera/camera_info`.
4. Transforms LiDAR returns into `world` at the scan timestamp, then projects
   them into the optical camera at the image timestamp.
5. Keeps visible returns projecting onto the white mask, removes occluded
   returns sharing a pixel, and reduces duplicates with 4 cm voxels.
6. Publishes the measured 3D coordinates on `/boundaries/points`.

There is no ground-plane assumption: measured elevations, inclines and robot
pitch are retained. Paint without a nearby LiDAR return produces no point.
The default two-pixel mask expansion tolerates sparse sampling and modest
calibration error. These are white paint candidates; elongated white objects
can still produce false positives. This visualization does not add boundaries
to the planner's obstacle map or change its saved-map route.

The settings are in `config/white_line_detector.yaml` in the Gazebo package.
The default range is 0.5–8 m, processing is limited to 5 Hz, and pairs farther
than 0.15 s apart are rejected. Missing/stale sensor data clears the output
after 1 wall-clock second, including while simulation time is paused.
Disable this node with `white_lines:=false` or select another config with
`white_line_config:=/absolute/path/to/config.yaml`.

Gazebo owns `world -> base_link`. `robot_state_publisher` owns the wheel and
sensor transforms below `base_link`, replacing the old LiDAR-only static
publisher. The visualization description removes the source URDF's
`base_footprint -> base_link` joint to avoid giving `base_link` two parents.
It adds the ROS optical axes beneath the Gazebo camera mount. The bridge
exposes [Gazebo's camera calibration topic](https://gazebosim.org/docs/harmonic/migrating_gazebo_classic_ros2_packages/).

On hardware, supply calibrated camera intrinsics/extrinsics, timestamped pose
TF, and synchronized camera/LiDAR messages. Configure `fixed_frame` and
`optical_frame` for that TF tree. The simulation's world pose is ground truth.

## Checks

With the simulation running, these commands confirm the publishers:

```sh
ros2 topic echo /boundaries/points --once --field width --qos-reliability best_effort
ros2 topic echo /obstacles/clusters --once --field width --qos-reliability best_effort
ros2 topic echo /terrain/inclined_ground --once --field width --qos-reliability best_effort
ros2 topic echo /astar_controller/path --once --field header --qos-durability transient_local
ros2 run tf2_ros tf2_echo world camera_optical_frame
```

For a finite check of all six layers, use the ramp course launch above and run:

```sh
ros2 run igvc_blender_course verify_navigation_view.py --require-ramp --timeout 45
```

This checks nonempty cluster/box/incline/white-point/path messages, the robot
description, and transforms from `world` to all robot links. It also tests
receiving a previously published path. Omit `--require-ramp` for a flat course;
use `--path-topic /sensor_controller/path` for the sensor controller.

Run the geometry and ROS integration regressions after building and sourcing:

```sh
python3 -m pytest -q tests/perception/test_white_lines.py \
  tests/ros/test_white_line_detector.py tests/ros/test_visualization_description.py \
  tests/ros/test_controller_launch_speed.py
colcon test --packages-select igvc_blender_course --event-handlers console_direct+
colcon test-result --verbose
```
