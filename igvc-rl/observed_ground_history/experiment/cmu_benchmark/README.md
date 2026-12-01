# Genuine CMU benchmark integration

Source: [CMU autonomy stack, pin 183de8c8a9ad3e5b2a52b198109c6ee81de4f953](https://github.com/jizhang-cmu/autonomy_stack_mecanum_wheel_platform/tree/183de8c8a9ad3e5b2a52b198109c6ee81de4f953).
`SOURCE.json` records all 16 upstream blobs for `local_planner` and `terrain_analysis` (29,476,454 bytes). Upstream package manifests declare BSD. Source and path assets stay in task scratch. This directory contains integration code, provenance, and a small patch. No upstream planning algorithm is replaced.

## Evidence status — November 28, 2026

The initial integration checks below establish build/message contracts and a synthetic obstacle response. Later native M4 smoke runs used corrected body-origin terrain calibration: CMU crossed cleanly in 2/3 cases (open and unpainted), but no accepted attempt reported an onboard terminal stop. The chicane remained stationary with current-position local goals; fresh path responses did not establish a followable route. Post-stop native child SIGABRT (-6) and SIGSEGV (-11) faults remain unresolved. These are simulation observations, not hardware qualification or an algorithm ranking.

See the [four-planner benchmark](../BENCHMARK.md) for scoring and reproduction scope. The tested integration uses the shared follower; native CMU pathFollower comparison remains proposed.

## Build

Use a fresh scratch directory. `INTEGRATION` is this directory; `WORKSPACE` is task-owned scratch. Fetching needs network access. No package installation is required in the assigned Jazzy image.

```bash
python3 "$INTEGRATION/fetch_upstream.py" "$WORKSPACE/src"
cd "$WORKSPACE/src"
patch -p1 < "$INTEGRATION/jazzy-planner-only.patch"
cd "$WORKSPACE"
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src/local_planner src/terrain_analysis --executor sequential \
  --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17
source install/setup.bash
```

Use Slurm `-n1` with finite `timeout` and `--time` for each iLab run. Do not specify an explicit CPU count. The upstream ament/CMake package build remains intact. The patch removes the serial-only follower executable/dependency, replaces `sensor_msgs/msg/imu.h` with `.hpp`, and relabels terrain output `odom` to match registered input coordinates. It also catches native `RCLError` only after ROS shutdown; errors during active operation still propagate. This handles one Jazzy spin/sleep shutdown error. In the initial integration phase, final native terrain shutdown was clean, but localPlanner still exited with signal 11 during DDS destruction under the group-interrupt harness. No native process survived. The three-attempt budget applied only to that phase. Later M4 runs recorded native terrain/planner shutdown faults; graceful shutdown remains unresolved. C++17 is required by the installed Jazzy/PCL stack. There is no stock follower build or launch.

## Launch

Pass the actual robot footprint and the terrain obstacle-height range (`vehicleHeight`). These are experiment parameters, not measured hardware claims. Example footprint values below belong only to the synthetic fixture.

```bash
ros2 launch "$INTEGRATION/cmu.launch.py" \
  path_folder:="$WORKSPACE/install/local_planner/share/local_planner/paths" \
  vehicle_length:=0.7 vehicle_width:=0.6 vehicle_height:=1.0 \
  speed:=1.2 use_sim_time:=true
```

The launch file creates only `terrainAnalysis` and `localPlanner`. It publishes no candidate velocity or final `/cmd_vel`. Parent owns path following and the single command owner, using forward 0–1.2 m/s and yaw ±1.5 rad/s. Gazebo acceleration remains unchanged. There is no 0.50 m/s override and no rejection above 1.2 in this integration. The upstream planner internally normalizes requested speed against `maxSpeed`; both are explicitly set to the launch speed. Speed does not turn the one-metre upstream start-path asset into a velocity command.

## Native contracts verified against pinned C++

| Native endpoint | Benchmark endpoint | Contract |
| --- | --- | --- |
| `/state_estimation` | `/benchmark/pose` | Odometry, pose in odom; child base_link; reliable QoS |
| `/registered_scan` | `/benchmark/cloud_registered` | PointCloud2, registered XYZ in odom; fixture includes FLOAT32 intensity for PointXYZI; reliable QoS |
| `/way_point` | `/benchmark/goal` | PointStamped coordinates in odom; native goal callback reads x/y and ignores header |
| `/terrain_map` | `/benchmark/cmu/terrain` | Native terrain output, XYZ in odom; intensity is terrain height above estimated ground |
| `/path` | `/benchmark/cmu_path` | Native Path, local vehicle coordinates, timestamp from latest handled odometry |
| `/navigation_boundary` | `/benchmark/cmu/boundary` | Optional observed PolygonStamped, points in odom; native code ignores header |

Terrain input intensity is overwritten with point age in native `laserCloudHandler`; XYZ-only cloud compatibility was not runtime-tested here. The local planner also subscribes to raw registered cloud but ignores it when `useTerrainAnalysis=true`. Private optional endpoints are remapped in the launch file. No input uses simulator truth or a course map. The native subscriptions use reliable, volatile default QoS (depth 5), so a best-effort-only publisher will not connect.

CMU does not use TF to transform these inputs. Provide coordinates in the stated frames. Odom pose must describe base_link; zero `sensorOffsetX/Y` makes native `vehicle` coincide with that body pose. Terrain height is estimated from the registered cloud; `vehicle_height` is its obstacle-height ceiling and fill value, not a translation of the body pose. Header names alone do not transform data. The one terrain label patch assumes this explicit odom contract.

For each path, retain the matching observed odometry pose at `Path.header.stamp`. Native C++ converts odom time through a floating-point seconds value, which can round its nanoseconds. Associate it with the original observed sample; do not silently take a newer pose. Transform local points with the helper in `frames.py`: `world_xy = odom_xy + R(odom_yaw) @ local_xy`; `world_z = odom_z + local_z`. CMU uses yaw-only planning, even when odometry includes roll/pitch. Native path Pose orientation fields are default zeros; derive headings from segments. A one-point path at the origin does not establish arrival or a unique failure cause: inspect the observed goal and native rejection state. A current-position goal can yield a degenerate path; native collision fallback also needs distinguishing. An empty or very short path near goal needs an independent observed goal-arrival test. Do not infer arrival from path length alone.

Parent must apply freshness and observed-free-space checks before following. Native terrain can retain old points, and planner headers do not establish input freshness. This launch retains many upstream numeric filtering, voxel, collision-count, sampling, and scoring defaults. They are unvalidated tunable algorithm assumptions, not physical or competition limits. `noDataObstacle` retains upstream false; unseen space is not certified free by this integration. Dynamic clearing is disabled as an explicit fixture assumption. Adapt it only with sensor evidence. The initial checks proved compilation and a synthetic obstacle response. The later native route crossings are scoped in the evidence status above; neither establishes real obstacle clearance, physical dynamics, unseen-space safety, or finish-and-stop qualification.

Portable checks:

```bash
.venv/bin/python -m pytest -q observed_ground_history/tests/test_cmu_benchmark.py
.venv/bin/python -m ruff check observed_ground_history/experiment/cmu_benchmark observed_ground_history/tests/test_cmu_benchmark.py
```

## Body-origin terrain calibration

The benchmark supplies odometry at the pilot body center, 0.30 m above flat ground. The native near-obstacle override uses a default relative-z threshold of -0.30 m and a 0.75 m radius. In snapshot 1475318, it changed 396 flat returns below 7 mm elevation into 1 m obstacle labels. The launch now sets `nearObstacle=false`. The normal ground-relative height test and native collision checks remain active. A matched one-minute probe removed those false labels, produced a 101-point native path, and drove about 35 m from the start. This calibrates the serialized surrogate frame. It does not calibrate hardware or prove full-course acceptance.
