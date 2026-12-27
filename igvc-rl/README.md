# IGVC simulation, autonomy, and RL

This folder holds **all** simulation, Gazebo worlds, robot models, LiDAR/perception, terrain analysis, planning, benchmarks, and RL (not just RL).

## Quick start

| Goal | Command (after sourcing `env/igvc.bash`) |
| --- | --- |
| Build Gazebo sim | `igvc build sim` |
| Run Gazebo sim | `igvc run sim` |
| Open RViz view | `igvc run rviz` |
| Build & test C++ terrain | `igvc build terrain && igvc test terrain` |
| Run Python tests | `igvc test rl` |

## Folder map

| Path | What it is |
| --- | --- |
| `sim/gazebo/igvc_blender_course/` | Gazebo worlds, launches, C++ obstacle detector, white-line detector, RViz |
| `robot/` | URDF and SDF robot models (all dimensions are placeholders until measured) |
| `ros2/terrain_analysis/` | Standalone C++ terrain analysis ROS 2 node |
| `observed_ground_history/` | Sensor-driven sim controller and 4-planner benchmark |
| `benchmarks/imu_sim/` | Gazebo-truth vs FAST-LIO2 ramp-leveling benchmark |
| `configs/` | YAML defaults for courses, planning, robot placeholders, and RL |
| `src/igvc_rl/` | Python package (course gen, A*, perception, Gymnasium env, PPO training) |
| `tests/` | Python unit and static asset tests |

## Python setup

`env/igvc.bash` adds `igvc-rl/src` to `PYTHONPATH`. To run the full test suite or PPO training, create a virtual environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,train,viz]'
```
