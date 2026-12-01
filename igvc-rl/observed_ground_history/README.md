# Observed ground history

Simulation controller and evaluator originally retained from two opposite-direction Gazebo courses. The controller consumes camera, LiDAR, GPS, IMU and wheel observations. The evaluator owns the private course, truth and contact streams. The saved-map A* follower is a separate program. The optional learning comparison ran as passive inference in the recorded controller.

The later [four-planner benchmark](experiment/BENCHMARK.md) compares the preserved sampling behavior with observed A*, A*/MPPI, and native CMU adapters. Its smoke crossings do not establish finish-and-stop or hardware qualification.

Use Python 3.12, the packages in requirements.txt and a C++17 compiler. From this directory, build the rollout kernel in a task-owned copy:

```sh
c++ -O3 -std=c++17 -fPIC -ffp-contract=off -shared experiment/lane_score.cpp -o experiment/lane_score.so
python -m pytest -q
```

For exact controller replay, provision the recorded passive weights as `experiment/actor_weights.npz` in the scratch copy. Their SHA-256 is `a09352d7be0d6a72695155c5cf8761f6a4d3e3ea3483d6df44ef1c518cfa9310`. When the weights are absent, the controller runs with passive inference disabled and records that status in telemetry. Generated kernels and model weights stay outside Git.

For an offline course, use a fresh output directory:

```sh
python experiment/generate_course.py --seed 1012754968 --output course
python experiment/prepare.py course
python experiment/public_mission.py course/mission.json public-mission.json
python experiment/validate_mission_pairs.py public-mission.json --course-mission course/mission.json
```

On an isolated ROS 2 Jazzy simulation executor, the controller entry point is `python experiment/controller.py public-mission.json telemetry.jsonl --start-signal START`. The campaign harness owns the simulated clock, sensor bridges and start signal. The private course file belongs to the judge.
