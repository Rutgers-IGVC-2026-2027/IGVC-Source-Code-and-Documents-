# Compare navigation planners

From the team root, source `env/igvc.bash` in Bash. Use the simulation Python environment with NumPy, SciPy, Shapely and the experiment dependencies.

| Question | Prepare the courses |
| --- | --- |
| Which planner handles the same two fixed courses? | `igvc benchmark primary runs/primary` |
| Does it still work when the drum groups change? | `igvc benchmark patterns runs/patterns --seed 600` |
| Does it depend on alternating sides? | `igvc benchmark scatter runs/scatter --seed 600` |
| Which individual obstacle causes trouble? | `igvc benchmark diagnostic runs/diagnostic` |

Choose fresh output directories. Each set uses the same cases for all four planners. The primary pair uses two synthetic layouts in opposite directions. Scatter places one drum per third of each marked bend. Use a new seed after tuning. Keep these results separate.

The executor needs Gazebo, ROS Jazzy and the compiled lane scorer. A full comparison also needs the CMU installation and paths. From this directory, use `python3 experiment/benchmark_executor.py --help` for launch options. The default short schedule runs once per planner and case. Select `--manifest manifest.json` for three repetitions.

Put the executor output under `RUN/smoke`. From this directory run `python3 experiment/benchmark_report.py RUN FIXTURE REPORT PLOTS --revision REVISION`, then `igvc compare REPORT`. Read crossing time, controller stop and measured rest separately. A single development run cannot rank planners. The planar RL test and saved-map demo use different inputs.
