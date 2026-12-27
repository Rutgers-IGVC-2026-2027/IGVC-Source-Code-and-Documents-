# Rutgers IGVC 2027

From the root of this checkout, run these commands in Bash.

```bash
source env/igvc.bash
igvc status
igvc --help
```

## Hardware

1. Use `igvc hw devices` to see what the computer detects.
2. Use `igvc record list` to find saved sensor data. Copy a printed `igvc record info` command to see each stream and message count. This works with the robot unplugged.
3. For live checks, use `igvc hw cameras` for image and IMU streams or `igvc hw control` for ROS controllers and interfaces.

See the [motor driver](nanolib_dev/motor_driver/README.md) and [power systems](PSP/README.md) for bench procedures. A software stop cannot replace a hardware emergency stop.

## Simulation and planner comparisons

Use [the simulation guide](igvc-rl/README.md) to build. Source the setup file again after building. Pick an unused nonzero ROS domain for each simulation or replay. Use that same domain for its viewer.

```bash
export ROS_DOMAIN_ID=42     # example only, check that it is free
igvc run sim
```

Press Ctrl-C in the terminal that started the job. Use `igvc kill` to list supported simulator processes and confirm one by PID.

Use `igvc benchmark --help` to prepare matched courses and `igvc compare REPORT_DIRECTORY` to inspect a [sensor-driven benchmark](igvc-rl/observed_ground_history/README.md). The saved-map demo and planar RL evaluation answer different questions.

Use `igvc cd --help` for shortcuts to code, ROS workspaces and recordings.
