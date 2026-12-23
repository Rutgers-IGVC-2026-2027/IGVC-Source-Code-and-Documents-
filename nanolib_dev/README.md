# NanoLib development workspace

The driver and reusable tests are now in [`motor_driver/`](motor_driver/README.md).
All workspace source, build, install, and log files remain under `nanolib_dev`.

```bash
source /opt/ros/jazzy/setup.bash
make
source install/setup.bash
ros2 run motor_driver connection_test
```

For a read-only encoder check on one controller, run
`ros2 run motor_driver encoder_test --right` or use `--left`.
With the power stage disabled, turn the shaft and watch `delta_counts`
for the change since the first sample. Press Ctrl+C to finish.

`make test` runs the automatic object-dictionary and ROS hardware-interface tests.
`ros2 launch motor_driver motor_driver.launch.py` starts with mock hardware.
See the package README for read-only hardware telemetry and interactive motion tests.

Old names were replaced by `connection_test` (previously `motoManagerTest`) and
`interactive_velocity_test` (previously `sensorless_velocity_test`). The original
generated binaries were moved to ignored `.work/legacy_binaries/`; do not use them
for this refactored driver.
