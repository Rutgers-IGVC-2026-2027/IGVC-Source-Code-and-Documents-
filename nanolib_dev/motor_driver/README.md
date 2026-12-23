# C5-E motor driver

This ROS 2 Jazzy package follows the requested layout:

```text
motor_driver/
  include/motorManager.hpp
  include/c5e_objects.hpp
  include/c5e_hardware_interface.hpp
  src/motorManager.cpp
  src/c5e_hardware_interface.cpp
  tests/connection_test.cpp
  tests/encoder_test.cpp
  tests/interactive_velocity_test.cpp
  tests/motor_response_test.cpp
  tests/hardware_interface_test.cpp
```

`motorManager` owns NanoLib connections and raw numeric/string reads and numeric
writes. It supports connecting left, right, then both, repeated connects, and
explicit disconnect. `C5eObjectDictionary` defines register metadata;
`C5eObjects` wraps one motor's typed access, feedback, units, and drive transitions.
`C5eHardwareInterface` exports two velocity commands and four position/velocity
states through `ros2_control`. All manual tests use these same classes.

The supplied `wrapper.*` files were used as reference for partial connection states
and errors. Discovery retains permanent serial matching: **left=03140039,
right=031400CA**. This assignment is arbitrary as requested. USB port IDs and
`ttyACM` names are not used to choose a wheel. Set different constructor arguments
or ROS parameters to change the mapping. See [object sources](docs/object_dictionary.md).

## Build and automatic tests

From `nanolib_dev`:

```bash
source /opt/ros/jazzy/setup.bash
make
source install/setup.bash
make test
```

Equivalently:

```bash
colcon build --base-paths motor_driver --packages-select motor_driver --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
colcon test --packages-select motor_driver --event-handlers console_direct+
colcon test-result --verbose
```

`hardware_interface_test` uses an in-memory transport to test register types,
position units, SI conversions, lifecycle behavior, faults, partial write failure,
and cleanup. It does not open USB or move motors. The four manual hardware
executables are **not** automatically run by `colcon test`.

The SDK defaults to `$HOME/nanolib/NanoLib_cpp_1.4.3/nanolib_cpp_linux_1.4.3/nanotec_nanolib`
with shared libraries in `/usr/local/lib/nanotec`. Override using colcon CMake
arguments `-DNANOLIB_ROOT=/path/to/nanotec_nanolib`
and `-DNANOLIB_LIBRARY_DIR=/path/to/libraries`.

## Manual hardware tests

```bash
ros2 run motor_driver connection_test
ros2 run motor_driver connection_test --sequential
ros2 run motor_driver connection_test --left
ros2 run motor_driver encoder_test --right
ros2 run motor_driver encoder_test --samples 10
ros2 run motor_driver interactive_velocity_test --read-only --left --samples 10
ros2 run motor_driver motor_response_test --read-only --right --samples 10
```

Without `--samples`, encoder and read-only velocity telemetry run until Ctrl+C.
Connection output includes serial, statusword, firmware, and error code; a
successful connection does not mean the drive is free of faults. Do not run two
USB control programs against the same controllers concurrently.

For a hand-turn check, use `encoder_test --right` or `--left` with the power
stage disabled. Omit the side flag to read both controllers. The test only
reads the drives. It leaves the power stage and saved settings unchanged.

Watch `counts` for the signed internal position in increments (0x6063) and
`delta_counts` for the change since the first sample on that controller.
For an encoder configured at 4096 increments per motor revolution, one full
motor shaft turn from the starting point should give about +4096 or -4096
in `delta_counts`. The other position and velocity fields retain the drive's
configured user units.

To reproduce the previous motion test:

```bash
ros2 run motor_driver interactive_velocity_test
ros2 run motor_driver motor_response_test --left --rpm 100
```

These prompt for **RUN** before enabling. The response test records one second
at zero followed by a velocity step; the interactive velocity test commands the
requested speed immediately. Both finish within 10 seconds, then request zero,
confirm standstill, and disable. CSV telemetry includes target/demand, selected,
encoder and Hall velocities, encoder position in user units, and statusword.
They preserve the original saved-configuration checks (Hall/encoder, RPM, 1:1
controller factors, 25–100 RPM/s ramps, <=3 A current, no peak allowance), and cap
commands at 350 RPM and the drive profile limit. Negative RPM tests reverse
direction. USB loss or process termination requires a working hardware stop.

## ROS 2 control

Start the environment with simulated hardware first:

```bash
ros2 launch motor_driver motor_driver.launch.py
ros2 control list_hardware_interfaces
ros2 control list_controllers
ros2 topic pub --once /wheel_velocity_controller/commands std_msgs/msg/Float64MultiArray '{data: [1.0, 1.0]}'
```

The command array is `[left, right]` in **rad/s**. The example uses a wheel velocity
controller so no unknown wheel radius or separation is invented. Its joint
interfaces can later be used by a configured `diff_drive_controller`. The supplied
URDF is a joint scaffold; integrate the hardware block into the robot's URDF for
real link geometry.

Read actual hardware without enabling either drive:

```bash
ros2 launch motor_driver motor_driver.launch.py use_mock_hardware:=false
```

This mode accepts zero commands without writing to the drives and rejects
nonzero commands. Enable real commands explicitly only after commissioning:

```bash
ros2 launch motor_driver motor_driver.launch.py use_mock_hardware:=false allow_motion:=true
```

Activation checks both drives before enabling either; existing faults are not
reset. The driver requires the saved controller's position unit to be angular or
encoder increments, RPM velocity, and unity internal ratios. It reads SI unit
encoding rather than treating user units as encoder counts. Optional launch
arguments `left_gear_ratio` / `right_gear_ratio` mean physical motor revolutions
per wheel revolution (default 1); `left_direction` / `right_direction` are 1 or -1.
`max_motor_rpm` is configurable per joint in the URDF (default 350).

The control loop starts at 5 Hz because NanoLib USB reads/writes block. Measure
latency on the actual robot before increasing that rate; this USB implementation
does not promise hard real-time operation. Serial reads and sequential two-wheel
writes are not atomic. Read/write failures stop and disable both owned drives.
Deactivation, cleanup, shutdown, and error transitions also stop owned drives.

The package uses the [Jazzy hardware-component lifecycle and plugin API](https://control.ros.org/jazzy/doc/ros2_control/hardware_interface/doc/writing_new_hardware_component.html).
