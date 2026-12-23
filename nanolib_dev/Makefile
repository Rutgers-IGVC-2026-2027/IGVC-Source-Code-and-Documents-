.PHONY: all build test check connection_test encoder_test interactive_velocity_test motor_response_test hardware_interface_test motoManagerTest

all: build

build:
	colcon build --base-paths motor_driver --packages-select motor_driver --cmake-args -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON

test: build
	bash -c 'source install/setup.bash && colcon test --packages-select motor_driver --event-handlers console_direct+ && colcon test-result --verbose'

check: test

connection_test encoder_test interactive_velocity_test motor_response_test: build
	@echo "Run build/motor_driver/$@ or source install/setup.bash and use ros2 run motor_driver $@."

hardware_interface_test: test

# Compatibility for the old misspelled build target; executable is now connection_test.
motoManagerTest: connection_test
