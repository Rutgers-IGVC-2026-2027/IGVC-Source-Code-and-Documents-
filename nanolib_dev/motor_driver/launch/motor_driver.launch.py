from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    defaults = {
        "use_mock_hardware": "true",
        "allow_motion": "false",
        "left_serial": "03140039",
        "right_serial": "031400CA",
        "left_gear_ratio": "1",
        "right_gear_ratio": "1",
        "left_direction": "1",
        "right_direction": "1",
    }
    share = FindPackageShare("motor_driver")
    xacro_file = PathJoinSubstitution([share, "description", "c5e_wheels.urdf.xacro"])
    command = [FindExecutable(name="xacro"), " ", xacro_file]
    for name in defaults:
        command.extend([" ", name, ":=", LaunchConfiguration(name)])
    description = ParameterValue(Command(command), value_type=str)
    controllers = PathJoinSubstitution([share, "config", "controllers.yaml"])
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()]
        + [
            Node(
                package="robot_state_publisher", executable="robot_state_publisher",
                parameters=[{"robot_description": description}], output="screen",
            ),
            Node(
                package="controller_manager", executable="ros2_control_node",
                parameters=[controllers],
                remappings=[("~/robot_description", "/robot_description")], output="screen",
            ),
            Node(
                package="controller_manager", executable="spawner",
                arguments=["joint_state_broadcaster", "wheel_velocity_controller",
                           "--controller-manager", "/controller_manager"], output="screen",
            ),
        ]
    )
