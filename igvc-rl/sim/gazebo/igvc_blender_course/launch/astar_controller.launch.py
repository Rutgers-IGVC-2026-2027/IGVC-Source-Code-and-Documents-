"""Attach the saved-map controller to an already running dynamic Gazebo robot."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _controller(context):
    share = Path(get_package_share_directory("igvc_blender_course"))
    parameters = [str(share / "config/astar_controller.yaml")]
    requested_speed = LaunchConfiguration("max_speed").perform(context)
    if requested_speed:
        parameters.append({"max_speed": float(requested_speed)})
    return [
        Node(
            package="igvc_blender_course",
            executable="astar_controller.py",
            name="astar_controller",
            parameters=parameters,
            output="screen",
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "max_speed",
                default_value="",
                description="Override the controller YAML speed (m/s)",
            ),
            OpaqueFunction(function=_controller),
        ]
    )
