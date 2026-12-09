"""Open the layered navigation viewer for a running robot_sim instance."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("igvc_blender_course"))
    return LaunchDescription(
        [
            DeclareLaunchArgument("path_topic", default_value="/astar_controller/path"),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", str(share / "config/lidar.rviz")],
                parameters=[{"use_sim_time": True}],
                remappings=[("/astar_controller/path", LaunchConfiguration("path_topic"))],
                output="screen",
            ),
        ]
    )
