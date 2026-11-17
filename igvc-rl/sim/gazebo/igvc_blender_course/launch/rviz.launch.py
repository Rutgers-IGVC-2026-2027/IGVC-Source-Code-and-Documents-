"""Open the LiDAR viewer for a running robot_sim instance in the same ROS domain."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("igvc_blender_course"))
    return LaunchDescription(
        [
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", str(share / "config/lidar.rviz")],
                parameters=[{"use_sim_time": True}],
                output="screen",
            ),
        ]
    )
