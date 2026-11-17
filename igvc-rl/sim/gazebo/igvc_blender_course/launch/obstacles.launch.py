"""Detect obstacles from an existing simulation, optionally opening RViz2."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("igvc_blender_course"))
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=str(share / "config/obstacle_detector.yaml")),
        DeclareLaunchArgument("rviz", default_value="false"),
        Node(
            package="igvc_blender_course", executable="obstacle_detector",
            name="obstacle_detector",
            parameters=[LaunchConfiguration("config"), {"use_sim_time": True}],
            output="screen",
        ),
        Node(
            package="rviz2", executable="rviz2", name="rviz2",
            arguments=["-d", str(share / "config/lidar.rviz")],
            parameters=[{"use_sim_time": True}],
            condition=IfCondition(LaunchConfiguration("rviz")), output="screen",
        ),
    ])
