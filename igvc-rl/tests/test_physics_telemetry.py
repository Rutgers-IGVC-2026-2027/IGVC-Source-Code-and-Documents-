"""Require full 3D telemetry and wheel measurements for physics trials."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("description", ["igvc_robot.sdf", "igvc_robot.urdf.xacro"])
def test_physics_telemetry_contract(description):
    root = ET.parse(ROOT / "robot/description" / description).getroot()
    odometry = root.findall(".//plugin[@name='gz::sim::systems::OdometryPublisher']")
    assert len(odometry) == 1  # avoid two systems publishing competing ground truth
    odom = odometry[0]
    assert odom.findtext("dimensions") == "3"
    assert list(map(float, odom.findtext("xyz_offset").split())) == [0, 0, 0.30]
    assert odom.findtext("odom_topic") == "/ground_truth/odom"
    assert odom.findtext("odom_frame") == "world"
    assert odom.findtext("robot_base_frame") == "base_link"
    assert float(odom.findtext("odom_publish_frequency")) == 50
    joints = root.findall(".//plugin[@name='gz::sim::systems::JointStatePublisher']")
    assert len(joints) == 1
    joint = joints[0]
    assert joint.findtext("topic") == "/joint_states"
    assert float(joint.findtext("update_rate")) == 50  # don't publish every 1 kHz tick
    assert {j.text for j in joint.findall("joint_name")} == {
        f"{end}_{side}_joint" for end in ("front", "rear") for side in ("left", "right")
    }


def test_passive_joint_bridge_and_existing_command_direction():
    bridges = yaml.safe_load(
        (ROOT / "sim/gazebo/igvc_blender_course/config/robot_bridge.yaml").read_text()
    )
    assert len({b["ros_topic_name"] for b in bridges}) == len(bridges)
    joint = next(b for b in bridges if b["ros_topic_name"] == "/joint_states")
    assert joint["gz_topic_name"] == "/joint_states"
    assert joint["ros_type_name"] == "sensor_msgs/msg/JointState"
    assert joint["gz_type_name"] == "gz.msgs.Model"
    assert joint["direction"] == "GZ_TO_ROS"
    assert joint["qos_profile"] == "SENSOR_DATA"
    assert [b["ros_topic_name"] for b in bridges if b["direction"] == "ROS_TO_GZ"] == ["/cmd_vel"]
