"""The visualization TF tree must have one parent per link and correct optics."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from igvc_rl.ros.simulation_description import visualization_description

ROOT = Path(__file__).resolve().parents[2]


def test_description_root_and_camera_optical_axes():
    robot = ET.fromstring(visualization_description(
        ROOT / "robot/description/igvc_robot.urdf.xacro"))
    links = {link.get("name") for link in robot.findall("link")}
    children = [joint.find("child").get("link") for joint in robot.findall("joint")]
    assert len(children) == len(set(children))
    assert links - set(children) == {"base_link"}
    assert len(robot.findall("joint[@type='continuous']")) == 4
    assert robot.find("gazebo") is None
    optical = robot.find("joint[@name='camera_optical_joint']")
    rpy = [float(v) for v in optical.find("origin").get("rpy").split()]
    rotation = Rotation.from_euler("xyz", rpy)
    # Optical right/down/forward correspond to body -Y/-Z/+X.
    np.testing.assert_allclose(rotation.apply(np.eye(3)),
                               [[0, -1, 0], [0, 0, -1], [1, 0, 0]], atol=1e-12)
