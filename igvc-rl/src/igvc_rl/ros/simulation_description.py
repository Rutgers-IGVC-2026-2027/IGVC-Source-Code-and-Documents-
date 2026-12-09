"""RViz description rooted at the same base_link used by Gazebo odometry."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path


def visualization_description(path):
    """Keep the source model, but avoid giving base_link a second TF parent."""
    robot = ET.parse(Path(path)).getroot()
    for element in list(robot):
        if (element.tag == "link" and element.get("name") == "base_footprint") or (
            element.tag == "joint" and element.get("name") == "base_joint"
        ):
            robot.remove(element)
        elif element.tag == "gazebo":
            robot.remove(element)
    ET.SubElement(robot, "link", name="camera_optical_frame")
    joint = ET.SubElement(robot, "joint", name="camera_optical_joint", type="fixed")
    ET.SubElement(joint, "parent", link="camera_link")
    ET.SubElement(joint, "child", link="camera_optical_frame")
    ET.SubElement(joint, "origin", xyz="0 0 0", rpy=f"{-math.pi / 2} 0 {-math.pi / 2}")
    # This description is for display/TF only; KDL cannot represent root inertia.
    base = robot.find("link[@name='base_link']")
    if base.find("inertial") is not None:
        base.remove(base.find("inertial"))
    # Give the chassis and tires distinct materials in the RobotModel display.
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            material = ET.SubElement(visual, "material", name=link.get("name") + "_color")
            color = "0.08 0.08 0.08 1" if "wheel" in link.get("name") else "0.15 0.55 0.95 1"
            ET.SubElement(material, "color", rgba=color)
    return ET.tostring(robot, encoding="unicode")
