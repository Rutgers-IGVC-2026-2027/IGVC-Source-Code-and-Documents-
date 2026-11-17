"""Generate isolated Gazebo worlds from the team ramp and robot sources."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from igvc_rl.simulation.ramp import RampProfile, _box, _text, generate_ramp_assets

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path)
parser.add_argument("run", type=Path)
parser.add_argument("scene", choices=["flat", "straight", "oblique", "barrel"])
args = parser.parse_args()
share = args.repo / "sim/gazebo/igvc_blender_course"
profile = RampProfile(width=2.8)
world_path, _, robot_path = generate_ramp_assets(
    args.run, share / "worlds/igvc_6200.sdf",
    args.repo / "robot/description/igvc_robot.sdf", profile,
)
world_doc = ET.parse(world_path)
world = world_doc.find("world")
if args.scene == "flat":
    world.remove(world.find("model[@name='ramp']"))
for i, (x, y, z) in enumerate([(-4.1, 2.1, .9), (4.2, 4.6, 1.1), (-4.6, 7.8, 1.4),
                               (4.3, 9.5, .7), (-3.8, 12.7, 1.0), (3.9, 14., .9)]):
    _box(world, f"landmark_{i}", f"{x} {y} {z/2} 0 0 0", f".9 1.5 {z}", ".32 .47 .53 1")
barrel = [.70, 6.6, .29, .72] if args.scene == "barrel" else None
if barrel:
    x, y, radius, length = barrel
    z = profile.z(y) + length / 2
    model = ET.SubElement(world, "model", name="evaluation_barrel")
    _text(model, "static", "true")
    _text(model, "pose", f"{x} {y} {z} 0 0 0")
    link = ET.SubElement(model, "link", name="barrel")
    for kind in ("collision", "visual"):
        item = ET.SubElement(link, kind, name=kind)
        cylinder = ET.SubElement(ET.SubElement(item, "geometry"), "cylinder")
        _text(cylinder, "radius", radius)
        _text(cylinder, "length", length)
        if kind == "visual":
            _text(ET.SubElement(item, "material"), "ambient", ".95 .33 .08 1")
world_doc.write(world_path, encoding="utf-8", xml_declaration=True)

robot_doc = ET.parse(robot_path)
body = robot_doc.find(".//link[@name='base_link']")
mount = [float(v) for v in body.find("sensor[@name='lidar']/pose").text.split()]
if any(mount[3:]):
    raise ValueError("The benchmark expects lidar axes parallel to base_link")
sensor = ET.SubElement(body, "sensor", name="bench_imu", type="imu")
for key, val in [("pose", "0 0 0 0 0 0"), ("always_on", "true"), ("update_rate", 200),
                 ("topic", "/sim/imu"), ("gz_frame_id", "base_link")]:
    _text(sensor, key, val)
ET.SubElement(sensor, "imu")
if world.find("plugin[@name='gz::sim::systems::Imu']") is None:
    ET.SubElement(world, "plugin", filename="gz-sim-imu-system", name="gz::sim::systems::Imu")
world_doc.write(world_path, encoding="utf-8", xml_declaration=True)
robot_doc.write(robot_path, encoding="utf-8", xml_declaration=True)

bridge = yaml.safe_load((share / "config/robot_bridge.yaml").read_text())
bridge = [item for item in bridge if item["ros_topic_name"] in {
    "/clock", "/cmd_vel", "/lidar/points", "/ground_truth/odom", "/camera/image",
}]
next(item for item in bridge if item["ros_topic_name"] == "/clock")["gz_topic_name"] = (
    "/world/igvc_blender_6200/clock"
)
for topic, ros_type, gz_type in (
    ("/sim/imu", "sensor_msgs/msg/Imu", "gz.msgs.IMU"),
    ("/ramp/side_image", "sensor_msgs/msg/Image", "gz.msgs.Image"),
):
    bridge.append({"ros_topic_name": topic, "gz_topic_name": topic,
                   "ros_type_name": ros_type, "gz_type_name": gz_type,
                   "direction": "GZ_TO_ROS", "qos_profile": "SENSOR_DATA"})
(args.run / "bridge.yaml").write_text(yaml.safe_dump(bridge))
(args.run / "scene.json").write_text(json.dumps({
    "scene": args.scene, "world": world_path.name, "robot": robot_path.name,
    "mount": mount[:3], "barrel": barrel, "speed_mps": .65,
    "stop_y": 5.65 if barrel else 12.0, "ramp": args.scene != "flat",
    "start_x": -.64 if args.scene == "oblique" else 0.,
    "start_yaw_deg": 80 if args.scene == "oblique" else 90,
}, indent=2) + "\n")
