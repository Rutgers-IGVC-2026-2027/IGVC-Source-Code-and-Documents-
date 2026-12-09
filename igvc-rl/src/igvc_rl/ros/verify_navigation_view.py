#!/usr/bin/env python3
"""Read-only live check of the topics and TF needed by the combined RViz view."""

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import rclpy
from nav_msgs.msg import Path as PathMessage
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--require-ramp", action="store_true")
    parser.add_argument("--path-topic", default="/astar_controller/path")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rclpy.init(args=[])
    node = Node("navigation_view_probe")
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    maxima = {"clusters": 0, "boxes": 0, "inclined_ground": 0, "white_points": 0,
              "planned_path_poses": 0}
    frames = {}
    description = {"received": False, "root": None}

    def cloud(name):
        def receive(message):
            maxima[name] = max(maxima[name], message.width * message.height)
            frames[name] = message.header.frame_id
        return receive

    for name, topic in (("clusters", "/obstacles/clusters"),
                        ("inclined_ground", "/terrain/inclined_ground"),
                        ("white_points", "/boundaries/points")):
        node.create_subscription(PointCloud2, topic, cloud(name), qos_profile_sensor_data)

    def boxes(message):
        count = sum(m.action == Marker.ADD and m.type == Marker.LINE_LIST
                    for m in message.markers)
        maxima["boxes"] = max(maxima["boxes"], count)

    def path(message):
        maxima["planned_path_poses"] = max(maxima["planned_path_poses"], len(message.poses))
        frames["planned_path"] = message.header.frame_id

    def robot(message):
        model = ET.fromstring(message.data)
        children = {j.find("child").get("link") for j in model.findall("joint")}
        roots = {link.get("name") for link in model.findall("link")} - children
        description.update(received=True, root=sorted(roots))

    node.create_subscription(MarkerArray, "/obstacles/markers", boxes, 1)
    node.create_subscription(PathMessage, args.path_topic, path, latched)
    node.create_subscription(String, "/robot_description", robot, latched)
    required_links = ("base_link", "lidar_link", "camera_link", "camera_optical_frame",
                      "front_left_wheel", "rear_left_wheel", "front_right_wheel", "rear_right_wheel")
    transforms = set()
    deadline = time.monotonic() + args.timeout
    passed = False
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            for link in required_links:
                try:
                    buffer.lookup_transform("world", link, Time())
                    transforms.add(link)
                except TransformException:
                    pass
            required = ["clusters", "boxes", "white_points", "planned_path_poses"]
            if args.require_ramp:
                required.append("inclined_ground")
            passed = (all(maxima[key] > 0 for key in required)
                      and description["root"] == ["base_link"]
                      and len(transforms) == len(required_links)
                      and frames.get("white_points") == "world"
                      and frames.get("planned_path") == "world")
            if passed:
                break
        report = {"passed": passed, "maxima": maxima, "frames": frames,
                  "robot_description": description, "world_transforms": sorted(transforms),
                  "require_ramp": args.require_ramp, "path_topic": args.path_topic}
        encoded = json.dumps(report, indent=2)
        print(encoded)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded + "\n")
    finally:
        del listener
        node.destroy_node()
        rclpy.shutdown()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
