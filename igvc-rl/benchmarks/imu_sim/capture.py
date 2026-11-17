"""Capture native Gazebo cloud, IMU, truth and camera during an isolated drive."""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy


def ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def vec(msg):
    return [msg.x, msg.y, msg.z]


class Capture(Node):
    def __init__(self, folder):
        super().__init__("imu_sim_capture")
        self.folder = folder
        self.scene = json.loads((folder / "scene.json").read_text())
        self.bridge = CvBridge()
        self.truth, self.imu = [], []
        self.scans, self.camera, self.side = [], [], []
        self.start = self.stop = None
        self.pub = self.create_publisher(Twist, "/cmd_vel", 5)
        for message, topic, callback in (
            (Odometry, "/ground_truth/odom", self.on_truth),
            (Imu, "/sim/imu", self.on_imu),
            (PointCloud2, "/lidar/points", self.on_scan),
            (Image, "/camera/image", lambda msg: self.on_image(msg, self.camera)),
            (Image, "/ramp/side_image", lambda msg: self.on_image(msg, self.side)),
        ):
            self.create_subscription(message, topic, callback, qos_profile_sensor_data)
        self.create_timer(.05, self.drive)

    def on_truth(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.truth.append((ns(msg.header), *vec(p), q.x, q.y, q.z, q.w))

    def on_imu(self, msg):
        self.imu.append((ns(msg.header), *vec(msg.angular_velocity), *vec(msg.linear_acceleration)))

    def on_scan(self, msg):
        pts = read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
        self.scans.append((ns(msg.header), pts))

    def on_image(self, msg, output):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        frame = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
        ok, packed = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
        if ok:
            output.append((ns(msg.header), packed))

    def drive(self):
        if not (self.truth and self.scans and self.imu):
            return
        stamp, _, y, _, qx, qy, qz, qw = self.truth[-1]
        if self.start is None:
            self.start = stamp
        command = Twist()
        if y >= self.scene["stop_y"] and self.stop is None:
            self.stop = stamp
        if stamp - self.start >= 2_500_000_000 and self.stop is None:
            command.linear.x = self.scene["speed_mps"]
            heading = self.scene["start_yaw_deg"] if y < 3.6 else 90.
            yaw = math.atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz))
            error = math.remainder(math.radians(heading) - yaw, 2 * math.pi)
            command.angular.z = min(.5, max(-.5, 2.2 * error))
        self.pub.publish(command)

    def save(self):
        if self.start is None:
            raise RuntimeError(f"No joint input: truth={len(self.truth)} clouds={len(self.scans)} imu={len(self.imu)}")
        end = self.stop + 650_000_000 if self.stop is not None else self.truth[-1][0]
        def select(rows):
            return [(stamp, data) for stamp, data in rows if self.start <= stamp <= end]

        scans = select(self.scans)
        np.savez_compressed(self.folder / "sensors.npz",
                            truth=np.array(self.truth), imu=np.array(self.imu),
                            scan_stamps=np.array([stamp for stamp, _ in scans], dtype=np.int64),
                            point_counts=np.array([len(data) for _, data in scans]),
                            xyz=np.concatenate([data for _, data in scans]))
        for name, rows in (("camera", self.camera), ("side", self.side)):
            folder = self.folder / name
            folder.mkdir()
            for stamp, packed in select(rows):
                (folder / f"{stamp}.jpg").write_bytes(packed.tobytes())
        result = {"start_ns": self.start, "stop_ns": self.stop, "last_ns": end,
                  "scan_count": len(scans), "imu_count": len(self.imu), "truth_count": len(self.truth),
                  "end_xyz": self.truth[-1][1:4], "camera_frames": len(select(self.camera)),
                  "side_frames": len(select(self.side))}
        (self.folder / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return self.stop is not None


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path)
args = parser.parse_args()
rclpy.init()
node = Capture(args.folder)
deadline = time.monotonic() + 52
try:
    while time.monotonic() < deadline and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.02)
        if node.stop is not None and node.truth[-1][0] >= node.stop + 650_000_000:
            break
    success = node.save()
finally:
    for _ in range(4):
        node.pub.publish(Twist())
        rclpy.spin_once(node, timeout_sec=.02)
    node.destroy_node()
    rclpy.try_shutdown()
raise SystemExit(0 if success else 2)
