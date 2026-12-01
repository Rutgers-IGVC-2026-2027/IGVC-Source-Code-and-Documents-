"""Evaluator-only native capture. No controller imports this module."""

import argparse
import csv
import json
import signal
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data as qos
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import Image, PointCloud2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    n = rclpy.create_node("benchmark_capture")
    stop = False
    video = None
    camera_rows = []
    counts = {}
    truth = (a.output / "truth.csv").open("w", buffering=1)
    tw = csv.writer(truth)
    tw.writerow(["t", "wall", "x", "y", "z", "yaw", "roll", "pitch"])
    cf = (a.output / "contacts.jsonl").open("w", buffering=1)
    commands = (a.output / "commands.csv").open("w", buffering=1)
    cw = csv.writer(commands)
    cw.writerow(["wall", "v", "w"])

    def stamp(m):
        return m.sec + m.nanosec * 1e-9

    def odom(m):
        import math

        q = m.pose.pose.orientation
        v = m.pose.pose.position
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x))))
        tw.writerow([stamp(m.header.stamp), time.monotonic(), v.x, v.y, v.z, yaw, roll, pitch])
        counts["truth"] = counts.get("truth", 0) + 1

    def image(m):
        nonlocal video
        rgb = (
            np.frombuffer(m.data, np.uint8)
            .reshape(m.height, m.step)[:, : m.width * 3]
            .reshape(m.height, m.width, 3)
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if m.encoding.lower() == "rgb8" else rgb
        if video is None:
            # ASSUMPTION (native camera configuration): encode captured frames at nominal 30 fps and retain exact sensor stamps separately.
            video = cv2.VideoWriter(
                str(a.output / "camera.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (m.width, m.height),
            )
            if not video.isOpened():
                raise RuntimeError("camera encoder failed")
            cv2.imwrite(str(a.output / "camera-first.png"), bgr)
        video.write(bgr)
        camera_rows.append([len(camera_rows), stamp(m.header.stamp), time.monotonic()])
        counts["camera"] = len(camera_rows)

    def contact(topic, m):
        if m.contacts:
            cf.write(
                json.dumps(
                    dict(
                        topic=topic,
                        t=stamp(m.header.stamp),
                        wall=time.monotonic(),
                        pairs=[[c.collision1.name, c.collision2.name] for c in m.contacts],
                    )
                )
                + "\n"
            )

    n.create_subscription(Odometry, "/ground_truth/odom", odom, qos)
    n.create_subscription(Image, "/camera/image", image, qos)
    n.create_subscription(
        PointCloud2, "/lidar/points", lambda m: counts.update(lidar=counts.get("lidar", 0) + 1), qos
    )
    n.create_subscription(
        Twist, "/cmd_vel", lambda m: cw.writerow([time.monotonic(), m.linear.x, m.angular.z]), qos
    )
    for k in ("chassis", "payload", "front_left", "front_right", "rear_left", "rear_right"):
        topic = f"/evaluation/contact/{k}_collision"
        n.create_subscription(Contacts, topic, lambda m, t=topic: contact(t, m), qos)

    def halt(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    try:
        while not stop:
            rclpy.spin_once(n, timeout_sec=0.1)
    finally:
        if video is not None:
            video.release()
        with (a.output / "camera-stamps.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["frame", "simulation_stamp_s", "wall"])
            w.writerows(camera_rows)
        (a.output / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
        truth.close()
        cf.close()
        commands.close()
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
