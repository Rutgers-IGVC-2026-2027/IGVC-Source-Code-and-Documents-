"""Bounded check of native 3D LiDAR messages and timestamped RViz transforms."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import dtype_from_fields
from tf2_ros import Buffer, TransformException, TransformListener


def summarize_cloud(cloud):
    """Validate the binary layout and report finite returns across vertical rows."""
    if cloud.width < 1 or cloud.height < 2 or cloud.point_step < 1:
        raise ValueError("Expected an organized point cloud with multiple vertical rows")
    if cloud.row_step < cloud.width * cloud.point_step:
        raise ValueError("Point cloud row_step is shorter than its point data")
    if len(cloud.data) != cloud.row_step * cloud.height:
        raise ValueError("Point cloud byte length does not match row_step * height")
    fields = {field.name: field for field in cloud.fields}
    for name in ("x", "y", "z"):
        if name not in fields or fields[name].count != 1:
            raise ValueError(f"Missing scalar {name} field")
        field = fields[name]
        if field.datatype != PointField.FLOAT32 or field.offset + 4 > cloud.point_step:
            raise ValueError(f"Invalid FLOAT32 {name} field")
    dtype = dtype_from_fields(cloud.fields, point_step=cloud.point_step)
    dtype = dtype.newbyteorder(">" if cloud.is_bigendian else "<")
    points = np.ndarray(
        shape=(cloud.height, cloud.width),
        dtype=dtype,
        buffer=cloud.data,
        strides=(cloud.row_step, cloud.point_step),
    )
    xyz = np.stack([points[name] for name in ("x", "y", "z")], axis=-1)
    finite = np.isfinite(xyz).all(axis=-1)
    rows = int(np.count_nonzero(finite.any(axis=1)))
    valid = xyz[finite]
    if rows < 2:
        raise ValueError("Fewer than two vertical rows have finite XYZ returns")
    z_span = float(np.ptp(valid[:, 2]))
    return {
        "frame_id": cloud.header.frame_id,
        "width": cloud.width,
        "height": cloud.height,
        "point_step": cloud.point_step,
        "row_step": cloud.row_step,
        "byte_length": len(cloud.data),
        "fields": list(fields),
        "finite_points": int(len(valid)),
        "finite_vertical_rows": rows,
        "xyz_min_m": valid.min(axis=0).tolist(),
        "xyz_max_m": valid.max(axis=0).tolist(),
        "vertical_extent_m": z_span,
    }


class LidarVerifier(Node):
    def __init__(self, options):
        super().__init__("verify_lidar")
        self.options = options
        self.messages = 0
        self.first_stamp = None
        self.last_stamp = None
        self.stamps = deque(maxlen=20)
        self.summary = None
        self.error = None
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.create_subscription(
            PointCloud2, options.topic, self._cloud, qos_profile_sensor_data
        )

    def _cloud(self, cloud):
        if self.error:
            return
        try:
            summary = summarize_cloud(cloud)
            if cloud.header.frame_id != "lidar_link":
                raise ValueError(f"Expected frame lidar_link, got {cloud.header.frame_id!r}")
            if (cloud.width, cloud.height) != (self.options.width, self.options.height):
                raise ValueError(f"Unexpected cloud dimensions: {cloud.width} x {cloud.height}")
            stamp = cloud.header.stamp.sec * 1_000_000_000 + cloud.header.stamp.nanosec
            if self.last_stamp is not None:
                if stamp < self.last_stamp:
                    raise ValueError("LiDAR timestamps moved backwards")
                if stamp == self.last_stamp:
                    return
            if self.first_stamp is None:
                self.first_stamp = stamp
            self.last_stamp = stamp
            self.messages += 1
            self.stamps.append(cloud.header.stamp)
            self.summary = summary
        except (ValueError, TypeError) as error:
            self.error = str(error)

    def result(self):
        if self.error or self.messages < self.options.min_messages:
            return None
        for stamp in reversed(self.stamps):
            try:
                transform = self.buffer.lookup_transform(
                    "world", "lidar_link", Time.from_msg(stamp)
                )
            except TransformException:
                continue
            position = transform.transform.translation
            elapsed = (self.last_stamp - self.first_stamp) / 1e9
            return {
                "status": "PASS",
                "topic": self.options.topic,
                "messages": self.messages,
                "rate_hz_sim_time": (self.messages - 1) / elapsed,
                "cloud": self.summary,
                "timestamped_world_transform": {
                    "stamp_sec": stamp.sec + stamp.nanosec / 1e9,
                    "translation_m": [position.x, position.y, position.z],
                },
            }
        return None


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/lidar/points")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--min-messages", type=int, default=3)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--json-out", type=Path)
    options, ros_args = parser.parse_known_args(args)
    if not 0 < options.timeout <= 120 or options.min_messages < 2:
        parser.error("timeout must be in (0,120] seconds and min-messages >= 2")
    rclpy.init(args=ros_args)
    node = LidarVerifier(options)
    result = None
    started = time.monotonic()
    try:
        while time.monotonic() - started < options.timeout and not node.error:
            rclpy.spin_once(node, timeout_sec=0.1)
            result = node.result()
            if result:
                break
        if result is None:
            result = {
                "status": "FAIL",
                "messages": node.messages,
                "error": node.error or "Timed out waiting for 3D points and timestamped world TF",
            }
        result["elapsed_wall_sec"] = time.monotonic() - started
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    text = json.dumps(result, indent=2) + "\n"
    if options.json_out:
        options.json_out.parent.mkdir(parents=True, exist_ok=True)
        options.json_out.write_text(text)
    print(text, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
