#!/usr/bin/env python3
"""Publish camera white features at their timestamped LiDAR world coordinates."""

import math
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

from igvc_rl.perception.white_lines import white_lidar_points, white_line_mask
from igvc_rl.ros.point_cloud import decode_xyz


def image_rgb(message):
    """Decode supported ROS byte images, including padded rows."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    if message.encoding not in channels:
        raise ValueError(f"Unsupported image encoding {message.encoding!r}")
    count = channels[message.encoding]
    if (message.width <= 0 or message.height <= 0 or message.step < message.width * count
            or len(message.data) < message.height * message.step):
        raise ValueError("Invalid image dimensions, row stride or data length")
    image = np.ndarray((message.height, message.width, count), dtype=np.uint8,
                       buffer=bytes(message.data), strides=(message.step, count, 1))
    if count == 1:
        return np.repeat(image, 3, axis=2)
    image = image[:, :, :3]
    return image[:, :, ::-1] if message.encoding.startswith("bgr") else image


def transform_parts(transform):
    t, q = transform.transform.translation, transform.transform.rotation
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    return np.array([t.x, t.y, t.z]), rotation


def stamp_seconds(message):
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


class WhiteLineDetector(Node):
    def __init__(self, **kwargs):
        super().__init__("white_line_detector", **kwargs)
        defaults = {
            "image_topic": "/camera/image", "camera_info_topic": "/camera/camera_info",
            "lidar_topic": "/lidar/points", "output_topic": "/boundaries/points",
            "fixed_frame": "world", "optical_frame": "camera_optical_frame",
            "max_distance_m": 8.0, "min_distance_m": 0.5,
            "max_sensor_skew_sec": 0.15, "stale_timeout_sec": 1.0,
            "max_processing_hz": 5.0, "min_value": 170, "max_saturation": 65,
            "min_component_pixels": 30, "min_elongation": 3.0, "pixel_radius": 2,
            "voxel_size_m": 0.04,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.values = {name: self.get_parameter(name).value for name in defaults}
        v = self.values
        for key in ("max_distance_m", "max_sensor_skew_sec", "stale_timeout_sec",
                    "max_processing_hz", "voxel_size_m", "min_elongation"):
            if not math.isfinite(v[key]) or v[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not 0 <= v["min_distance_m"] < v["max_distance_m"]:
            raise ValueError("Distance limits must satisfy 0 <= min < max")
        if (not 0 <= v["min_value"] <= 255 or not 0 <= v["max_saturation"] <= 255
                or v["min_component_pixels"] < 2 or v["pixel_radius"] < 0):
            raise ValueError("Invalid white component parameters")
        self.buffer = Buffer(cache_time=Duration(seconds=5))
        self.listener = TransformListener(self.buffer, self)
        self.images, self.clouds = deque(maxlen=8), deque(maxlen=8)
        self.info = None
        self.last_pair = None
        self.publisher = self.create_publisher(PointCloud2, v["output_topic"], qos_profile_sensor_data)
        self.create_subscription(Image, v["image_topic"], self._image, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, v["lidar_topic"], self._cloud, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, v["camera_info_topic"], self._info,
                                 qos_profile_sensor_data)
        # A wall-clock timer also clears the display when simulation time stops.
        self.timer = self.create_timer(1 / v["max_processing_hz"], self._process,
                                      clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _image(self, message):
        if self.images and stamp_seconds(message) < stamp_seconds(self.images[-1][0]):
            self.images.clear()
            self.clouds.clear()
            self.last_pair = None
        self.images.append((message, time.monotonic()))

    def _cloud(self, message):
        self.clouds.append((message, time.monotonic()))

    def _info(self, message):
        self.info = message

    def _publish(self, points, stamp):
        self.publisher.publish(create_cloud_xyz32(
            Header(frame_id=self.values["fixed_frame"], stamp=stamp), points
        ))

    def _empty(self):
        self._publish(np.empty((0, 3), dtype=np.float32), self.get_clock().now().to_msg())

    def _process(self):
        v = self.values
        now = time.monotonic()
        images = [(m, received) for m, received in self.images
                  if now - received < v["stale_timeout_sec"]]
        clouds = [(m, received) for m, received in self.clouds
                  if now - received < v["stale_timeout_sec"]]
        if not images or not clouds or self.info is None:
            self._empty()
            return
        # Prefer a recent matched pair over an unmatched newest image.
        pairs = [(image, min(clouds, key=lambda c: abs(stamp_seconds(c[0])
                                                     - stamp_seconds(image))))
                 for image, _ in reversed(images)]
        pair = next(((image, cloud) for image, (cloud, _) in pairs
                     if abs(stamp_seconds(image) - stamp_seconds(cloud))
                     <= v["max_sensor_skew_sec"]), None)
        if pair is None:
            self._empty()
            return
        image, cloud = pair
        identity = (stamp_seconds(image), stamp_seconds(cloud))
        if identity == self.last_pair:
            return
        try:
            if (self.info.width, self.info.height) != (image.width, image.height):
                raise ValueError("CameraInfo dimensions do not match image")
            if self.info.distortion_model not in ("", "plumb_bob", "rational_polynomial"):
                raise ValueError("Unsupported CameraInfo distortion model")
            camera_tf = self.buffer.lookup_transform(
                v["fixed_frame"], v["optical_frame"], Time.from_msg(image.header.stamp))
            lidar_tf = self.buffer.lookup_transform(
                v["fixed_frame"], cloud.header.frame_id, Time.from_msg(cloud.header.stamp))
            # Shared decoder handles organized row padding and endianness without
            # mutating the cached message (sensor_msgs_py Jazzy does not do both).
            xyz = decode_xyz(cloud)
            distances = np.linalg.norm(xyz, axis=1)
            xyz = xyz[np.isfinite(xyz).all(axis=1) & (distances >= v["min_distance_m"])
                      & (distances <= v["max_distance_m"])]
            lidar_origin, lidar_rotation = transform_parts(lidar_tf)
            world = xyz @ lidar_rotation.T + lidar_origin
            camera_origin, camera_rotation = transform_parts(camera_tf)
            mask = white_line_mask(
                image_rgb(image), min_value=v["min_value"], max_saturation=v["max_saturation"],
                min_pixels=v["min_component_pixels"], min_elongation=v["min_elongation"],
                pixel_radius=v["pixel_radius"],
            )
            points = white_lidar_points(world, mask, self.info.k, camera_origin,
                                        camera_rotation, distortion=self.info.d)
            if len(points):
                _, unique = np.unique(np.floor(points / v["voxel_size_m"]),
                                      axis=0, return_index=True)
                points = points[unique]
            self._publish(points, image.header.stamp)
            self.last_pair = identity
        except (TransformException, ValueError, AssertionError) as error:
            self._empty()
            self.get_logger().warning(f"White point projection waiting: {error}",
                                      throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = WhiteLineDetector()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
