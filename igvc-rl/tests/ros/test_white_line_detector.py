"""Drive the vision/LiDAR publisher with messages, calibration and TF."""

# ruff: noqa: E402
import os
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("cv2")

from geometry_msgs.msg import TransformStamped
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import read_points_numpy
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster

from igvc_rl.ros.white_line_detector import WhiteLineDetector, image_rgb


@pytest.mark.parametrize("encoding", ["rgb8", "bgr8", "rgba8", "bgra8", "mono8"])
def test_padded_image_decode(encoding):
    channels = 1 if encoding == "mono8" else 4 if "a8" in encoding else 3
    source = np.zeros((2, 3, channels), dtype=np.uint8)
    source[:] = np.arange(channels) + 20
    padded = np.zeros((2, 3 * channels + 7), dtype=np.uint8)
    padded[:, :3 * channels] = source.reshape(2, -1)
    message = Image(height=2, width=3, encoding=encoding, step=padded.shape[1],
                    data=padded.tobytes())
    decoded = image_rgb(message)
    expected = ([20, 20, 20] if channels == 1 else
                [22, 21, 20] if encoding.startswith("bgr") else [20, 21, 22])
    np.testing.assert_array_equal(decoded[1, 2], expected)
    message.step = 1
    with pytest.raises(ValueError, match="stride"):
        image_rgb(message)


@pytest.mark.parametrize("bigendian,padding", [(False, 0), (True, 0), (False, 8), (True, 8)])
def test_publishes_measured_world_points_and_clears_stale_or_unmatched_inputs(bigendian, padding):
    context = Context()
    rclpy.init(context=context, domain_id=130 + os.getpid() % 60,
               signal_handler_options=SignalHandlerOptions.NO)
    node = WhiteLineDetector(context=context, parameter_overrides=[
        Parameter("max_processing_hz", value=20.0),
        Parameter("stale_timeout_sec", value=0.5),
        Parameter("min_component_pixels", value=5),
        Parameter("pixel_radius", value=0),
    ])
    probe = Node("white_point_probe", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    executor.add_node(probe)
    images = probe.create_publisher(Image, "/camera/image", qos_profile_sensor_data)
    scans = probe.create_publisher(PointCloud2, "/lidar/points", qos_profile_sensor_data)
    infos = probe.create_publisher(CameraInfo, "/camera/camera_info", qos_profile_sensor_data)
    received = []
    probe.create_subscription(PointCloud2, "/boundaries/points", received.append,
                              qos_profile_sensor_data)
    broadcaster = StaticTransformBroadcaster(probe)
    rotation = Rotation.from_euler("xyz", [.1, -.2, .4])
    origin = np.array([2., 3., 1.])
    camera_tf = TransformStamped(header=Header(frame_id="world"),
                                 child_frame_id="camera_optical_frame")
    camera_tf.transform.translation.x, camera_tf.transform.translation.y = origin[:2]
    camera_tf.transform.translation.z = origin[2]
    q = rotation.as_quat()
    (camera_tf.transform.rotation.x, camera_tf.transform.rotation.y,
     camera_tf.transform.rotation.z, camera_tf.transform.rotation.w) = q
    lidar_tf = TransformStamped(header=Header(frame_id="world"), child_frame_id="test_lidar")
    lidar_tf.transform.rotation.w = 1.
    broadcaster.sendTransform([camera_tf, lidar_tf])
    info = CameraInfo(width=80, height=60, distortion_model="plumb_bob",
                      k=[60., 0., 40., 0., 60., 30., 0., 0., 1.])
    rgb = np.zeros((60, 80, 3), dtype=np.uint8)
    rgb[10:50, 40:42] = 255
    stamp = probe.get_clock().now().to_msg()
    image = Image(header=Header(stamp=stamp, frame_id="camera_link"),
                  width=80, height=60, encoding="rgb8", step=240, data=rgb.tobytes())
    camera_points = np.array([[0, 0, 2], [0, .3, 2], [.6, 0, 2]])
    world = rotation.apply(camera_points) + origin
    dtype = np.dtype({"names": ["z", "intensity", "x", "y"],
                      "formats": [">f4" if bigendian else "<f4"] * 4,
                      "offsets": [0, 4, 8, 12], "itemsize": 24})
    row_step = dtype.itemsize + padding
    data = bytearray(3 * row_step)
    view = np.ndarray((3, 1), dtype=dtype, buffer=data, strides=(row_step, dtype.itemsize))
    for index, name in enumerate(("x", "y", "z")):
        view[name][:, 0] = world[:, index]
    cloud = PointCloud2(header=Header(stamp=stamp, frame_id="test_lidar"),
                       width=1, height=3, is_bigendian=bigendian,
                       point_step=dtype.itemsize, row_step=row_step, data=bytes(data),
                       fields=[PointField(name=name, offset=dtype.fields[name][1],
                                          datatype=PointField.FLOAT32, count=1)
                               for name in dtype.names])

    def wait(predicate, publish=True, timeout=5):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            if publish:
                infos.publish(info)
                images.publish(image)
                scans.publish(cloud)
            executor.spin_once(timeout_sec=0.01)
        assert predicate(), "White point publisher did not reach expected state"

    try:
        wait(lambda: any(m.width == 2 for m in received))
        result = next(m for m in received if m.width == 2)
        assert result.header.frame_id == "world" and result.header.stamp == stamp
        actual = read_points_numpy(result, field_names=("x", "y", "z"))
        np.testing.assert_allclose(actual[np.argsort(actual[:, 0])],
                                   world[:2][np.argsort(world[:2, 0])], atol=1e-6)
        wait(lambda: received[-1].width == 0, publish=False)
        # Clear after stale inputs, then reject a fresh pair separated by one second.
        node.images.clear()
        node.clouds.clear()
        image.header.stamp = Time(seconds=stamp.sec + 2, nanoseconds=stamp.nanosec).to_msg()
        cloud.header.stamp = Time(seconds=stamp.sec + 3, nanoseconds=stamp.nanosec).to_msg()
        received.clear()
        wait(lambda: len(received) >= 2)
        assert all(m.width == 0 for m in received)
        # A new matched image without paint must publish an empty cloud.
        cloud.header.stamp = image.header.stamp
        image.data = bytes(len(image.data))
        wait(lambda: node.last_pair == (float(stamp.sec + 2) + stamp.nanosec * 1e-9,) * 2)
        assert received[-1].width == 0
    finally:
        executor.shutdown()
        node.destroy_node()
        probe.destroy_node()
        context.shutdown()
