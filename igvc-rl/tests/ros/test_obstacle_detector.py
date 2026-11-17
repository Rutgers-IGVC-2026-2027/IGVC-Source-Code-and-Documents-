"""Exercise the compiled detector from Python through ROS messages and TF."""

# ruff: noqa: E402
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("visualization_msgs")

from ament_index_python.packages import PackageNotFoundError, get_package_prefix
from geometry_msgs.msg import TransformStamped
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message, serialize_message
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32, dtype_from_fields
from std_msgs.msg import Header, String
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from tests.support.obstacle_reference import DetectorConfig, detect_obstacles
from tests.support.obstacle_messages import cloud_xyz, detection_messages, transform_xyz

try:
    PREFIX = Path(get_package_prefix("igvc_blender_course"))
except PackageNotFoundError:
    pytest.skip("Build and source igvc_blender_course", allow_module_level=True)
EXECUTABLE = Path(os.environ.get(
    "IGVC_OBSTACLE_EXECUTABLE", PREFIX / "lib/igvc_blender_course/obstacle_detector"
))
pytestmark = pytest.mark.skipif(not EXECUTABLE.is_file(), reason="Build the C++ detector")


@pytest.fixture
def system(tmp_path, request):
    domain = 120 + os.getpid() % 80
    context = Context()
    rclpy.init(context=context, domain_id=domain, signal_handler_options=SignalHandlerOptions.NO)
    probe = Node("obstacle_test_probe", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(probe)
    publisher = probe.create_publisher(PointCloud2, "/test_obstacles/input", qos_profile_sensor_data)
    statuses, clouds, filtered, markers = [], [], [], []
    probe.create_subscription(
        String, "/obstacles/status", lambda m: statuses.append(json.loads(m.data)), 10
    )
    probe.create_subscription(PointCloud2, "/obstacles/clusters", clouds.append, qos_profile_sensor_data)
    probe.create_subscription(PointCloud2, "/obstacles/filtered", filtered.append, qos_profile_sensor_data)
    probe.create_subscription(MarkerArray, "/obstacles/markers", markers.append, 10)
    broadcaster = StaticTransformBroadcaster(probe)
    transform = TransformStamped(header=Header(frame_id="base_link"), child_frame_id="test_lidar")
    transform.transform.translation.z = 0.3
    transform.transform.rotation.w = 1.0
    broadcaster.sendTransform(transform)
    entrypoint = getattr(request, "param", "native")
    command = (
        [sys.executable, str(PREFIX / "lib/igvc_blender_course/obstacle_detector.py")]
        if entrypoint == "compatibility" else [str(EXECUTABLE)]
    )
    command += [
        "--ros-args", "-p", "use_sim_time:=true",  # No /clock: watchdog must still run.
        "-p", "input_topic:=/test_obstacles/input",
        "-p", "stale_timeout_sec:=0.6", "-p", "max_processing_hz:=20.0",
    ]
    if entrypoint == "standalone":
        config = tmp_path / "detector.yaml"
        config.write_text(yaml.safe_dump({"obstacle_detector": {"ros__parameters": {
            "input_topic": "/test_obstacles/input", "stale_timeout_sec": 0.6,
            "max_processing_hz": 20.0,
        }}}))
        command = [
            "ros2", "launch", "igvc_blender_course", "obstacles.launch.py",
            f"config:={config}", "rviz:=false",
        ]
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
               ROS_LOG_DIR=str(tmp_path / "ros_logs"))
    with (tmp_path / "node.log").open("w+") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)

        def wait(predicate, message=None, timeout=8):
            deadline = time.monotonic() + timeout
            while not predicate() and time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                if message is not None:
                    publisher.publish(message)
                executor.spin_once(timeout_sec=0.02)
            if not predicate():
                log.flush()
                log.seek(0)
                pytest.fail(f"Condition timed out; status={statuses[-3:]}\n{log.read()}")

        try:
            yield probe, statuses, clouds, filtered, markers, transform, broadcaster, wait
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            executor.shutdown()
            probe.destroy_node()
            context.shutdown()
            assert process.returncode == 0, "C++ detector did not shut down cleanly"


def example(probe):
    a = np.array([[2, 0, -0.3], [2.1, 0, -0.3], [2, 0.1, -0.3],
                  [2, 0, -0.2], [2.1, 0.1, -0.3]])
    points = np.vstack([a, a + [2, 1, 0], [6, 0, -0.3],
                        [2, 0, -0.6], [20, 0, 0], [0.1, 0, -0.3]])
    return create_cloud_xyz32(
        Header(frame_id="test_lidar", stamp=probe.get_clock().now().to_msg()), points
    )


def assert_parity(message, cloud, filtered, markers, transform):
    expected, labels = detect_obstacles(transform_xyz(cloud_xyz(message), transform), DetectorConfig())
    expected_cloud, expected_markers = detection_messages(cloud.header, expected, labels)
    np.testing.assert_allclose(cloud_xyz(filtered), expected.astype(np.float32), atol=1e-6)
    assert bytes(cloud.data) == bytes(expected_cloud.data)
    assert markers == deserialize_message(serialize_message(expected_markers), MarkerArray)
    assert cloud.header.stamp == message.header.stamp
    assert cloud.header.frame_id == "base_link"


@pytest.mark.parametrize("system", ["native", "compatibility", "standalone"], indirect=True)
def test_filter_cluster_timestamp_empty_and_stale_clear(system):
    probe, statuses, clouds, filtered, markers, transform, _, wait = system
    message = example(probe)
    wait(lambda: bool(statuses and clouds and filtered and markers), message)
    status = statuses[-1]
    assert status["state"] == "ok" and status["clusters"] == 2
    assert status["filtered_points"] == 11 and status["clustered_points"] == 10
    assert status["noise_points"] == 1
    assert_parity(message, clouds[-1], filtered[-1], markers[-1], transform)
    wait(lambda: statuses[-1]["state"] == "stale_input")
    wait(lambda: clouds[-1].width == 0 and len(markers[-1].markers) == 1)
    assert markers[-1].markers[0].action == Marker.DELETEALL
    empty = create_cloud_xyz32(message.header, np.empty((0, 3)))
    wait(lambda: statuses[-1]["state"] == "ok" and statuses[-1]["clusters"] == 0, empty)


@pytest.mark.parametrize("bigendian,padding", [(False, 0), (True, 0), (False, 8), (True, 8)])
def test_organized_layout_extra_fields_and_endianness(system, bigendian, padding):
    probe, statuses, clouds, filtered, markers, transform, _, wait = system
    original = example(probe)
    points = cloud_xyz(original)
    dtype = np.dtype({
        "names": ["intensity", "z", "x", "y"], "formats": [">f4" if bigendian else "<f4"] * 4,
        "offsets": [0, 4, 12, 16], "itemsize": 24,
    })
    row_step = 7 * dtype.itemsize + padding
    data = bytearray(2 * row_step)
    view = np.ndarray((2, 7), dtype=dtype, buffer=data, strides=(row_step, dtype.itemsize))
    for i, name in enumerate(("x", "y", "z")):
        view[name] = points[:, i].reshape(2, 7)
    message = PointCloud2(
        header=original.header, width=7, height=2, point_step=24, row_step=row_step,
        is_bigendian=bigendian,
        fields=[PointField(name=name, offset=dtype.fields[name][1], datatype=PointField.FLOAT32, count=1)
                for name in dtype.names], data=bytes(data),
    )
    wait(lambda: bool(statuses and clouds and filtered and markers), message)
    assert_parity(message, clouds[-1], filtered[-1], markers[-1], transform)


def test_pitch_roll_and_mount_translation(system):
    probe, statuses, clouds, filtered, markers, transform, broadcaster, wait = system
    original = example(probe)
    base_points = transform_xyz(cloud_xyz(original), transform)
    rotation = Rotation.from_euler("xyz", [0.15, -0.25, 0.3])
    q = rotation.as_quat()
    transform.child_frame_id = "tilted_lidar"
    transform.transform.rotation.x, transform.transform.rotation.y = map(float, q[:2])
    transform.transform.rotation.z, transform.transform.rotation.w = map(float, q[2:])
    broadcaster.sendTransform(transform)
    original.header.frame_id = "tilted_lidar"
    message = create_cloud_xyz32(
        original.header, rotation.inv().apply(base_points - [0, 0, 0.3])
    )
    wait(lambda: bool(statuses and clouds and filtered and markers), message)
    expected, labels = detect_obstacles(transform_xyz(cloud_xyz(message), transform), DetectorConfig())
    np.testing.assert_allclose(cloud_xyz(filtered[-1]), expected.astype(np.float32), atol=1e-6)
    packed = np.frombuffer(bytes(clouds[-1].data), dtype=dtype_from_fields(clouds[-1].fields))
    np.testing.assert_array_equal(packed["label"], labels[labels >= 0])


@pytest.mark.parametrize("kind", ["short_data", "bad_stride", "missing_z", "bad_offset", "vector_x", "no_frame"])
def test_malformed_cloud_rejected_without_crash(system, kind):
    probe, statuses, clouds, filtered, markers, _, _, wait = system
    message = example(probe)
    if kind == "short_data":
        message.data = bytes(message.data)[:-1]
    elif kind == "bad_stride":
        message.row_step = 1
    elif kind == "missing_z":
        message.fields = message.fields[:2]
    elif kind == "bad_offset":
        message.fields[0].offset = message.point_step
    elif kind == "vector_x":
        message.fields[0].count = 2
    else:
        message.header.frame_id = ""
    wait(lambda: bool(statuses and clouds and markers), message)
    assert statuses[-1]["state"] == "invalid_input"
    assert clouds[-1].width == 0 and len(markers[-1].markers) == 1


def test_missing_tf_clears_then_recovers(system):
    probe, statuses, clouds, filtered, markers, _, _, wait = system
    good = example(probe)
    wait(lambda: bool(statuses and statuses[-1]["clusters"] == 2), good)
    missing = example(probe)
    missing.header.frame_id = "missing_frame"
    wait(lambda: statuses[-1]["state"] == "waiting_for_tf", missing)
    wait(lambda: clouds[-1].width == 0 and len(markers[-1].markers) == 1, missing)
    wait(lambda: statuses[-1]["state"] == "ok" and statuses[-1]["clusters"] == 2, good)
