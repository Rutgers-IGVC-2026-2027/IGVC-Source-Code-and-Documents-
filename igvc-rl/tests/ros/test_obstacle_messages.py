"""ROS cloud layout and RViz marker contracts; no DDS sockets required."""

# ruff: noqa: E402
import numpy as np
import pytest

pytest.importorskip("sensor_msgs_py")
pytest.importorskip("visualization_msgs")

from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

from tests.support.obstacle_messages import cloud_xyz, detection_messages, transform_xyz


@pytest.mark.parametrize("bigendian,padding", [(False, 0), (True, 0), (False, 8)])
def test_decode_strided_cloud_without_mutation(bigendian, padding):
    dtype = np.dtype([(name, ">f4" if bigendian else "<f4") for name in ("x", "y", "z")])
    data = bytearray(2 * (36 + padding))
    array = np.ndarray((2, 3), dtype=dtype, buffer=data, strides=(36 + padding, 12))
    array["x"], array["y"], array["z"] = 2, 3, [[0, 1, 2], [3, 4, 5]]
    cloud = PointCloud2(
        width=3, height=2, point_step=12, row_step=36 + padding, is_bigendian=bigendian,
        fields=[PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                for i, name in enumerate(("x", "y", "z"))],
        data=bytes(data),
    )
    before = bytes(cloud.data)
    result = cloud_xyz(cloud)
    np.testing.assert_allclose(result, [[2, 3, i] for i in range(6)])
    assert bytes(cloud.data) == before


def test_transform_includes_mount_translation_and_rotation():
    transform = TransformStamped()
    transform.transform.translation.z = 0.3
    transform.transform.rotation.z = np.sin(np.pi / 4)
    transform.transform.rotation.w = np.cos(np.pi / 4)
    np.testing.assert_allclose(
        transform_xyz(np.array([[1, 0, -0.6]]), transform), [[0, 1, -0.3]], atol=1e-12
    )


def test_colors_boxes_labels_and_clear_on_empty():
    header = Header(frame_id="base_link")
    header.stamp.sec = 123
    points = np.array([[2, 0, 0], [2, 0.1, 0.5], [4, 0, 1], [6, 0, 0]])
    labels = np.array([0, 0, 1, -1])
    cloud, markers = detection_messages(header, points, labels)
    np.testing.assert_allclose(cloud_xyz(cloud), points[:3])
    assert cloud.header == header
    assert [f.name for f in cloud.fields] == ["x", "y", "z", "rgb", "label"]
    packed = np.frombuffer(bytes(cloud.data), dtype="<u4").reshape(-1, 5)
    assert packed[0, 3] == packed[1, 3] != packed[2, 3]
    assert list(packed[:, 4]) == [0, 0, 1]
    assert markers.markers[0].action == Marker.DELETEALL
    boxes = [m for m in markers.markers if m.ns == "obstacle_boxes"]
    assert len(boxes) == 2 and all(len(m.points) == 24 for m in boxes)
    assert all(m.header == header and m.color.a == 1.0 for m in boxes)
    text = [m.text for m in markers.markers if m.type == Marker.TEXT_VIEW_FACING]
    assert text == ["Obstacle 1 (2 pts)", "Obstacle 2 (1 pts)"]
    empty, clear = detection_messages(header, np.empty((0, 3)), np.empty(0, dtype=np.int32))
    assert empty.width == 0
    assert len(clear.markers) == 1 and clear.markers[0].action == Marker.DELETEALL
