"""Binary PointCloud2 regressions; ROS message helpers are optional dependencies."""

import numpy as np
import pytest

pytest.importorskip("sensor_msgs_py")
pytest.importorskip("tf2_ros")

from sensor_msgs.msg import PointCloud2, PointField

from igvc_rl.ros.verify_lidar import summarize_cloud


def make_cloud(bigendian=False, padding=0):
    dtype = np.dtype([(name, ">f4" if bigendian else "<f4") for name in ("x", "y", "z")])
    row_step = 3 * dtype.itemsize + padding
    data = bytearray(row_step * 2)
    points = np.ndarray((2, 3), dtype=dtype, buffer=data, strides=(row_step, dtype.itemsize))
    points["x"] = 1
    points["y"] = [0, 1, 2]
    points["z"] = [[-0.6, -0.6, np.inf], [0.4, 0.4, np.nan]]
    cloud = PointCloud2(
        height=2,
        width=3,
        fields=[
            PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
            for name, offset in (("x", 0), ("y", 4), ("z", 8))
        ],
        is_bigendian=bigendian,
        point_step=dtype.itemsize,
        row_step=row_step,
        data=bytes(data),
        is_dense=False,
    )
    return cloud


@pytest.mark.parametrize("bigendian,padding", [(False, 0), (True, 0), (False, 8)])
def test_summarize_organized_cloud(bigendian, padding):
    summary = summarize_cloud(make_cloud(bigendian, padding))
    assert summary["finite_points"] == 4
    assert summary["finite_vertical_rows"] == 2
    assert summary["vertical_extent_m"] == pytest.approx(1)
    np.testing.assert_allclose(summary["xyz_min_m"], [1, 0, -0.6])
    np.testing.assert_allclose(summary["xyz_max_m"], [1, 1, 0.4])


def test_reject_planar_cloud():
    cloud = make_cloud()
    cloud.height = 1
    with pytest.raises(ValueError, match="multiple vertical rows"):
        summarize_cloud(cloud)


def test_reject_short_row():
    cloud = make_cloud()
    cloud.row_step = 1
    with pytest.raises(ValueError, match="row_step"):
        summarize_cloud(cloud)


def test_require_xyz_fields():
    cloud = make_cloud()
    cloud.fields = cloud.fields[:2]
    with pytest.raises(ValueError, match="Missing scalar z"):
        summarize_cloud(cloud)


def test_flat_ground_is_a_valid_3d_scan():
    cloud = make_cloud()
    points = np.frombuffer(bytes(cloud.data), dtype=np.float32).copy().reshape(2, 3, 3)
    points[:, :, 2] = -0.6
    cloud.data = points.tobytes()
    summary = summarize_cloud(cloud)
    assert summary["finite_vertical_rows"] == 2
    assert summary["vertical_extent_m"] == 0
