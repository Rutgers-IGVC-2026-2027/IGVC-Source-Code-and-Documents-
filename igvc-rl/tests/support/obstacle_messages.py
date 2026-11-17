"""Test-only reference conversions for native cloud and marker parity checks."""

from itertools import product

import numpy as np
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud, dtype_from_fields
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


PALETTE = (
    (255, 64, 64), (255, 220, 40), (30, 220, 255),
    (255, 80, 220), (100, 255, 80), (255, 150, 40),
)
CLUSTER_FIELDS = [
    PointField(name=name, offset=offset, datatype=datatype, count=1)
    for name, offset, datatype in (
        ("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32),
        ("z", 8, PointField.FLOAT32), ("rgb", 12, PointField.UINT32),
        ("label", 16, PointField.UINT32),
    )
]


def cloud_xyz(cloud):
    """Read strided organized/unorganized XYZ without changing the input bytes."""
    if cloud.point_step < 1 or cloud.row_step < cloud.width * cloud.point_step:
        raise ValueError("Invalid point-cloud strides")
    if len(cloud.data) != cloud.height * cloud.row_step:
        raise ValueError("Point-cloud byte length does not match its dimensions")
    dtype = dtype_from_fields(cloud.fields, point_step=cloud.point_step).newbyteorder(
        ">" if cloud.is_bigendian else "<"
    )
    if not all(name in dtype.names for name in ("x", "y", "z")):
        raise ValueError("Point cloud must contain x, y and z fields")
    points = np.ndarray(
        (cloud.height, cloud.width), dtype=dtype, buffer=cloud.data,
        strides=(cloud.row_step, cloud.point_step),
    )
    return np.stack([points[name].reshape(-1) for name in ("x", "y", "z")], axis=1)


def transform_xyz(points, transform):
    q = transform.transform.rotation
    t = transform.transform.translation
    return Rotation.from_quat([q.x, q.y, q.z, q.w]).apply(points) + [t.x, t.y, t.z]


def detection_messages(header, points, labels):
    """Colored XYZ/label cloud plus boxes and labels; DELETEALL clears old IDs."""
    clustered = labels >= 0
    xyz = points[clustered]
    ids = labels[clustered]
    dtype = dtype_from_fields(CLUSTER_FIELDS, point_step=20)
    packed = np.empty(len(xyz), dtype=dtype)
    for axis, name in enumerate(("x", "y", "z")):
        packed[name] = xyz[:, axis]
    colors = np.asarray(PALETTE, dtype=np.uint32)[ids % len(PALETTE)]
    packed["rgb"] = (colors[:, 0] << 16) | (colors[:, 1] << 8) | colors[:, 2]
    packed["label"] = ids
    cloud = create_cloud(header, CLUSTER_FIELDS, packed)
    markers = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    for label in np.unique(ids):
        cluster = points[labels == label]
        low, high = cluster.min(axis=0), cluster.max(axis=0)
        rgb = PALETTE[int(label) % len(PALETTE)]
        color = ColorRGBA(r=rgb[0] / 255.0, g=rgb[1] / 255.0, b=rgb[2] / 255.0, a=1.0)
        box = Marker(
            header=header, ns="obstacle_boxes", id=int(label),
            type=Marker.LINE_LIST, action=Marker.ADD,
            color=color, lifetime=Duration(sec=1),
        )
        box.pose.orientation.w = 1.0
        box.scale.x = 0.035
        # Pad degenerate surfaces so even thin obstacles have visible outlines.
        low, high = low - 0.025, high + 0.025
        corners = list(product(*zip(low, high)))
        for i, start in enumerate(corners):
            for axis in range(3):
                j = i ^ (1 << axis)
                if i < j:
                    box.points.extend(
                        [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                         for p in (start, corners[j])]
                    )
        text = Marker(
            header=header, ns="obstacle_labels", id=int(label),
            type=Marker.TEXT_VIEW_FACING, action=Marker.ADD,
            color=ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0), lifetime=Duration(sec=1),
        )
        text.pose.orientation.w = 1.0
        center = (low + high) / 2
        text.pose.position = Point(x=float(center[0]), y=float(center[1]), z=float(high[2] + 0.2))
        text.scale.z = 0.2
        text.text = f"Obstacle {int(label) + 1} ({len(cluster)} pts)"
        markers.markers.extend([box, text])
    return cloud, markers
