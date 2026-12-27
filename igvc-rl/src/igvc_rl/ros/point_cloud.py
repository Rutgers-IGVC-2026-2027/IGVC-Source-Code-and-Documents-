"""Minimal PointCloud2 XYZ decoder shared by ROS perception nodes."""

import numpy as np


def decode_xyz(m, max_points=100000, max_bytes=8000000):
    """Decode a ROS PointCloud2 message into an (N, 3) float32 XYZ array."""
    n = int(m.width) * int(m.height)
    if (
        n > max_points
        or len(m.data) > max_bytes
        or m.point_step <= 0
        or m.row_step < m.width * m.point_step
        or len(m.data) < m.row_step * m.height
    ):
        raise ValueError("Invalid/bounded point-cloud layout")
    if n == 0:
        return np.empty((0, 3), np.float32)
    names = []
    formats = []
    offsets = []
    for name in ("x", "y", "z"):
        fs = [f for f in m.fields if f.name == name]
        if len(fs) != 1:
            raise ValueError("Missing/duplicate XYZ field")
        f = fs[0]
        size = {7: 4, 8: 8}.get(f.datatype)
        if size is None or f.count != 1 or f.offset + size > m.point_step:
            raise ValueError("Invalid XYZ type/offset")
        names.append(name)
        formats.append((">" if m.is_bigendian else "<") + ("f4" if size == 4 else "f8"))
        offsets.append(f.offset)
    dtype = np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=m.point_step))
    a = np.ndarray((m.height, m.width), dtype=dtype, buffer=m.data, strides=(m.row_step, m.point_step))
    return np.column_stack([a[k].ravel() for k in names]).astype(np.float32)
