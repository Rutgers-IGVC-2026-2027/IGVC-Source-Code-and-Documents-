"""Shared conservative footprint sweep for short planar integration steps."""

import numpy as np
from shapely.geometry import MultiPoint, Polygon

from igvc_rl.contracts import wrap_angle


def world_corners(corners, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return corners @ np.array([[c, s], [-s, c]]) + pose[:2]


def swept_footprint(corners, pose, previous_pose=None):
    current = world_corners(corners, pose)
    if previous_pose is None:
        return Polygon(current)
    # Endpoint hull covers translation. Padding covers corner rotation and the
    # short constant-curvature center arc; this is conservative, not exact CCD.
    angle = abs(wrap_angle(pose[2] - previous_pose[2]))
    radius = float(np.max(np.linalg.norm(corners, axis=1)))
    distance = np.linalg.norm(np.subtract(pose[:2], previous_pose[:2]))
    padding = radius * (1 - np.cos(angle / 2)) + distance * np.tan(angle / 4) / 2
    return MultiPoint(
        np.vstack([current, world_corners(corners, previous_pose)])
    ).convex_hull.buffer(padding + 1e-7)
