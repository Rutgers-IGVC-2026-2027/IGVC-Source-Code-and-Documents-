"""CMU's Path coordinates belong to the vehicle pose at Path.header.stamp.

Select that observed odometry sample before calling this helper. Do not use a
later pose, simulator truth, or interpret `vehicle` as a world frame. CMU uses
yaw-only planning; its path Pose orientations are not meaningful headings.
"""
import math


def vehicle_path_to_odom(points, position, quaternion):
    """Transform XYZ points using matching observed body position and XY yaw.

    position is (x, y, z); quaternion is ROS (x, y, z, w). This mirrors native
    localPlanner's yaw-only coordinate model, with zero configured XY offsets.
    """
    qx, qy, qz, qw = quaternion
    norm = math.sqrt(sum(q * q for q in quaternion))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError('expected finite nonzero observed orientation')
    qx, qy, qz, qw = (q / norm for q in (qx, qy, qz, qw))
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy, oz = position
    return [(ox + c*x - s*y, oy + s*x + c*y, oz + z) for x, y, z in points]
