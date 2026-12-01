import numpy as np
from shapely.geometry import MultiPoint, Point

from igvc_rl.robot.footprint import swept_footprint, world_corners

CORNERS = np.array([[0.45, 0.37], [0.45, -0.37], [-0.45, -0.37], [-0.45, 0.37]])


def test_sweep_catches_obstacle_between_clear_endpoints():
    a, b = [-1.0, 0, 0], [1.0, 0, 0]
    obstacle = Point(0, 0).buffer(0.01)
    assert not swept_footprint(CORNERS, a).intersects(obstacle)
    assert not swept_footprint(CORNERS, b).intersects(obstacle)
    assert swept_footprint(CORNERS, b, a).intersects(obstacle)


def test_rotation_padding_covers_corner_arcs_beyond_endpoint_hull():
    a, b = np.array([0.0, 0, 0]), np.array([0.0, 0, np.pi / 2])
    hull = MultiPoint(np.vstack([world_corners(CORNERS, a), world_corners(CORNERS, b)])).convex_hull
    middle = world_corners(CORNERS, np.array([0, 0, np.pi / 4]))
    assert not hull.covers(MultiPoint(middle))
    sweep = swept_footprint(CORNERS, b, a)
    for yaw in np.linspace(0, np.pi / 2, 101):
        assert sweep.covers(MultiPoint(world_corners(CORNERS, np.array([0, 0, yaw]))))


def test_yaw_wrap_uses_short_arc():
    a, b = np.array([0.0, 0, np.pi - 0.01]), np.array([0.0, 0, -np.pi + 0.01])
    assert swept_footprint(CORNERS, b, a).area < 0.7
