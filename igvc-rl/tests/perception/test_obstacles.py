"""Geometry and density regressions for the sensor-only obstacle pipeline."""

import numpy as np
import pytest

from tests.support.obstacle_reference import DetectorConfig, dbscan, detect_obstacles, filter_points


def test_distance_height_and_nonfinite_filters():
    points = np.array([
        [2, 0, -0.3],  # Ground in base_link.
        [2, 0, -0.2],  # Inclusive minimum height.
        [8, 0, 0],     # Inclusive maximum range.
        [0, 0, 8.1],   # Height contributes to range, too.
        [8.01, 0, 0],
        [0.1, 0, 0],   # Self return.
        [np.nan, 0, 0],
        [np.inf, 0, 0],
    ])
    result = filter_points(points, DetectorConfig())
    np.testing.assert_allclose(result, [[2, 0, -0.2], [8, 0, 0]])


def test_y_up_height_filter_is_explicitly_supported():
    points = np.array([[2, -0.3, 1], [2, 0.1, -1]])
    result = filter_points(points, DetectorConfig(height_axis="y", min_height_m=0.0))
    np.testing.assert_array_equal(result, [[2, 0.1, -1]])


def test_two_clusters_noise_and_ground_rejection():
    a = np.array([[2, 0, 0], [2.1, 0, 0], [2, 0.1, 0], [2, 0, 0.1], [2.1, 0.1, 0]])
    b = a + [2, 1, 0]
    points = np.vstack([a, b, [6, 0, 0], [2, 0, -0.3], [20, 0, 0]])
    filtered, labels = detect_obstacles(points, DetectorConfig())
    assert len(filtered) == 11
    np.testing.assert_array_equal(labels, [0] * 5 + [1] * 5 + [-1])


def test_density_connectivity_and_border_points_do_not_merge_clusters():
    # The middle point sees one member from each dense group plus itself.
    # It is a border point, not a core point, so the groups must stay separate.
    points = np.array([
        [-1, 0, 0], [-1.1, 0, 0], [-1.2, 0, 0], [-1.3, 0, 0],
        [0, 0, 0],
        [1, 0, 0], [1.1, 0, 0], [1.2, 0, 0], [1.3, 0, 0],
    ])
    labels = dbscan(points, eps=1.01, min_samples=4)
    assert labels[0] == labels[3] == labels[4]
    assert labels[5] == labels[8] != labels[0]


def test_connected_core_chain_and_true_3d_distance():
    chain = np.column_stack([np.arange(8) * 0.2, np.zeros((8, 2))])
    np.testing.assert_array_equal(dbscan(chain, eps=0.21, min_samples=2), np.zeros(8))
    points = np.vstack([chain, chain + [0, 0, 1]])
    labels = dbscan(points, eps=0.21, min_samples=2)
    assert len(np.unique(labels)) == 2


def test_empty_and_all_noise():
    points, labels = detect_obstacles(np.empty((0, 3)), DetectorConfig())
    assert points.shape == (0, 3) and labels.shape == (0,)
    np.testing.assert_array_equal(dbscan([[1, 1, 1], [3, 3, 3]], 0.1, 2), [-1, -1])


@pytest.mark.parametrize("kwargs", [
    {"max_distance_m": 0.5}, {"min_distance_m": -1}, {"dbscan_eps_m": 0},
    {"dbscan_min_samples": 0}, {"height_axis": "q"}, {"min_height_m": float("nan")},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        DetectorConfig(**kwargs)
