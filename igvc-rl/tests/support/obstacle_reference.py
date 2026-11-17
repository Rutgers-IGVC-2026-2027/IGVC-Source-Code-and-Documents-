"""Test-only Python/SciPy reference for the native obstacle pipeline."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class DetectorConfig:
    max_distance_m: float = 8.0
    min_distance_m: float = 0.6
    height_axis: str = "z"
    min_height_m: float = -0.2
    dbscan_eps_m: float = 0.35
    dbscan_min_samples: int = 5

    def __post_init__(self):
        values = (
            self.max_distance_m, self.min_distance_m, self.min_height_m, self.dbscan_eps_m
        )
        if not np.isfinite(values).all():
            raise ValueError("Filter distances and DBSCAN radius must be finite")
        if not 0 <= self.min_distance_m < self.max_distance_m:
            raise ValueError("Require 0 <= min_distance_m < max_distance_m")
        if self.height_axis not in ("x", "y", "z"):
            raise ValueError("height_axis must be x, y or z")
        if self.dbscan_eps_m <= 0:
            raise ValueError("dbscan_eps_m must be positive")
        if (
            isinstance(self.dbscan_min_samples, bool)
            or not isinstance(self.dbscan_min_samples, int)
            or self.dbscan_min_samples < 1
        ):
            raise ValueError("dbscan_min_samples must be a positive integer")


def filter_points(points, config):
    """Input is XYZ in a robot-centered frame; apply range before height."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected an N x 3 XYZ array")
    points = points[np.isfinite(points).all(axis=1)]
    distance_sq = np.einsum("ij,ij->i", points, points)
    points = points[
        (distance_sq <= config.max_distance_m**2)
        & (distance_sq >= config.min_distance_m**2)
    ]
    height = points[:, ("x", "y", "z").index(config.height_axis)]
    return points[height >= config.min_height_m]


def dbscan(points, eps, min_samples):
    """Label density-connected 3D clusters; noise is -1, border points do not expand.

    Neighborhoods are queried as needed instead of storing an N x N distance
    matrix or every neighborhood. min_samples includes the query point itself.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N x 3 XYZ points")
    if not np.isfinite(eps) or eps <= 0 or min_samples < 1:
        raise ValueError("Require positive eps and min_samples")
    labels = np.full(len(points), -1, dtype=np.int32)
    if not len(points):
        return labels
    tree = cKDTree(points)
    core = tree.query_ball_point(points, eps, return_length=True) >= min_samples
    cluster_id = 0
    for seed in np.flatnonzero(core):
        if labels[seed] != -1:
            continue
        labels[seed] = cluster_id
        pending = [seed]
        while pending:
            current = pending.pop()
            neighbors = np.asarray(tree.query_ball_point(points[current], eps), dtype=np.intp)
            unassigned = neighbors[labels[neighbors] == -1]
            labels[unassigned] = cluster_id
            pending.extend(unassigned[core[unassigned]])
        cluster_id += 1
    return labels


def detect_obstacles(points, config):
    filtered = filter_points(points, config)
    return filtered, dbscan(filtered, config.dbscan_eps_m, config.dbscan_min_samples)
