"""Exact, read-only spatial index for offline course-judge centerline queries.

Use `nearest = make_nearest(truth['centerline'])`, then `nearest(x, y)` as a
standalone replacement for `course.nearest_route(path, x, y)`. This module has
no Gazebo or SciPy dependency and never changes the navigator's inputs.
"""
from __future__ import annotations

import math


class _Node:
    __slots__ = ('min_x', 'max_x', 'min_y', 'max_y', 'max_half', 'min_index',
                 'indices', 'left', 'right')

    def __init__(self, indices, segments, leaf_size):
        self.min_x = min(segments[i][8] for i in indices)
        self.max_x = max(segments[i][8] for i in indices)
        self.min_y = min(segments[i][9] for i in indices)
        self.max_y = max(segments[i][9] for i in indices)
        self.max_half = max(segments[i][10] for i in indices)
        self.min_index = min(indices)
        if len(indices) <= leaf_size:
            self.indices = sorted(indices)
            self.left = self.right = None
        else:
            axis = 8 if self.max_x-self.min_x >= self.max_y-self.min_y else 9
            ordered = sorted(indices, key=lambda i: (segments[i][axis], i))
            middle = len(ordered)//2
            self.indices = None
            self.left = _Node(ordered[:middle], segments, leaf_size)
            self.right = _Node(ordered[middle:], segments, leaf_size)

    def lower_bound(self, x, y):
        dx = max(self.min_x-x, 0.0, x-self.max_x)
        dy = max(self.min_y-y, 0.0, y-self.max_y)
        return max(0.0, math.hypot(dx, dy)-self.max_half)


def make_nearest(path, *, leaf_size=12):
    """Return an exact nearest-polyline projector with conservative pruning.

    Each midpoint-tree node stores a bounding rectangle for its segment
    midpoints and the longest half-segment. By the triangle inequality, a
    query's distance to any segment in that node is at least its distance to
    the midpoint rectangle minus that half-length. Pruning only when this
    lower bound is *strictly* above the best distance, with floating slack,
    preserves the original first-segment-wins tie rule.
    """
    if leaf_size < 1:
        raise ValueError('leaf_size must be positive')
    if len(path) < 2:
        raise ValueError('path must have at least two points')
    segments = []
    for a, b in zip(path, path[1:]):
        dx, dy = b[1]-a[1], b[2]-a[2]
        length_squared = dx*dx+dy*dy
        if length_squared == 0:
            raise ValueError('path cannot contain zero-length segments')
        length = math.hypot(dx, dy)
        segments.append((a[1], a[2], dx, dy, length_squared,
                         a[0], b[0]-a[0], length,
                         (a[1]+b[1])/2, (a[2]+b[2])/2, length/2))
    root = _Node(list(range(len(segments))), segments, leaf_size)

    def nearest(x, y):
        best_distance = float('inf')
        best_index = len(segments)
        best_station = 0.0
        best_signed = 0.0

        def visit(node):
            nonlocal best_distance, best_index, best_station, best_signed
            if node.lower_bound(x, y) > best_distance + 1e-9:
                return
            if node.indices is not None:
                for i in node.indices:
                    ax, ay, dx, dy, length_squared, start_s, ds, length, _, _, _ = segments[i]
                    u = max(0.0, min(1.0, ((x-ax)*dx + (y-ay)*dy)/length_squared))
                    ex, ey = x-(ax+u*dx), y-(ay+u*dy)
                    distance = math.hypot(ex, ey)
                    if distance < best_distance or (distance == best_distance and i < best_index):
                        best_distance = distance
                        best_index = i
                        best_station = start_s+u*ds
                        best_signed = (dx*ey-dy*ex)/length
                return
            left, right = node.left, node.right
            left_bound, right_bound = left.lower_bound(x, y), right.lower_bound(x, y)
            if right_bound < left_bound:
                left, right = right, left
            visit(left)
            visit(right)

        visit(root)
        return best_distance, best_station, best_signed

    return nearest
