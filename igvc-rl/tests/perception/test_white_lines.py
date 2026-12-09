"""Measured-depth association, camera geometry and white feature regressions."""

# ruff: noqa: E402

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("cv2")

from igvc_rl.perception.white_lines import white_lidar_points, white_line_mask


def test_mask_keeps_diagonal_paint_rejects_colored_and_compact_features():
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    for row in range(10, 90):
        image[row, row:row + 3] = 230
    image[10:25, 95:110] = 255  # Compact white object.
    image[40:90, 5:8] = [255, 0, 0]  # Bright colored stripe.
    mask = white_line_mask(image, pixel_radius=0)
    assert mask[50, 51]
    assert not mask[15, 100]
    assert not mask[60, 6]
    assert mask.sum() == 80 * 3


def test_world_geometry_preserves_slopes_and_rejects_occlusion_and_out_of_view():
    k = np.array([[100, 0, 50], [0, 100, 40], [0, 0, 1]])
    mask = np.zeros((80, 100), dtype=bool)
    mask[40, 50] = mask[50, 60] = True
    # A near and far return project to the same white pixel: retain only the near one.
    camera = np.array([[0, 0, 2], [0, 0, 5], [.4, .4, 4],
                       [-10, 0, 1], [0, 0, -1], [np.nan, 0, 1], [.2, 0, 2]])
    rotation = Rotation.from_euler("xyz", [.2, -.3, 1.1]).as_matrix()
    origin = np.array([5, -2, 1.3])
    world = camera @ rotation.T + origin
    selected = white_lidar_points(world, mask, k, origin, rotation)
    np.testing.assert_allclose(selected, world[[0, 2]], atol=1e-6)
    assert selected[0, 2] != selected[1, 2]  # No flattening onto z=0.


def test_empty_points_and_invalid_intrinsics():
    k = np.eye(3)
    mask = np.zeros((10, 10), dtype=bool)
    assert white_lidar_points([], mask, k, np.zeros(3), np.eye(3)).shape == (0, 3)
    k[0, 0] = 0
    with pytest.raises(ValueError, match="calibration"):
        white_lidar_points([], mask, k, np.zeros(3), np.eye(3))


def test_raw_camera_distortion_changes_the_projected_pixel():
    mask = np.zeros((80, 150), dtype=bool)
    mask[40, 103] = True
    points = np.array([[1., 0., 2.]])
    k = np.array([[100., 0., 50.], [0., 100., 40.], [0., 0., 1.]])
    assert not len(white_lidar_points(points, mask, k, np.zeros(3), np.eye(3)))
    result = white_lidar_points(points, mask, k, np.zeros(3), np.eye(3),
                                distortion=[.24, 0., 0., 0., 0.])
    np.testing.assert_array_equal(result, points)
    with pytest.raises(ValueError, match="distortion"):
        white_lidar_points(points, mask, k, np.zeros(3), np.eye(3), distortion=[np.nan] * 5)
