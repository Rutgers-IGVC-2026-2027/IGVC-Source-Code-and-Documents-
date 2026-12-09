"""Associate neutral-white image features with measured 3D LiDAR returns."""

import cv2
import numpy as np


def white_line_mask(rgb, *, min_value=170, max_saturation=65, min_pixels=30,
                    min_elongation=3.0, pixel_radius=2):
    """Keep elongated white components; tolerate a small calibration/pixel error.

    These are paint candidates, not a learned semantic boundary classifier.
    Elongation is the ratio of the component's principal spatial variances.
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H x W uint8 RGB image")
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 0, min_value), (179, max_saturation, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    selected = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < min_pixels:
            continue
        x, y, w, h = stats[label, :4]
        vv, uu = np.nonzero(labels[y:y + h, x:x + w] == label)
        covariance = np.cov(np.column_stack((uu, vv)), rowvar=False)
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[-1] / max(eigenvalues[0], 0.25) >= min_elongation:
            selected[y:y + h, x:x + w][labels[y:y + h, x:x + w] == label] = 255
    if pixel_radius:
        size = 2 * pixel_radius + 1
        selected = cv2.dilate(selected, np.ones((size, size), dtype=np.uint8))
    return selected.astype(bool)


def white_lidar_points(points_world, mask, camera_matrix, camera_origin, camera_rotation,
                       *, distortion=(), occlusion_tolerance=0.12):
    """Return actual world points whose visible camera projection hits the mask.

    camera_rotation maps optical coordinates (right, down, forward) to world.
    Both sensor poses must correspond to their respective acquisition times.
    A per-pixel depth buffer prevents selecting returns hidden behind a nearer hit.
    """
    points = np.asarray(points_world, dtype=float).reshape(-1, 3)
    k = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    rotation = np.asarray(camera_rotation, dtype=float).reshape(3, 3)
    origin = np.asarray(camera_origin, dtype=float).reshape(3)
    if (not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.isfinite(origin).all() or not np.isfinite(rotation).all()):
        raise ValueError("Invalid camera calibration or transform")
    camera = (points - origin) @ rotation
    good = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0.05)
    points, camera = points[good], camera[good]
    if not len(points):
        return np.empty((0, 3), dtype=np.float32)
    d = np.asarray(distortion, dtype=float)
    if d.size and (d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all()):
        raise ValueError("Unsupported or nonfinite camera distortion coefficients")
    if d.size and np.any(d):
        pixels, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), k, d)
        pixels = pixels.reshape(-1, 2)
    else:
        projected = camera @ k.T
        pixels = projected[:, :2] / projected[:, 2:3]
    height, width = mask.shape
    inside = (np.isfinite(pixels).all(axis=1)
              & (pixels[:, 0] >= 0) & (pixels[:, 0] < width - 0.5)
              & (pixels[:, 1] >= 0) & (pixels[:, 1] < height - 0.5))
    points, camera, pixels = points[inside], camera[inside], pixels[inside]
    uv = np.rint(pixels).astype(int)
    indices = uv[:, 1] * width + uv[:, 0]
    depth = np.full(height * width, np.inf)
    np.minimum.at(depth, indices, camera[:, 2])
    selected = mask[uv[:, 1], uv[:, 0]] & (
        camera[:, 2] <= depth[indices] + occlusion_tolerance
    )
    return points[selected].astype(np.float32)
