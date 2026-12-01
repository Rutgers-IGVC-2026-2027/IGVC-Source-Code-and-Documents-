"""Onboard-compatible rail observation from unordered ground paint or BGR.

The policy sees only visible projected paint, wheel speed, IMU yaw rate and its
own previous command. Course pose, station, centerline and rewards never enter.
"""
import math

import numpy as np

HEIGHT_M = 1.100000024
PITCH_DOWN = 0.09340555221
HFOV = 1.3714590218125724
STATIONS = np.asarray([1., 2., 3., 4., 5.], np.float32)
OBS_SIZE = 23


def encode_rail_points(points, wheel_mps, imu_yaw_rate, previous_action):
    """Five range bins; two unordered lateral paint clusters and visibility."""
    points = np.asarray(points, np.float32).reshape(-1, 2)
    lateral = np.zeros((2, len(STATIONS)), np.float32)
    visible = np.zeros_like(lateral)
    for j, station in enumerate(STATIONS):
        values = np.sort(points[np.abs(points[:, 0] - station) < .34, 1])
        if not len(values):
            continue
        # Dense rail points become one cluster; a gap separates two rails.
        breaks = np.flatnonzero(np.diff(values) > .48) + 1
        groups = [g for g in np.split(values, breaks) if len(g)]
        groups.sort(key=len, reverse=True)
        if len(groups) >= 2:
            candidates = [float(np.median(g)) for g in groups[:4]]
            pairs = [(a, b) for a in candidates for b in candidates if a > b and 1.7 < a - b < 5.2]
            if pairs:
                upper, lower = min(pairs, key=lambda pair: abs(pair[0] - pair[1] - 3.4))
                lateral[:, j] = [upper, lower]
                visible[:, j] = 1.
                continue
        one = float(np.median(groups[0]))
        slot = 0 if one >= 0 else 1
        lateral[slot, j] = one
        visible[slot, j] = 1.
    lateral = np.clip(lateral / 4., -1., 1.)
    extras = np.asarray([np.clip(wheel_mps / 1.5, -1., 1.),
                         np.clip(imu_yaw_rate / 1.5, -1., 1.),
                         np.clip(previous_action, -1., 1.)], np.float32)
    result = np.concatenate((lateral.ravel(), visible.ravel(), extras))
    assert result.shape == (OBS_SIZE,) and np.isfinite(result).all()
    return result


def ground_paint_from_bgr(bgr, pitch=0.):
    """Project neutral white camera pixels into the calibrated ground plane."""
    import cv2
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('expected H×W BGR frame')
    height, width = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 170), (179, 65, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    v, u = np.where(mask > 0)
    focal = (width / 2) / math.tan(HFOV / 2)
    du = (u.astype(np.float32) - (width - 1) / 2) / focal
    dv = (v.astype(np.float32) - (height - 1) / 2) / focal
    down = PITCH_DOWN + float(np.clip(pitch, -.18, .18))
    vertical = math.sin(down) + math.cos(down) * dv
    forward = math.cos(down) - math.sin(down) * dv
    good = vertical > .025
    x = HEIGHT_M * forward[good] / vertical[good]
    y = -HEIGHT_M * du[good] / vertical[good]
    good = (x > .5) & (x < 7.) & (np.abs(y) < 6.)
    return np.column_stack((x[good], y[good])).astype(np.float32)


def observe_bgr(bgr, wheel_mps, imu_yaw_rate, previous_action, pitch=0.):
    return encode_rail_points(ground_paint_from_bgr(bgr, pitch),
                              wheel_mps, imu_yaw_rate, previous_action)


def gate_missing_paint(observation, proposed_steering):
    """Declare missing visual support; a caller must also stop propulsion."""
    observation = np.asarray(observation)
    supported = bool(np.any(observation[10:20] > .5))
    return (float(np.clip(proposed_steering, -1., 1.)) if supported else 0., supported)
