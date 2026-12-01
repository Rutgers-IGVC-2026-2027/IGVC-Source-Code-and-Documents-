"""Portable contract checks; native compile/runtime evidence is separate."""
import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / 'experiment' / 'cmu_benchmark'
spec = importlib.util.spec_from_file_location('cmu_frames', ROOT / 'frames.py')
frames = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frames)


def test_vehicle_path_uses_rotated_observed_pose():
    result = frames.vehicle_path_to_odom([(0, 0, 0), (2, 0, .1), (1, 1, 0)],
                                        (2, -1, .35), (0, 0, math.sqrt(.5), math.sqrt(.5)))
    assert result[0] == pytest.approx((2, -1, .35))
    assert result[1] == pytest.approx((2, 1, .45))
    assert result[2] == pytest.approx((1, 0, .35))


def test_vehicle_frame_round_trip():
    yaw = -.8
    points = [(0, 0, 0), (1.7, -.5, .2)]
    transformed = frames.vehicle_path_to_odom(points, (4, 3, .4),
                                            (0, 0, math.sin(yaw/2), math.cos(yaw/2)))
    c, s = math.cos(yaw), math.sin(yaw)
    recovered = [(c*(x-4)+s*(y-3), -s*(x-4)+c*(y-3), z-.4) for x,y,z in transformed]
    for actual, expected in zip(recovered, points):
        assert actual == pytest.approx(expected)


def test_invalid_orientation_rejected():
    with pytest.raises(ValueError):
        frames.vehicle_path_to_odom([], (0, 0, 0), (0, 0, 0, 0))
