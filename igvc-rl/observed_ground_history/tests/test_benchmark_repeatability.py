"""Regression tests for the offline trajectory repeatability report."""

import numpy as np
import pytest
from benchmark_report import repeatability


def test_repeatability_uses_world_coordinates_and_common_time():
    a = np.array([[10, 0, 0, 0, 0], [11, 1, 0, 0, 0], [12, 2, 0, 0, 0]], float)
    b = a.copy()
    b[:, 0] += 20
    b[:, 2] += 3
    result = repeatability([a, b])
    assert result["common_duration_s"] == 2
    assert result["xy_pairwise_rms_m"] == [3.0]
    assert result["xy_pairwise_max_m"] == [3.0]
    assert repeatability([a, a])["xy_pairwise_max_m"] == [0.0]


def test_repeatability_includes_the_last_common_instant():
    short = np.array([[0.0, 0, 0, 0, 0], [0.05, 0, 2, 0, 0]], float)
    long = np.array([[0.0, 0, 0, 0, 0], [0.10, 0, 0, 0, 0]], float)
    result = repeatability([short, long])
    assert result["common_duration_s"] == pytest.approx(0.05)
    assert result["xy_pairwise_max_m"] == [2.0]
    assert result["xy_pairwise_rms_m"] == pytest.approx([np.sqrt(2)])


@pytest.mark.parametrize("stamps", [[0, 0, 0], [0, 2, 1], [0, 1, np.nan]])
def test_repeatability_rejects_invalid_timestamps(stamps):
    bad = np.column_stack([stamps, np.zeros((3, 4))])
    good = np.column_stack([[0, 1, 2], np.zeros((3, 4))])
    assert repeatability([bad, good]) == {
        "valid": False,
        "reason": "trace timestamps must be finite and strictly increasing",
    }


def test_repeatability_rejects_nonfinite_positions():
    bad = np.array([[0, 0, 0, 0, 0], [1, np.nan, 0, 0, 0]], float)
    good = np.nan_to_num(bad)
    assert repeatability([bad, good]) == {
        "valid": False,
        "reason": "trace positions must be finite",
    }
