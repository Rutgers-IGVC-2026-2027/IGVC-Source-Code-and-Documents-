"""Verify measured trace comparison and frame-preserving timestamp export."""

import csv
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest
from benchmark_report import cmu_exit_faults, repeatability, video_export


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


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is an optional report dependency")
def test_native_video_keeps_frames_and_simulation_timing(tmp_path):
    source = tmp_path / "native.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(4):
        writer.write(np.full((48, 64, 3), 40 * i, np.uint8))
    writer.release()
    stamps = tmp_path / "stamps.csv"
    with stamps.open("w") as f:
        w = csv.writer(f)
        w.writerow(["simulation_stamp_s"])
        w.writerows([[x] for x in [5, 5.033, 5.1, 5.2]])
    target = tmp_path / "export.mp4"
    result = video_export(source, stamps, target, tmp_path / "frames")
    assert result["frames"] == 4
    assert result["simulation_span_s"] == pytest.approx(0.2)
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(target),
            ],
            text=True,
        )
    )
    times = [float(r["best_effort_timestamp_time"]) for r in probe["frames"]]
    assert times == pytest.approx([0, 0.033, 0.1, 0.2], abs=0.001)


def test_native_child_fault_is_not_hidden_by_launch_parent_exit_zero():
    text = "[ERROR] [localPlanner-2]: process has died [pid 1, exit code -11]\n"
    text += "[WARNING] [launch]: user interrupted with ctrl-c (SIGINT)\n"
    text += "[ERROR] [terrainAnalysis-1]: process has died [pid 2, exit code -6]\n"
    assert cmu_exit_faults(text) == [
        dict(node="localPlanner", code=-11, after_stop=False),
        dict(node="terrainAnalysis", code=-6, after_stop=True),
    ]
