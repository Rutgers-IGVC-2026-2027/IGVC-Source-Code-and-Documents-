"""Exercise camera export reruns through FFmpeg without needing ROS."""

import csv
import shutil
import subprocess

import pytest
from benchmark_report import video_export

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are optional report dependencies",
)


def _source(path, frame_count):
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi",
            "-i", "color=size=64x48:rate=30", "-frames:v", str(frame_count),
            "-c:v", "mpeg4", str(path),
        ],
        check=True,
    )


def _stamps(path, offsets):
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["simulation_stamp_s"])
        w.writerows([[5.0 + offset] for offset in offsets])


def test_video_export_reruns_with_fewer_frames(tmp_path):
    source = tmp_path / "native.mp4"
    stamps = tmp_path / "stamps.csv"
    target = tmp_path / "export.mp4"
    scratch = tmp_path / "frames"
    scratch.mkdir()
    note = scratch / "keep.txt"
    note.write_text("unrelated output")

    _source(source, 4)
    _stamps(stamps, [0, 0.033, 0.1, 0.2])
    assert video_export(source, stamps, target, scratch)["frames"] == 4

    _source(source, 2)
    _stamps(stamps, [0, 0.1])
    result = video_export(source, stamps, target, scratch)
    assert result["frames"] == 2
    assert result["simulation_span_s"] == pytest.approx(0.1)
    assert result["maximum_timestamp_error_s"] <= 0.001001
    assert note.read_text() == "unrelated output"
    assert not list(scratch.glob("video-export-*"))


def test_video_export_cannot_fill_missing_frames_from_last_run(tmp_path):
    source = tmp_path / "native.mp4"
    stamps = tmp_path / "stamps.csv"
    target = tmp_path / "export.mp4"
    scratch = tmp_path / "frames"

    _source(source, 4)
    _stamps(stamps, [0, 0.033, 0.1, 0.2])
    assert video_export(source, stamps, target, scratch)["frames"] == 4

    _source(source, 2)
    with pytest.raises(ValueError, match="native frames 2 != stamps 4"):
        video_export(source, stamps, target, scratch)
    assert not list(scratch.glob("video-export-*"))
