"""Read-only ROS 2 MCAP camera/cloud replay for onboard perception traces.

Run with Python in a sourced ROS 2 Jazzy environment.
No simulator, controller, course metadata, or ground-truth topic is opened.
The bag is read twice (clouds/TF, then camera) to keep memory bounded.

Example:
  python3 experiment/replay_onboard_bag.py \
    --bag onboard-bag --output perception-trace.jsonl
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path

import cv2
import numpy as np

try:
    from .perception import perceive
except ImportError:  # direct `python3 experiment/replay_onboard_bag.py`
    from perception import perceive


def _stamp_ns(header) -> int:
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def _reader(path: Path):
    import rosbag2_py

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    return reader


def _rotation(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if norm == 0:
        raise ValueError("zero static TF quaternion")
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


def _to_base(points: np.ndarray, frame: str, tf_by_child: dict, base: str) -> np.ndarray:
    current = frame.lstrip("/")
    target = base.lstrip("/")
    seen = set()
    while current != target:
        if current in seen or current not in tf_by_child:
            raise ValueError(f"No static TF chain from cloud frame {frame!r} to {base!r}; available children: {sorted(tf_by_child)}")
        seen.add(current)
        parent, translation, rotation = tf_by_child[current]
        points = points @ rotation.T + translation
        current = parent
    return points


def _cloud_scan(cloud, tf_by_child: dict, base_frame: str,
                beam_half_angle: float, n_azimuth: int) -> tuple[np.ndarray, str]:
    from sensor_msgs_py import point_cloud2

    raw = point_cloud2.read_points_numpy(cloud, field_names=("x", "y", "z"), skip_nans=True)
    points = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return np.full(n_azimuth, np.inf), cloud.header.frame_id
    # Select near-horizontal rays in the *sensor* frame. The static transform
    # is then applied before computing robot-frame azimuth/range.
    planar = np.hypot(points[:, 0], points[:, 1])
    near = (planar > .12) & (np.abs(np.arctan2(points[:, 2], planar)) <= beam_half_angle)
    points = _to_base(points[near], cloud.header.frame_id, tf_by_child, base_frame)
    ranges = np.hypot(points[:, 0], points[:, 1])
    angles = np.arctan2(points[:, 1], points[:, 0])
    valid = np.isfinite(ranges) & (ranges >= .12) & (ranges < 20.)
    bins = np.floor((angles[valid] + math.pi) * n_azimuth / (2 * math.pi)).astype(np.int64)
    bins = np.clip(bins, 0, n_azimuth - 1)
    scan = np.full(n_azimuth, np.inf)
    np.minimum.at(scan, bins, ranges[valid])
    return scan, cloud.header.frame_id


def _image_bgr(msg) -> np.ndarray:
    encoding = msg.encoding.lower()
    if encoding not in ("rgb8", "bgr8", "rgba8", "bgra8", "mono8"):
        raise ValueError(f"Unsupported camera encoding {msg.encoding!r}")
    channels = 1 if encoding == "mono8" else (4 if "a8" in encoding else 3)
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    image = raw[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    if encoding == "bgr8":
        return image
    if encoding == "rgb8":
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if encoding == "rgba8":
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    if encoding == "bgra8":
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def replay(bag: Path, output: Path, base_frame: str, beam_half_angle_deg: float,
           max_pair_ms: float, stride: int, max_frames: int) -> dict:
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    if not (bag / "metadata.yaml").is_file():
        raise FileNotFoundError(f"ROS 2 bag metadata missing at {bag}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite trace: {output}")
    if stride < 1 or max_frames < 0:
        raise ValueError("stride must be >=1 and max_frames >=0")
    topics = {"/tf_static", "/lidar/points", "/camera/image"}
    reader = _reader(bag)
    type_by_topic = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in topics}
    missing = topics - type_by_topic.keys()
    if missing:
        raise ValueError(f"Missing required bag topics: {sorted(missing)}")
    static_tf = {}
    clouds = []
    # Pass 1: only static transforms and bounded scan arrays; image bytes are
    # never deserialized into memory in this pass.
    while reader.has_next():
        topic, payload, bag_ns = reader.read_next()
        if topic not in ("/tf_static", "/lidar/points"):
            continue
        msg = deserialize_message(payload, type_by_topic[topic])
        if topic == "/tf_static":
            for t in msg.transforms:
                tr = t.transform.translation
                static_tf[t.child_frame_id.lstrip("/")] = (
                    t.header.frame_id.lstrip("/"),
                    np.array((tr.x, tr.y, tr.z), dtype=np.float64),
                    _rotation(t.transform.rotation))
        else:
            clouds.append((msg, bag_ns))
    scans = []
    for msg, bag_ns in clouds:
        scan, frame = _cloud_scan(msg, static_tf, base_frame,
                                  math.radians(beam_half_angle_deg), 640)
        scans.append((_stamp_ns(msg.header) or bag_ns, scan, frame))
    scans.sort(key=lambda item: item[0])
    cloud_times = [item[0] for item in scans]
    del clouds
    output.parent.mkdir(parents=True, exist_ok=True)
    reader = _reader(bag)
    seen = written = unmatched = 0
    with output.open("x", encoding="utf-8") as stream:
        while reader.has_next():
            topic, payload, bag_ns = reader.read_next()
            if topic != "/camera/image":
                continue
            msg = deserialize_message(payload, type_by_topic[topic])
            index = seen
            seen += 1
            if index % stride:
                continue
            if max_frames and written >= max_frames:
                break
            stamp = _stamp_ns(msg.header) or bag_ns
            insert = bisect.bisect_left(cloud_times, stamp)
            candidates = [i for i in (insert - 1, insert) if 0 <= i < len(scans)]
            chosen = min(candidates, key=lambda i: abs(cloud_times[i] - stamp)) if candidates else None
            delta_ms = abs(cloud_times[chosen] - stamp) / 1e6 if chosen is not None else None
            if chosen is None or delta_ms > max_pair_ms:
                unmatched += 1
                continue
            bgr = _image_bgr(msg)
            result = perceive(bgr, scans[chosen][1], -math.pi, 2 * math.pi / 640)
            record = dict(frame_index=index, camera_stamp_ns=stamp,
                          cloud_stamp_ns=cloud_times[chosen], delta_ms=round(delta_ms, 3),
                          camera_shape=[msg.height, msg.width], cloud_frame=scans[chosen][2],
                          base_frame=base_frame, perception=result)
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            written += 1
    return dict(camera_seen=seen, paired_written=written, unmatched=unmatched,
                cloud_count=len(scans), output=str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--beam-half-angle-deg", type=float, default=2.5)
    parser.add_argument("--max-pair-ms", type=float, default=120.)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(replay(args.bag, args.output, args.base_frame,
                            args.beam_half_angle_deg, args.max_pair_ms,
                            args.stride, args.max_frames), indent=2))
