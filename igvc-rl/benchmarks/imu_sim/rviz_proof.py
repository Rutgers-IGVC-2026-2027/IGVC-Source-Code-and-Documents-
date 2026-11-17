"""Publish the recorded clouds to two native RViz windows and capture them."""
import argparse
import bisect
import ctypes as ct
import json
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Time
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header

LANES = ("truth", "lio")
W, H = 1848, 594
CELL = W // 3


def config(filename, lane):
    colors = {"raw": "112; 139; 163", "incline": "80; 246; 138", "clusters": "255; 161; 55"}
    displays = []
    for kind, label, alpha, px in (("raw", "Input cloud", .31, 2), ("incline", "Ramp", 1., 4),
                                    ("clusters", "Obstacle", 1., 5)):
        topic = "/review/input" if kind == "raw" else f"/review/{lane}/{kind}"
        displays.append({
            "Class": "rviz_default_plugins/PointCloud2", "Name": label,
            "Enabled": True, "Value": True, "Topic": {
                "Value": topic, "Reliability Policy": "Reliable",
                "Durability Policy": "Volatile", "History Policy": "Keep Last", "Depth": 5,
            },
            "Style": "Points", "Size (Pixels)": px, "Color Transformer": "FlatColor",
            "Position Transformer": "XYZ", "Alpha": alpha, "Color": colors[kind],
            "Decay Time": 0., "Queue Size": 5,
        })
    content = {
        "Panels": [],
        "Visualization Manager": {
            "Class": "", "Name": "root", "Enabled": True, "Value": True,
            "Global Options": {"Fixed Frame": "bench_body", "Frame Rate": 30,
                               "Background Color": "28; 34; 42"},
            "Displays": displays,
            "Views": {"Current": {"Class": "rviz_default_plugins/Orbit", "Name": "Current View",
                                  "Target Frame": "bench_body", "Distance": 9., "Pitch": .54,
                                  "Yaw": -2.30, "Focal Point": {"X": 3.2, "Y": 0., "Z": -.2}}},
        },
        "Window Geometry": {"Width": 900, "Height": 620, "X": 25 + 930 * (lane == "lio"), "Y": 80},
    }
    filename.write_text(yaml.safe_dump(content, sort_keys=False))


class Windows:
    def __init__(self, root):
        self.lib = ct.CDLL(str(root / "rviz-window.so"))
        self.lib.move_window.argtypes = [ct.c_ulong, *[ct.c_int]*4]
        self.lib.capture_window.argtypes = [ct.c_ulong, ct.c_int, *[ct.POINTER(ct.c_int)]*3]
        self.lib.capture_window.restype = ct.POINTER(ct.c_uint8)
        self.ids = {}
        self.processes = []
        for lane in LANES:
            rc = root / f"imu-proof-{lane}.rviz"
            config(rc, lane)
            proc = subprocess.Popen(["rviz2", "-d", str(rc)],
                                    stdout=(root / f"rviz-{lane}.log").open("w"),
                                    stderr=subprocess.STDOUT)
            self.processes.append(proc)

    def find(self):
        windows = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True)
        for lane, offset in (("truth", 25), ("lio", 970)):
            pattern = rf'^\s*(0x[\da-f]+) "[^"\n]*imu-proof-{lane}\.rviz[^"\n]*"'
            match = re.search(pattern, windows, re.M)
            if match and lane not in self.ids:
                win = int(match.group(1), 16)
                self.ids[lane] = win
                self.lib.move_window(win, offset, 85, 880, 625)
        return len(self.ids) == len(LANES)

    def frame(self, lane):
        width, height, stride = ct.c_int(), ct.c_int(), ct.c_int()
        ptr = self.lib.capture_window(self.ids[lane], LANES.index(lane),
                                      ct.byref(width), ct.byref(height), ct.byref(stride))
        if not ptr:
            raise RuntimeError(f"Could not capture native RViz window for {lane}")
        data = np.ctypeslib.as_array(ptr, shape=(height.value * stride.value,)).reshape(height.value, stride.value)
        bgra = data[:, :width.value*4].reshape(height.value, width.value, 4)
        return cv2.cvtColor(bgra[44:-17, 2:-2], cv2.COLOR_BGRA2BGR)

    def close(self):
        for proc in self.processes:
            proc.terminate()
        for proc in self.processes:
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)


def fit(img, w, h):
    ih, iw = img.shape[:2]
    factor = min(w/iw, h/ih)
    out = np.full((h, w, 3), (29, 25, 21), np.uint8)
    size = (round(iw*factor), round(ih*factor))
    scaled = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    y, x = (h-size[1])//2, (w-size[0])//2
    out[y:y+size[1], x:x+size[0]] = scaled
    return out


def reader(folder):
    candidates = sorted((int(p.stem), p) for p in folder.glob("*.jpg"))
    stamps, paths = zip(*candidates)
    def image(t):
        index = bisect.bisect_left(stamps, t)
        index = min((max(0, index-1), min(len(stamps)-1, index)),
                    key=lambda k: abs(stamps[k]-t))
        return cv2.imread(str(paths[index])), int(stamps[index])
    return image


class Replay(Node):
    def __init__(self):
        super().__init__("imu_proof_video")
        self.pubs = {key: self.create_publisher(
                         PointCloud2, "/review/input" if key == "raw" else f"/review/{key}", 5)
                     for key in ["raw", *(f"{lane}/{kind}" for lane in LANES
                                          for kind in ("clusters", "incline"))]}
        self.empty = np.empty((0, 3), np.float32)

    def publish(self, row, clouds):
        t = row["stamp_ns"]
        sec, nano = divmod(t, 1_000_000_000)
        header = Header(stamp=Time(sec=sec, nanosec=nano), frame_id="bench_body")
        for key, pub in self.pubs.items():
            data = f"body_{t}" if key == "raw" else f"{key.replace('/', '_')}_{t}"
            pub.publish(create_cloud_xyz32(header, clouds[data] if data in clouds else self.empty))


def put(img, msg, x, y, size=.55, color=(225, 232, 238)):
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def make_video(node, windows, folder, dest):
    rows = [json.loads(line) for line in (folder / "benchmark/frames.jsonl").read_text().splitlines()]
    clouds = np.load(folder / "benchmark/detector-clouds.npz")
    camera, side = (reader(folder / name) for name in ("camera", "side"))
    video = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 10., (W, H))
    if not video.isOpened():
        raise RuntimeError(f"Could not create {dest}")
    first = rows[0]["stamp_ns"]
    previous, rendered = None, []
    try:
        for row in rows:
            t = row["stamp_ns"]
            node.publish(row, clouds)
            # Allow a 30 Hz RViz render after all five displays have their frame.
            deadline = time.monotonic() + .075
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.01)
            frame = np.full((H, W, 3), (33, 27, 23), np.uint8)
            put(frame, "GAZEBO  |  CAPTURED CAMERA", 13, 33, .70)
            panels = {}
            for i, (lane, title) in enumerate(zip(
                    LANES, ("NATIVE RVIZ  |  GAZEBO-TRUTH LEVELING", "NATIVE RVIZ  |  FAST-LIO2 LEVELING"),
                    strict=True), start=1):
                x = i*CELL
                panels[lane] = windows.frame(lane)
                frame[57:520, x+5:x+CELL-5] = fit(panels[lane], CELL-10, 463)
                put(frame, title, x+13, 33, .64)
                if row[f"{lane}_cloud"] and row[f"{lane}_status"]:
                    text = (f"{row[f'{lane}_cluster_count']} clusters  |  "
                            f"{row[f'{lane}_ramp_points']} ramp points in clusters")
                else:
                    text = "Waiting for matched detector output"
                put(frame, text, x+13, 555)
            front, cstamp = camera(t)
            lateral, sstamp = side(t)
            frame[57:520, 5:CELL-5] = fit(front, CELL-10, 463)
            frame[354:511, 323:603] = fit(lateral, 280, 157)
            put(frame, "RAMP SIDE CAMERA", 330, 376, .43)
            put(frame, f"{folder.name.upper()}   SIM +{(t-first)/1e9:05.1f} s   RANGE Y {row['y_m']:.2f} m", 13, 550)
            put(frame, "Recorded 10 Hz simulation replay  |  orange: clustered obstacles   green: inclined ground",
                13, 579, .48)
            if row["relay"]:
                put(frame, f"Pitch error {row['pitch_error_deg']:+.2f} deg   3D error {row['position_error_m']:.3f} m",
                    2*CELL+13, 579, .48)
            if previous is not None:
                for _ in range(max(0, round((t-previous[0])/1e8)-1)):
                    video.write(previous[1])
            video.write(frame)
            previous = (t, frame)
            rendered.append({"stamp_ns": t, "camera_stamp_ns": cstamp, "side_stamp_ns": sstamp,
                             "wall": time.monotonic(), "truth": bool(row["truth_cloud"]),
                             "lio": bool(row["lio_cloud"])})
    finally:
        video.release()
        dest.with_suffix(".jsonl").write_text("".join(json.dumps(row)+"\n" for row in rendered))
    print(f"{folder.name}: {len(rendered)} timestamp-matched native RViz frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scenes", nargs="+")
    args = parser.parse_args()
    root = args.root.resolve()
    rclpy.init()
    node = Replay()
    windows = Windows(root)
    try:
        deadline = time.monotonic() + 18.
        while time.monotonic() < deadline:
            if windows.find() and node.pubs["raw"].get_subscription_count() >= 2:
                break
            rclpy.spin_once(node, timeout_sec=.25)
        else:
            raise RuntimeError("Both RViz displays did not start and subscribe")
        for scene in args.scenes:
            make_video(node, windows, root / scene, root / f"proof-{scene}.mp4")
    finally:
        windows.close()
        node.destroy_node()
        rclpy.try_shutdown()
