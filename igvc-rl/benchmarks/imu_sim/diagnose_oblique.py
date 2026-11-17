"""Run the team detector core on raw and deskewed points at the failed stamps."""
import argparse
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def core(executable, points, rotate):
    packet = io.StringIO()
    packet.write(f"8.0 0.6 z -0.2 0.35 5 {len(points)}\n")
    np.savetxt(packet, points, fmt="%.12g")
    packet.write("-0.30\n")
    np.savetxt(packet, rotate.apply(points), fmt="%.12g")
    output = subprocess.run([str(executable), "--terrain"], input=packet.getvalue(),
                            capture_output=True, text=True, check=True).stdout
    first, _, body = output.partition("\n")
    if int(first) == 0:
        return np.empty((0, 3))
    detections = np.fromstring(body, sep=" ").reshape(int(first), 4)
    return detections[detections[:, 3] >= 0, :3]


def investigate(folder, probe):
    run = np.load(folder / "sensors.npz")
    stamps = run["scan_stamps"]
    truth = run["truth"]
    points = run["xyz"]
    offsets = np.r_[0, np.cumsum(run["point_counts"])]
    rotations = Slerp(truth[:, 0] / 1e9, Rotation.from_quat(truth[:, 4:8]))
    scene = json.loads((folder / "scene.json").read_text())
    ramp = json.loads((folder / "profile.json").read_text())
    samples = np.asarray(ramp["samples"])
    matched = np.load(folder / "benchmark/detector-clouds.npz")
    rows = [json.loads(line) for line in (folder / "benchmark/frames.jsonl").read_text().splitlines()]
    affected = [k for k, row in enumerate(rows) if row["scored"] and
                max(row.get("truth_ramp_points", 0), row.get("lio_ramp_points", 0)) >= 5]

    def ramp_hits(xyz, rotation, position):
        x, y, z = (rotation.apply(xyz) + position).T
        floor = np.interp(y, samples[:, 0], samples[:, 1])
        return int(np.sum((np.abs(x) <= ramp["width"]/2 + .005) & (y >= ramp["start"])
                          & (y <= ramp["end"]) & (np.abs(z-floor) < .025)))

    results = []
    for k in sorted({j for index in affected for j in (index-1, index, index+1) if 0 <= j < len(rows)}):
        row, t = rows[k], int(stamps[k])
        position = np.array([row[f"{axis}_m"] for axis in "xyz"])
        rotation = rotations(t / 1e9)
        raw = np.asarray(points[offsets[k]:offsets[k+1]] + scene["mount"], dtype=np.float32)
        processed = matched[f"body_{t}"]
        results.append({"stamp_ns": t, "capture_failed_here": k in affected,
                        "raw_gazebo_ramp_points": ramp_hits(core(probe, raw, rotation), rotation, position),
                        "replayed_body_ramp_points": ramp_hits(core(probe, processed, rotation), rotation, position),
                        "truth_lane_ramp_points": row["truth_ramp_points"],
                        "lio_lane_ramp_points": row["lio_ramp_points"],
                        "y_m": row["y_m"]})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    print(json.dumps(investigate(args.folder, args.probe.resolve()), indent=2))
