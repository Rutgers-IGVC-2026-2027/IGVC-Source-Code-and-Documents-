"""Score the held-out Gazebo drives and write an auditable figure and JSON."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SCENES = ("flat", "straight", "oblique", "barrel")
LANES = ("truth", "lio")
LIMITS = {
    "delivery_fraction_min": 1.0,
    "imu_gap_max_ms": 10.,
    "roll_pitch_p95_max_deg": .5,
    "position_p95_max_m": .20,
    "detector_end_to_end_p95_max_ms": 100.,
    "ramp_contaminated_frames_max": 0,
    "ramp_points_for_contaminated_frame": 5,
    "barrel_retention_fraction_min": 1.0,
    "barrel_points_for_visibility": 5,
}


def stats(values):
    if not values:
        return {"n": 0, "p95": None, "max": None}
    return {"n": len(values), "p95": float(np.percentile(values, 95)), "max": float(max(values))}


def barrel_visibility(distance, rows):
    scene = json.loads((distance / "scene.json").read_text())
    if not scene["barrel"]:
        return set()
    raw = np.load(distance / "sensors.npz")
    truth = raw["truth"]
    scans = raw["scan_stamps"]
    rotations = Slerp(truth[:, 0] / 1e9, Rotation.from_quat(truth[:, 4:8]))
    offsets = np.r_[0, np.cumsum(raw["point_counts"])]
    pts = raw["xyz"]
    profile = np.asarray(json.loads((distance / "profile.json").read_text())["samples"])
    cx, cy, radius, height = scene["barrel"]
    floor = np.interp(cy, profile[:, 0], profile[:, 1])
    visible = set()
    for k, (t, row) in enumerate(zip(scans, rows, strict=True)):
        if not row["scored"]:
            continue
        relative = pts[offsets[k]:offsets[k+1]] + scene["mount"]
        distances = np.linalg.norm(relative, axis=1)
        relative = relative[(distances >= .6) & (distances <= 8.)]
        p = np.array([row[f"{axis}_m"] for axis in "xyz"])
        world = rotations(t/1e9).apply(relative) + p
        x, y, z = world.T
        target = (((x-cx)**2 + (y-cy)**2 <= (radius+.015)**2)
                  & (z >= floor+.10) & (z <= floor+height+.025))
        if int(target.sum()) >= LIMITS["barrel_points_for_visibility"]:
            visible.add(int(t))
    return visible


def score(folder):
    rows = [json.loads(line) for line in (folder / "benchmark/frames.jsonl").read_text().splitlines()]
    diagnostics = json.loads((folder / "benchmark/diagnostics.json").read_text())
    after = [row for row in rows if row["scored"]]
    visibility = barrel_visibility(folder, rows)
    positions = np.asarray([[row[f"{axis}_m"] for axis in "xyz"] for row in after]).reshape(-1, 3)
    result = {
        "scene": folder.name, "capture_scans": len(rows), "startup_scans": len(rows)-len(after),
        "scored_scans": len(after),
        "post_warmup": {key: sum(row[key] for row in after)
                        for key in ("sent", "imu_bracketed", "odom", "body", "estimator_tf", "relay")},
        "duplicate_events": len(diagnostics["duplicate_keys"]),
        "imu_gap_ms": stats([row["imu_gap_ms"] for row in after if row["imu_gap_ms"] is not None]),
        "end_to_end_schedule_lag_ms": stats([row["input_schedule_lag_ms"] for row in after
                                          if row["input_schedule_lag_ms"] is not None]),
        "end_to_end_estimator_ms": stats([row["estimate_latency_ms"] for row in after
                                         if "estimate_latency_ms" in row]),
        "estimate_scan_stamp_error_ns": stats([abs(row["estimate_stamp_error_ns"]) for row in after
                                              if "estimate_stamp_error_ns" in row]),
        "position_error_m": stats([row["position_error_m"] for row in after if "position_error_m" in row]),
        "attitude_error_deg": {
            axis: stats([abs(row[f"{axis}_error_deg"]) for row in after if f"{axis}_error_deg" in row])
            for axis in ("roll", "pitch", "yaw")
        },
        "barrel_visible_scans": len(visibility),
        "travel_m": float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))),
        "detectors": {},
        "failures": [],
    }
    for lane in LANES:
        statuses = [row for row in after if row[f"{lane}_status"]]
        complete = [row for row in statuses if row[f"{lane}_cloud"]]
        ramp = [row for row in complete if row[f"{lane}_ramp_points"]]
        result["detectors"][lane] = {
            "status_count": len(statuses), "status_and_cloud_count": len(complete),
            "ramp_points": sum(row[f"{lane}_ramp_points"] for row in ramp),
            "frames_with_any_ramp_points": len(ramp),
            "ramp_contaminated_frames": sum(
                row[f"{lane}_ramp_points"] >= LIMITS["ramp_points_for_contaminated_frame"] for row in ramp),
            "barrel_detected": sum(
                row["stamp_ns"] in visibility and row[f"{lane}_barrel_points"] >= 5 for row in complete),
            "detector_end_to_end_ms": stats([row[f"{lane}_latency_ms"] for row in statuses]),
            "compute_ms": stats([row[f"{lane}_compute_ms"] for row in statuses]),
        }
    failures = result["failures"]
    total = len(after)
    if not total:
        failures.append("no post-startup scans")
    for key, count in result["post_warmup"].items():
        if count < LIMITS["delivery_fraction_min"] * total:
            failures.append(f"{key} {count}/{total}")
    if result["duplicate_events"]:
        failures.append(f"{result['duplicate_events']} duplicate events")
    if (result["imu_gap_ms"]["max"] or float("inf")) > LIMITS["imu_gap_max_ms"]:
        failures.append("IMU gap exceeded allowance")
    for axis in ("roll", "pitch"):
        value = result["attitude_error_deg"][axis]["p95"]
        if value is None or value > LIMITS["roll_pitch_p95_max_deg"]:
            failures.append(f"{axis} p95 {value}")
    value = result["position_error_m"]["p95"]
    if value is None or value > LIMITS["position_p95_max_m"]:
        failures.append(f"position p95 {value}")
    for lane, item in result["detectors"].items():
        if item["status_and_cloud_count"] < LIMITS["delivery_fraction_min"]*total:
            failures.append(f"{lane} joined detector output {item['status_and_cloud_count']}/{total}")
        value = item["detector_end_to_end_ms"]["p95"]
        if value is None or value > LIMITS["detector_end_to_end_p95_max_ms"]:
            failures.append(f"{lane} latency p95 {value}")
        if item["ramp_contaminated_frames"] > LIMITS["ramp_contaminated_frames_max"]:
            failures.append(f"{lane} {item['ramp_contaminated_frames']} ramp-contaminated frames")
        if folder.name == "barrel" and (
            not visibility or item["barrel_detected"] < LIMITS["barrel_retention_fraction_min"]*len(visibility)
        ):
            failures.append(f"{lane} barrel found in {item['barrel_detected']}/{len(visibility)} visible scans")
    return result, after


def plot(results, paths, output):
    colors = ("#33628f", "#208268", "#9a5326", "#905baa")
    fig, axs = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig.suptitle("FAST-LIO2 on moving Gazebo data", fontsize=20, fontweight="bold")
    ax = axs[0, 0]
    for result, rows, color in zip(results, paths, colors, strict=True):
        if not rows:
            continue
        label = result["scene"]
        t0 = rows[0]["stamp_ns"]
        t = [(r["stamp_ns"]-t0)/1e9 for r in rows]
        ax.plot(t, [r.get("pitch_error_deg", np.nan) for r in rows], label=label, color=color)
    ax.set(title="Pitch error relative to Gazebo truth", xlabel="Post-startup time (s)", ylabel="Error (°)")
    ax.axhline(0, color="#999", lw=1)
    ax.legend()
    ax = axs[0, 1]
    for result, rows, color in zip(results, paths, colors, strict=True):
        if not rows:
            continue
        t0 = rows[0]["stamp_ns"]
        ax.plot([(r["stamp_ns"]-t0)/1e9 for r in rows],
                [r.get("position_error_m", np.nan) for r in rows], label=result["scene"], color=color)
    ax.axhline(LIMITS["position_p95_max_m"], ls="--", color="#9a5326", lw=1)
    ax.set(title="Position error after one initial yaw/position alignment",
           xlabel="Post-startup time (s)", ylabel="3D error (m)")
    ax = axs[1, 0]
    label = [r["scene"] for r in results]
    x = np.arange(len(results))
    for j, (lane, name, color) in enumerate(zip(LANES, ("Truth leveling", "FAST-LIO2 leveling"),
                                                   colors[:2], strict=True)):
        latencies = np.asarray([r["detectors"][lane]["detector_end_to_end_ms"]["p95"]
                                for r in results], dtype=float)
        ax.bar(x+(j-.5)*.29, latencies, .27, label=name, color=color)
    ax.axhline(LIMITS["detector_end_to_end_p95_max_ms"], ls="--", color="#9a5326", lw=1)
    ax.set(title="Scan publish to detector status (p95)", ylabel="Wall latency (ms)", xticks=x, xticklabels=label)
    ax.legend()
    ax = axs[1, 1]
    data = []
    for r in results:
        a, b = r["detectors"]["truth"], r["detectors"]["lio"]
        total = r["scored_scans"]
        data.append([r["scene"].title(), f"{r['post_warmup']['relay']}/{total}",
                     f"{b['status_and_cloud_count']}/{total}", f"{a['ramp_contaminated_frames']} / {b['ramp_contaminated_frames']}",
                     f"{b['barrel_detected']}/{r['barrel_visible_scans']}" if r["barrel_visible_scans"] else "—"])
    ax.axis("off")
    ax.set_title("Post-startup delivery and classification", loc="left")
    table = ax.table(cellText=data, colLabels=["Scene", "LIO pairs", "LIO detector", "Ramp frames¹", "Barrel²"],
                     loc="center", cellLoc="center", bbox=[0, .24, 1, .60])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d6e2eb")
        cell.set_facecolor("#dfeaf4" if i == 0 else ("#f5f9fc" if i % 2 == 0 else "white"))
    ax.text(0, .10, "¹ Truth / FAST-LIO2 frames with ≥5 classified ramp-surface points.", fontsize=9)
    ax.text(0, .045, "² FAST-LIO2 hits per scan where the barrel is visible in raw Gazebo LiDAR.", fontsize=9)
    for ax in axs.flat[:3]:
        ax.grid(alpha=.22)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    results, paths = zip(*(score(args.root / scene) for scene in SCENES), strict=True)
    output = args.output_dir or args.root
    output.mkdir(parents=True, exist_ok=True)
    (output / "scores.json").write_text(json.dumps(
        {"limits": LIMITS, "scenarios": results}, indent=2) + "\n")
    if not args.score_only:
        plot(results, paths, output / "imu-simulation-scorecard.png")
    print(json.dumps({r["scene"]: r["failures"] for r in results}, indent=2))
    raise SystemExit(int(any(r["failures"] for r in results)))
