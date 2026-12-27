"""Make tables and plots from retained evaluator measurements, without ROS."""

import argparse
import csv
import json
import math
import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark_score import final_rest_event, latency_metrics
from benchmark_suite import baseline_attempts, verify
from PIL import Image

PLANNERS = ("sampling_full", "observed_astar", "astar_mppi", "cmu_observed")
COLORS = dict(zip(PLANNERS, ("#1565a6", "#e07b20", "#43954a", "#9b4ca0"), strict=True))


def read_json(path):
    return json.loads(path.read_text())


def trace(path, start_wall=None):
    if not path.is_file():
        return np.empty((0, 5))
    rows = list(csv.DictReader(path.open()))
    if start_wall is not None:
        rows = [r for r in rows if float(r["wall"]) >= start_wall]
    return np.asarray([[float(r[k]) for k in ("t", "x", "y", "yaw", "z")] for r in rows]).reshape(
        -1, 5
    )


def repeatability(traces):
    """Compare world trajectories at common simulation offsets, without registration."""
    if len(traces) < 2 or any(len(t) < 2 for t in traces):
        return dict(valid=False)
    duration = min(t[-1, 0] - t[0, 0] for t in traces)
    # ASSUMPTION (report sampling): compare at 0.1 s offsets over shared measured duration.
    offsets = np.arange(0, duration, 0.1)
    paths = [
        np.column_stack([np.interp(offsets, t[:, 0] - t[0, 0], t[:, k]) for k in (1, 2)])
        for t in traces
    ]
    pairs = [np.linalg.norm(a - b, axis=1) for i, a in enumerate(paths) for b in paths[i + 1 :]]
    return dict(
        valid=True,
        common_duration_s=float(duration),
        pairs=len(pairs),
        xy_pairwise_rms_m=[float(np.sqrt(np.mean(d * d))) for d in pairs],
        xy_pairwise_max_m=[float(d.max()) for d in pairs],
        start_xy_m=[t[0, 1:3].tolist() for t in traces],
        final_xy_m=[t[-1, 1:3].tolist() for t in traces],
    )


def video_export(source, stamps_file, target, scratch):
    """Retain all native camera frames with their actual simulation timing."""
    stamps = [float(r["simulation_stamp_s"]) for r in csv.DictReader(stamps_file.open())]
    if not stamps or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("strictly increasing native camera timestamps required")
    scratch.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source), str(scratch / "frame-%06d.png")],
        check=True,
    )
    images = sorted(scratch.glob("frame-*.png"))
    if len(images) != len(stamps):
        raise ValueError(f"native frames {len(images)} != stamps {len(stamps)}")
    # ASSUMPTION (FFmpeg time base): round cumulative offsets to microseconds to avoid per-frame truncation drift.
    ticks = [round((t - stamps[0]) * 1_000_000) for t in stamps]
    timing = scratch / "timing.ffconcat"
    with timing.open("w") as f:
        f.write("ffconcat version 1.0\n")
        for i, path in enumerate(images):
            f.write(f"file '{path.resolve()}'\noption framerate 1000\n")
            if i + 1 < len(stamps):
                f.write(f"duration {(ticks[i + 1] - ticks[i]) / 1_000_000:.6f}\n")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(timing),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "vfr",
            "-video_track_timescale",
            "1000000",
            str(target),
        ],
        check=True,
    )
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time:stream=width,height,nb_read_frames,duration",
                "-of",
                "json",
                str(target),
            ],
            text=True,
        )
    )
    if int(info["streams"][0]["nb_read_frames"]) != len(stamps):
        raise ValueError("export frame count changed")
    actual = [float(r["best_effort_timestamp_time"]) for r in info.pop("frames")]
    error = max(abs(t - (stamp - stamps[0])) for t, stamp in zip(actual, stamps, strict=True))
    # ASSUMPTION (VFR export resolution): verify each frame within 1.001 ms of its retained sensor stamp.
    if error > 0.001001:
        raise ValueError(f"export timestamp error {error} s")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(target),
            "-enc_time_base",
            "1:1000000",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return dict(
        path=str(target.resolve()),
        source=str(source.resolve()),
        frames=len(stamps),
        simulation_span_s=stamps[-1] - stamps[0],
        maximum_timestamp_error_s=error,
        export=info,
        timing="Native frames; VFR follows simulation stamps with millisecond quantization; no interpolated frames.",
    )


def cmu_exit_faults(text):
    stop = text.find("user interrupted with ctrl-c")
    return [
        dict(node=m[1], code=int(m[2]), after_stop=stop >= 0 and m.start() > stop)
        for m in re.finditer(
            r"\[(localPlanner|terrainAnalysis)-\d+\]: process has died .*?exit code (-?\d+)", text
        )
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("visuals", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--videos", action="store_true")
    a = p.parse_args()
    full = verify(a.fixture)
    smoke = read_json(a.fixture / "smoke-manifest.json")
    manifests = {m["fixture_sha256"]: m for m in (full, smoke)}
    a.output.mkdir(parents=True, exist_ok=True)
    a.visuals.mkdir(parents=True, exist_ok=True)
    rows, runs = [], []
    latency_corrections = {}
    for group in ("baseline-repeats", "smoke"):
        schedule_path = a.input / group / "schedule.json"
        if group == "baseline-repeats" and not schedule_path.exists():
            continue
        schedule = read_json(schedule_path)
        if not schedule["attempts"]:
            raise ValueError(f"Empty schedule in {group}")
        manifest = manifests.get(schedule["fixture_sha256"])
        if manifest is None:
            raise ValueError(f"{group} was run on a different fixture")
        attempts = schedule["attempts"]
        if group == "baseline-repeats" and attempts != baseline_attempts(manifest["attempts"]):
            raise ValueError("Baseline repeats must use the same planner, course and seeds")
        if group == "smoke" and attempts != manifest["attempts"]:
            if not all(a.get("development_only") for a in attempts):
                raise ValueError("Incomplete or modified comparison schedule")
        cases = {c["id"]: c["sha256"] for c in manifest["cases"]}
        for attempt in attempts:
            if cases.get(attempt["case"]) != attempt["case_sha256"]:
                raise ValueError("Attempt does not match the recorded course")
            directory = a.input / group / attempt["id"]
            if not (directory / "score.json").is_file():
                rows.append(
                    dict(
                        group=group,
                        id=attempt["id"],
                        planner=attempt["planner"],
                        case=attempt["case"],
                        status="pending",
                    )
                )
                continue
            result = read_json(directory / "score.json")
            execution = read_json(directory / "execution.json")
            recorded = result.get("diagnostics", result).get("execution")
            if execution["attempt"] != attempt or recorded != execution:
                raise ValueError(f"Schedule, execution and score disagree for {directory.name}")
            start = (
                read_json(directory / "start.json")["wall"]
                if (directory / "start.json").is_file()
                else math.inf
            )
            tr = trace(directory / "capture/truth.csv", start)
            telemetry_path = directory / "control/telemetry.jsonl"
            tele = (
                [json.loads(s) for s in telemetry_path.read_text().splitlines()]
                if telemetry_path.is_file()
                else []
            )
            control = [r for r in tele if r["state"] == "control"]
            corrected_latency = latency_metrics(tele, execution["end_wall"])
            original_rest = result.get("physical_events", {}).get("final_rest_t")
            corrected_rest = final_rest_event(tr) if len(tr) > 1 else None
            if "physical_events" in result:
                result["physical_events"]["final_rest_t"] = corrected_rest
            latency_corrections[f"{group}/{attempt['id']}"] = dict(
                original_final_rest_t=original_rest,
                corrected_final_rest_t=corrected_rest,
                original_held_command_s=result.get("latency", {}).get("held_command_s"),
                corrected_held_command_s=corrected_latency["held_command_s"],
                reason="Count all active command publications and independent final rest; preserve native score.json.",
            )
            result["latency"] = corrected_latency
            events, rules = result.get("physical_events", {}), result.get("rule_outcomes", {})
            counts_path = directory / "capture/counts.json"
            counts = read_json(counts_path) if counts_path.is_file() else {}
            valid_capture = bool(
                execution["armed"]
                and len(tr) >= 2
                and control
                and counts.get("camera", 0) > 0
                and counts.get("lidar", 0) > 0
            )
            if result["status"] == "clean_finish" and (
                not valid_capture or result.get("elapsed_to_full_body_s") is None
            ):
                raise ValueError(f"Missing capture evidence for {directory.name}")
            cmu_log = directory / "cmu.log"
            native_faults = cmu_exit_faults(cmu_log.read_text()) if cmu_log.is_file() else []
            row = dict(
                group=group,
                id=attempt["id"],
                planner=attempt["planner"],
                case=attempt["case"],
                development_only=attempt.get("development_only", False),
                status=result["status"] if valid_capture else "invalid_capture",
                execution_reason=execution["reason"],
                execution=execution["status"],
                onboard_terminal_stop=execution["reason"] == "onboard_finished_at_rest",
                all_reaped=execution["all_reaped"],
                native_cmu_exit_faults=json.dumps(native_faults),
                armed=execution["armed"],
                truth_samples=len(tr),
                simulation_span_s=float(tr[-1, 0] - tr[0, 0]) if len(tr) else None,
                camera_frames=counts.get("camera", 0),
                lidar_messages=counts.get("lidar", 0),
                center_crossing_s=result.get("elapsed_to_center_s"),
                full_body_crossing_s=result.get("elapsed_to_full_body_s"),
                final_rest_t=events.get("final_rest_t"),
                final_rest_elapsed_s=events["final_rest_t"] - tr[0, 0]
                if events.get("final_rest_t") is not None and len(tr)
                else None,
                contacts=events.get("unexpected_contacts"),
                ramp_verified=events.get("ramp_verified"),
                gps_visits=rules.get("gps_visits"),
                route_coverage=result.get("diagnostics", {}).get("route_coverage_fraction"),
                nonzero_commands=sum(abs(r["v"]) + abs(r["w"]) > 0 for r in control),
                cmu_fresh_path_rows=sum(not r["diag"].get("cmu_path_stale", True) for r in control),
                cmu_followable_path_rows=sum(
                    len(r["diag"].get("route", [])) > 1
                    and not r["diag"].get("cmu_path_stale", True)
                    for r in control
                ),
            )
            for metric in (
                "compute_ms",
                "sensor_to_command_ms",
                "held_command_s",
                "cmu_pose_to_path_response_ms",
            ):
                for stat in ("p50", "p99", "max"):
                    row[metric + "_" + stat] = result.get("latency", {}).get(metric, {}).get(stat)
            rows.append(row)
            runs.append((group, attempt, tr, control, result))
    (a.output / "latency-corrections.json").write_text(
        json.dumps(latency_corrections, indent=2) + "\n"
    )
    (a.output / "evaluator-corrections.json").write_text(
        json.dumps(latency_corrections, indent=2) + "\n"
    )
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (a.output / "attempt-results.csv").open("w") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    (a.output / "attempt-results.json").write_text(json.dumps(rows, indent=2) + "\n")
    baseline_runs = [r for r in runs if r[0] == "baseline-repeats"]
    if len(baseline_runs) != 3 or any(
        r["status"] == "invalid_capture" for r in rows if r["group"] == "baseline-repeats"
    ):
        baseline_runs = []
    repeat = repeatability([r[2] for r in baseline_runs])
    repeat["comparison_window"] = "Full armed capture, including motion after finish."
    finishes = [r[4].get("physical_events", {}).get("full_body_crossing_t") for r in baseline_runs]
    repeat["through_full_body_finish"] = (
        repeatability(
            [r[2][r[2][:, 0] <= end] for r, end in zip(baseline_runs, finishes, strict=True)]
        )
        if baseline_runs and all(end is not None for end in finishes)
        else dict(valid=False, reason="Not every repeat has a full-body crossing.")
    )
    (a.output / "repeatability.json").write_text(json.dumps(repeat, indent=2) + "\n")
    cases = list(dict.fromkeys(at["case"] for group, at, *_ in runs if group == "smoke"))
    if not cases:
        raise ValueError("No scored attempts. See pending rows in attempt-results.json")
    fig, axes = plt.subplots(
        1,
        len(cases),
        figsize=(6 * max(1, len(cases)), 7),
        squeeze=False,
        layout="constrained",
    )
    for ax, case in zip(axes[0], cases, strict=True):
        truth = read_json(a.fixture / case / "course/truth.json")
        center = np.array(truth["centerline"])
        ax.plot(center[:, 1], center[:, 2], color="0.75", lw=4, label="Frozen route (evaluator)")
        for h in truth["hazards"]:
            ax.add_patch(
                plt.Circle((h["x_m"], h["y_m"]), h.get("radius_m", 0.255), color="0.5", alpha=0.5)
            )
        for group, at, tr, _, result in runs:
            if group == "smoke" and at["case"] == case and len(tr):
                full_body_t = result.get("physical_events", {}).get("full_body_crossing_t")
                shown = tr[tr[:, 0] <= full_body_t] if full_body_t is not None else tr
                ax.plot(
                    shown[:, 1],
                    shown[:, 2],
                    c=COLORS[at["planner"]],
                    label=f"{at['planner']}: {result['status'].replace('clean_finish', 'clean crossing')}",
                )
                ax.scatter(
                    shown[-1, 1],
                    shown[-1, 2],
                    c=COLORS[at["planner"]],
                    s=35,
                    marker="*" if full_body_t is not None else "x",
                )
        ax.set(aspect="equal", xlabel="World x (m)", ylabel="World y (m)", title=case)
        ax.legend(fontsize=7)
    label = "Development" if any(row.get("development_only") for row in rows) else "Benchmark"
    fig.suptitle(
        f"{label} | Native Gazebo trajectories | source {a.revision}\n{len(cases)} cases with recorded results\nEvaluator truth through finish or capture end.\nMeasurement plot; not native video.",
        fontsize=11,
    )
    fig.savefig(a.visuals / "lean-m4-smoke-trajectories.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    metrics = (
        ("compute_ms", "Python control compute (ms)"),
        ("sensor_to_command_ms", "Sensor receipt to command (ms)"),
        ("held_command_s", "Published command hold (s)"),
    )
    for ax, (key, title) in zip(axes, metrics, strict=True):
        for i, planner in enumerate(PLANNERS):
            rr = [
                r
                for r in rows
                if r["group"] == "smoke"
                and r["planner"] == planner
                and r.get(key + "_p99") is not None
            ]
            ax.scatter(
                [i] * len(rr),
                [r[key + "_p99"] for r in rr],
                color=COLORS[planner],
                label="Per-attempt p99" if i == 0 else None,
            )
        ax.set_xticks(range(4), PLANNERS, rotation=25, ha="right", fontsize=8)
        ax.set(title=title, ylabel="Per-attempt p99")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"Native Gazebo smoke latency | source {a.revision}\nCMU native async response is included in sensor-to-command age; Python compute alone excludes native CPU work"
    )
    fig.savefig(a.visuals / "lean-m4-smoke-latency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    if baseline_runs:
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
        for i, (group, at, tr, control, _) in enumerate(
            r for r in runs if r[0] == "baseline-repeats"
        ):
            if len(tr):
                axes[0].plot(tr[:, 1], tr[:, 2], label=at["id"])
            if control:
                ts = np.array([r["clock"] for r in control])
                axes[1].plot(ts - ts[0], [r["v"] for r in control], label=at["id"], alpha=0.7)
        axes[0].set(
            aspect="equal",
            xlabel="World x (m)",
            ylabel="World y (m)",
            title="Evaluator trajectories; identical seeds",
        )
        axes[1].set(
            xlabel="Simulation offset (s)",
            ylabel="Published speed (m/s)",
            title="Unchanged full sampling baseline",
        )
        for ax in axes:
            ax.legend(fontsize=8)
        fig.suptitle(
            f"{len(baseline_runs)} baseline repeats | source {a.revision} | {baseline_runs[0][1]['case']}"
        )
        fig.savefig(a.visuals / "lean-m4-baseline-repeatability.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    if a.videos:
        videos = []
        for group, at, *_ in runs:
            source = a.input / group / at["id"] / "capture"
            target = a.visuals / f"lean-m4-{group}-{at['id']}-native-camera.mp4"
            videos.append(
                video_export(
                    source / "camera.mp4",
                    source / "camera-stamps.csv",
                    target,
                    a.output / "decoded-frames" / group / at["id"],
                )
            )
            (a.output / "videos.json").write_text(json.dumps(videos, indent=2) + "\n")
    for path in a.visuals.glob("lean-m4-*.png"):
        with Image.open(path) as img:
            img.verify()
    print(
        json.dumps(dict(completed=len(runs), scheduled=len(rows), repeatability=repeat), indent=2)
    )


if __name__ == "__main__":
    main()
