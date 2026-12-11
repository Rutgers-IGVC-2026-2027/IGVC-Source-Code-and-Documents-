"""Evaluator-only scoring. Planners never import this module."""

import bisect
import csv
import json
import math
from pathlib import Path

import course
import numpy as np
from judge_index import make_nearest


def crossing_events(samples, gate, footprint):
    gx, gy, heading, half_width = gate
    boxes = [("body", 0.0, 0.0, *footprint)] if len(footprint) == 2 else footprint
    c, s = math.cos(heading), math.sin(heading)

    def edges(row):
        _, x, y, yaw = row[:4]
        a = yaw - heading
        along = (x - gx) * c + (y - gy) * s
        rear = []
        lateral = []
        for _, bx, by, length, width in boxes:
            offset = bx * math.cos(a) - by * math.sin(a)
            rear.append(
                along + offset - length / 2 * abs(math.cos(a)) - width / 2 * abs(math.sin(a))
            )
            local_side = -(x - gx) * s + (y - gy) * c + bx * math.sin(a) + by * math.cos(a)
            lateral.append(
                abs(local_side) + length / 2 * abs(math.sin(a)) + width / 2 * abs(math.cos(a))
            )
        return along, min(rear), max(lateral)

    center = full = None
    for a, b in zip(samples, samples[1:]):
        ea, eb = edges(a), edges(b)
        for index in (0, 1):
            if (center if index == 0 else full) is not None:
                continue
            if ea[index] < 0 <= eb[index]:
                # ASSUMPTION (sample interpolation): bisect continuous pose interpolation to a microsecond-scale time estimate.
                lo, hi = 0.0, 1.0
                for _ in range(30):
                    f = (lo + hi) / 2
                    yaw = a[3] + f * math.remainder(b[3] - a[3], 2 * math.pi)
                    q = (
                        a[0] + f * (b[0] - a[0]),
                        a[1] + f * (b[1] - a[1]),
                        a[2] + f * (b[2] - a[2]),
                        yaw,
                    )
                    if edges(q)[index] >= 0:
                        hi = f
                    else:
                        lo = f
                f = hi
                q = (
                    a[0] + f * (b[0] - a[0]),
                    a[1] + f * (b[1] - a[1]),
                    a[2] + f * (b[2] - a[2]),
                    a[3] + f * math.remainder(b[3] - a[3], 2 * math.pi),
                )
                if edges(q)[2] <= half_width:
                    if index == 0:
                        center = q[0]
                    else:
                        full = q[0]
    return dict(
        center_crossing_t=center, full_body_crossing_t=full, final_rest_t=final_rest_event(samples)
    )


def final_rest_event(samples):
    # ASSUMPTION (planar rest diagnostic): require XY speed at most 0.03 m/s and yaw rate at most 0.05 rad/s for the final one-second segment.
    since = rest = None
    for a, b in zip(samples, samples[1:]):
        dt = b[0] - a[0]
        if dt <= 0:
            raise ValueError("strictly increasing truth stamps required")
        stationary = (
            math.hypot(b[1] - a[1], b[2] - a[2]) / dt <= 0.03
            and abs(math.remainder(b[3] - a[3], 2 * math.pi)) / dt <= 0.05
        )
        if stationary:
            since = a[0] if since is None else since
            if rest is None and b[0] - since >= 1.0:
                rest = b[0]
        else:
            since = rest = None
    return rest


def latency_metrics(telemetry, end_wall):
    # The executor records end_wall before stopping the children, so the
    # retained JSONL can contain publications outside the measured capture.
    capture = []
    for row in telemetry:
        stamp = row["diag"].get("publish_wall", row["wall"] + row["compute_ms"] / 1000)
        if stamp <= end_wall:
            capture.append((row, stamp))
    rows = [r for r, _ in capture if r.get("state") == "control"]
    # ASSUMPTION (active command-age window): count every publication after the first control row, including waiting-state zeros.
    active_start = rows[0]["wall"] if rows else math.inf
    published = [t for r, t in capture if r["wall"] >= active_start]
    holds = [b - a for a, b in zip(published, published[1:])]
    if published:
        holds.append(max(0.0, end_wall - published[-1]))

    def stats(values):
        return dict(
            n=len(values),
            p50=float(np.percentile(values, 50)) if values else None,
            p99=float(np.percentile(values, 99)) if values else None,
            max=max(values) if values else None,
        )

    return dict(
        compute_ms=stats([r["compute_ms"] for r in rows]),
        held_command_s=stats(holds),
        sensor_receipt_age_s=stats(
            [
                max(r.get("age", {}).values(), default=0.0)
                + (r["diag"].get("publish_wall", r["wall"]) - r["wall"])
                for r in rows
            ]
        ),
        sensor_to_command_ms=stats(
            [
                r["diag"]["cmu_sensor_to_command_ms"]
                if r["diag"].get("cmu_sensor_to_command_ms") is not None
                else 1000
                * (
                    max(r.get("age", {}).values(), default=0.0)
                    + r["diag"].get("publish_wall", r["wall"] + r["compute_ms"] / 1000)
                    - r["wall"]
                )
                for r in rows
            ]
        ),
        cmu_pose_to_path_response_ms=stats(
            [
                r["diag"]["cmu_pose_to_path_response_ms"]
                for r in rows
                if r["diag"].get("cmu_pose_to_path_response_ms") is not None
            ]
        ),
        cmu_state_to_command_age_ms=stats(
            [
                r["diag"]["cmu_state_to_command_age_ms"]
                for r in rows
                if r["diag"].get("cmu_state_to_command_age_ms") is not None
            ]
        ),
        planner_total_ms=stats(
            [
                r["diag"]["planner_total_ms"]
                for r in rows
                if r.get("diag", {}).get("planner_total_ms") is not None
            ]
        ),
    )


def score(directory, truth_path):
    d = Path(directory)
    truth = json.loads(Path(truth_path).read_text())
    execution = json.loads((d / "execution.json").read_text())
    tele = (
        [json.loads(s) for s in (d / "control/telemetry.jsonl").read_text().splitlines()]
        if (d / "control/telemetry.jsonl").is_file()
        else []
    )
    start = json.loads((d / "start.json").read_text()) if (d / "start.json").is_file() else None
    traces = (
        list(csv.DictReader((d / "capture/truth.csv").open()))
        if (d / "capture/truth.csv").is_file()
        else []
    )
    traces = [r for r in traces if start is not None and float(r["wall"]) >= start["wall"]]
    contacts = (
        [json.loads(s) for s in (d / "capture/contacts.jsonl").read_text().splitlines()]
        if (d / "capture/contacts.jsonl").is_file()
        else []
    )
    ramp = [
        r["t"]
        for r in contacts
        if "ramp_" in str(r["pairs"])
        and any(x in r["topic"] for x in ("front_left", "front_right", "rear_left", "rear_right"))
    ]
    ramp.sort()

    # ASSUMPTION (tunable contact association): match wheel support within 0.18 simulation seconds of a truth pose.
    def supported(t):
        i = bisect.bisect_left(ramp, t)
        return any(abs(t - ramp[j]) < 0.18 for j in (i - 1, i) if 0 <= j < len(ramp))

    samples = [
        tuple(float(r[k]) for k in ("t", "x", "y", "yaw", "z")) + (supported(float(r["t"])),)
        for r in traces
    ]
    if len(samples) < 2:
        return dict(
            status="invalid_capture",
            reason="no armed truth trace",
            execution=execution,
            latency=latency_metrics(tele, execution["end_wall"]),
        )
    last, prior = truth["centerline"][-1], truth["centerline"][-2]
    heading = math.atan2(last[2] - prior[2], last[1] - prior[1])
    from field_curves import width_at
    from passage_geometry import footprint_boxes

    events = crossing_events(
        samples,
        (last[1], last[2], heading, width_at(truth, last[0]) / 2),
        footprint_boxes(),
    )
    end_t = events["full_body_crossing_t"]
    scored = [r for r in samples if end_t is None or r[0] <= end_t]
    near = make_nearest(truth["centerline"])
    old = course.nearest_route
    try:
        course.nearest_route = lambda path, x, y: near(x, y)
        raw = course.score(truth, scored)
    finally:
        course.nearest_route = old
    raw.pop("clean_pass", None)
    bad = []
    for row in contacts:
        if row["wall"] < start["wall"] or end_t is not None and row["t"] > end_t:
            continue
        for pair in row["pairs"]:
            if not any("igvc_robot" in str(x) for x in pair):
                continue
            other = next((x for x in pair if "igvc_robot" not in str(x)), "")
            wheel = any(
                x in row["topic"] for x in ("front_left", "front_right", "rear_left", "rear_right")
            )
            if other and not (
                wheel and any(x in other for x in ("ground::", "asphalt::", "ramp_"))
            ):
                bad.append(row)
                break
    # HARD LIMIT (competition; 2027 AutoNav II.2, https://www.gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf): report the six-minute simulation deadline.
    deadline = end_t is not None and end_t - samples[0][0] <= 360.0
    distance = 0.0
    peak = 0.0
    finish_clock = end_t if end_t is not None else samples[-1][0]
    for aa, bb in zip(samples, samples[1:]):
        if aa[0] >= finish_clock:
            break
        dt = bb[0] - aa[0]
        speed = math.hypot(bb[1] - aa[1], bb[2] - aa[2]) / dt
        distance += speed * (min(bb[0], finish_clock) - aa[0])
        peak = max(peak, speed)
    mean_speed = distance / (finish_clock - samples[0][0]) if finish_clock > samples[0][0] else 0.0
    # HARD LIMIT (competition; 2027 AutoNav maximum speed and II.2, https://www.gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf): use the listed speed requirements through full-body crossing.
    speed_pass = (
        raw["first_44ft_time_s"] is not None
        and raw["first_44ft_time_s"] <= 30.0
        and raw["first_44ft_speed_mps"] is not None
        and raw["first_44ft_speed_mps"] > 0.44704
        and mean_speed > 0.44704
        and peak <= course.MAX_SPEED_MPS
    )
    rules = dict(
        gps_visits=raw["targets_hit"],
        speed_rule_pass=bool(speed_pass),
        mean_speed_to_full_body_mps=mean_speed,
        peak_speed_mps=peak,
        simulation_deadline_pass=deadline,
        violations=raw["violation_counts"],
    )
    clean = bool(
        end_t is not None
        and raw["targets_hit"] == 4
        and speed_pass
        and deadline
        and not any(raw["violation_counts"].values())
        and not bad
        and raw["ramp_verified"]
    )
    return dict(
        status="clean_finish" if clean else "not_clean",
        physical_events=dict(
            events,
            footprint_source="robot.pilot.sdf collision projections",
            unexpected_contacts=len(bad),
            ramp_verified=raw["ramp_verified"],
        ),
        rule_outcomes=rules,
        diagnostics=dict(
            route_coverage_fraction=raw["route_coverage_fraction"],
            wrong_way_events=raw["wrong_way_events"],
            execution=execution,
        ),
        course=raw,
        latency=latency_metrics(tele, execution["end_wall"]),
        elapsed_to_center_s=events["center_crossing_t"] - samples[0][0]
        if events["center_crossing_t"]
        else None,
        elapsed_to_full_body_s=end_t - samples[0][0] if end_t else None,
    )
