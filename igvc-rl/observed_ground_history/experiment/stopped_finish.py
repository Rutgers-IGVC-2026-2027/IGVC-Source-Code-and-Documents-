"""Judge-only proof of an autonomous stop and a contact-free runout after crossing."""
import csv
import json
import math
from pathlib import Path
from rest_evidence import verify


def clearance(bearing, x, y, length, width, obstacles):
    c, s = math.cos(bearing), math.sin(bearing)
    minimum = math.inf
    for obstacle in obstacles:
        dx = obstacle["x_m"] - x
        dy = obstacle["y_m"] - y
        u = abs(c * dx + s * dy) - length / 2
        v = abs(-s * dx + c * dy) - width / 2
        gap = math.hypot(max(0., u), max(0., v)) - obstacle["radius_m"]
        minimum = min(minimum, gap)
    return minimum


def forbidden_contacts(pairs):
    for pair in pairs:
        robot = [name for name in pair if name.startswith("igvc_robot::")]
        if not robot:
            continue
        if len(pair) != 2 or len(robot) != 1:
            return True
        other = next(name for name in pair if name != robot[0])
        entity, _, _ = other.partition("::")
        if entity not in {"ground", "asphalt"} or "wheel" not in robot[0]:
            return True
    return False


def judge_stop(directory, prior_score):
    directory = Path(directory)
    rest = verify(directory, prior_score)
    if not rest.get("autonomous_stop_verified"):
        return {"verified": False, "rest": rest}
    if prior_score["measured"].get("full_body_crossing_t") is None:
        return {"verified": False, "rest": rest, "reason": "full_body_crossing_unobserved"}
    stop_time = rest["controlled_finish"]["observed_at"]
    rear_time = prior_score["measured"]["full_body_crossing_t"]
    truth = json.loads((directory / "course/truth.json").read_text())
    length, width = rest["body_size_m"]
    gate = truth["centerline"][-1]
    prior = truth["centerline"][-2]
    direction = math.atan2(gate[2]-prior[2], gate[1]-prior[1])
    c, s = math.cos(direction), math.sin(direction)
    half_width = truth["lane_width_profile_m"][-1][1] / 2 - truth["tape_width_m"] / 2
    poses = []
    with (directory / "judge/truth.csv").open() as stream:
        for row in csv.DictReader(stream):
            t = float(row["t"])
            if rear_time <= t <= stop_time:
                poses.append(tuple(float(row[key]) for key in ("t", "x", "y", "yaw")))
    rear = side = gap = math.inf
    max_gap = max((b[0]-a[0] for a,b in zip(poses, poses[1:])), default=math.inf)
    for t,x,y,yaw in poses:
        dx, dy = x-gate[1], y-gate[2]
        a, b = abs(math.cos(yaw-direction)), abs(math.sin(yaw-direction))
        rear = min(rear, c*dx+s*dy-(length*a+width*b)/2)
        side = min(side, half_width-abs(-s*dx+c*dy)-(length*b+width*a)/2)
        gap = min(gap, clearance(yaw,x,y,length,width,truth["hazards"]))
    contacts = 0
    observed = set()
    with (directory / "judge/contacts.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            stamp = event.get("stamp_ns")
            if stamp is None or not rear_time <= stamp * 1e-9 <= stop_time:
                continue
            observed.add(event["topic"])
            contacts += forbidden_contacts(event["collision_pairs"])
    checks = dict(
        trajectory_coverage=len(poses)>=2 and poses[0][0]-rear_time < .06 and stop_time-poses[-1][0] < .06 and max_gap < .06,
        rear_stays_beyond=rear>=-1e-6, body_stays_in_gate_width=side>0,
        clears_painted_and_physical_obstacles=gap>0, no_body_or_obstacle_contact=contacts==0,
        wheel_contact_streams_observed=sum("wheel" in topic or any(k in topic for k in ("front_left","front_right","rear_left","rear_right")) for topic in observed)>=2,
    )
    return dict(verified=all(checks.values()),rest=rest,runout_checks=checks,
                poses_after_rear=len(poses),runout_sim_s=stop_time-rear_time,
                worst_rear_margin_m=rear if poses else None,worst_lateral_margin_m=side if poses else None,
                minimum_hazard_margin_m=gap if poses else None,disallowed_contact_events=contacts,
                observed_contact_topics=sorted(observed))
