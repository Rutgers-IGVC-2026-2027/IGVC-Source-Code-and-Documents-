"""Fresh benchmark contracts, baseline parity and ordinary input separation."""

import ast
import builtins
import importlib
import io
import json
import math
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from benchmark_planners import MapPlanner, registered_cloud
from benchmark_score import crossing_events, latency_metrics
from navigation import Navigator


def test_sampling_navigator_matches_frozen_baseline():
    source = subprocess.check_output(
        ["git", "show", "9c07efe:observed_ground_history/experiment/navigation.py"], text=True
    )
    module = types.ModuleType("frozen_navigator")
    exec(compile(source, "frozen_9c07efe", "exec"), module.__dict__)
    mission = [(9.0, 0.0), (12.0, 0.0), (15.0, 0.0), (18.0, 0.0)]
    old = module.Navigator(mission)
    new = Navigator(mission)
    for i in range(300):
        x = i * 0.08
        y = 0.15 * math.sin(i / 30)
        yaw = 0.04 * math.sin(i / 20)
        p = dict(
            lane_heading=-yaw,
            lane_offset_m=-y,
            lane_confidence=1.0 if i < 90 else 0.3,
            lane_width_m=4.0,
            corridor_confidence=0.0,
            hazards=[],
        )
        args = (i / 15, x, y, yaw, p, np.full(360, np.inf), -math.pi, math.pi / 180)
        assert old.step(*args) == new.step(*args)


def test_full_sampling_block_is_unchanged():
    source = subprocess.check_output(
        ["git", "show", "9c07efe:observed_ground_history/experiment/controller.py"], text=True
    )
    new = Path(__file__).resolve().parents[1] / "experiment/controller.py"
    old_ast = ast.parse(source)
    new_ast = ast.parse(new.read_text())
    live = next(x for x in new_ast.body if isinstance(x, ast.ClassDef) and x.name == "Live")
    branch = next(
        x
        for x in ast.walk(live)
        if isinstance(x, ast.If)
        and ast.unparse(x.test) == "self.planner_adapter is None"
        and any(isinstance(y, ast.Assign) and "self.nav.step" in ast.unparse(y) for y in x.body)
    )
    old_live = next(x for x in old_ast.body if isinstance(x, ast.ClassDef) and x.name == "Live")
    control = next(
        x for x in old_live.body if isinstance(x, ast.FunctionDef) and x.name == "control"
    )
    active = next(
        x
        for x in ast.walk(control)
        if isinstance(x, ast.If) and "startup_ready and len(self.s)" in ast.unparse(x.test)
    )
    start = next(
        i
        for i, x in enumerate(active.body)
        if ast.unparse(x).startswith("v, w, meta = self.nav.step")
    )
    end = next(
        i for i, x in enumerate(active.body) if ast.unparse(x).startswith("meta['ppo_shadow']")
    )
    assert [ast.dump(x, include_attributes=False) for x in branch.body] == [
        ast.dump(x, include_attributes=False) for x in active.body[start:end]
    ]


@pytest.mark.parametrize(
    "planner", ["sampling_full", "observed_astar", "astar_mppi", "cmu_observed"]
)
def test_planner_initialization_does_not_open_truth_or_subscribe_to_truth(
    tmp_path, monkeypatch, planner
):
    allowed = {"/camera/image", "/lidar/points", "/onboard/gps", "/igvc/imu", "/odom", "/clock"}
    if planner == "cmu_observed":
        allowed.add("/benchmark/cmu_path")
    subscriptions = []
    opened = []

    class Node:
        def __init__(self, *args):
            pass

        def create_subscription(self, kind, topic, callback, qos):
            assert topic in allowed, "unexpected planner input: " + topic
            subscriptions.append(topic)
            return Mock()

        def create_publisher(self, *args):
            return Mock()

        def create_timer(self, *args):
            return Mock()

    def module(name, **values):
        m = types.ModuleType(name)
        m.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, m)

    module("rclpy")
    module("rclpy.node", Node=Node)
    module("rclpy.qos", qos_profile_sensor_data=object())
    for name, classes in [
        ("geometry_msgs.msg", ["Twist", "PointStamped"]),
        ("sensor_msgs.msg", ["Image", "PointCloud2", "Imu", "NavSatFix"]),
        ("nav_msgs.msg", ["Odometry", "Path"]),
        ("rosgraph_msgs.msg", ["Clock"]),
    ]:
        module(name, **{k: type(k, (), {}) for k in classes})
    monkeypatch.delitem(sys.modules, "controller", raising=False)
    ctl = importlib.import_module("controller")
    from motion_ingress import MotionBuffer

    class Ingress:
        def __init__(self):
            self.buffer = MotionBuffer()

        def close(self):
            pass

    monkeypatch.setattr(ctl, "MotionIngress", Ingress)
    monkeypatch.setattr("finish_corridor.RolloutKernel", lambda: Mock())
    real_open = builtins.open
    real_io = io.open

    def guard(original):
        def checked(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                path = Path(path)
                opened.append(str(path))
                assert path.name not in ("truth.json", "world.sdf", "active.sdf"), (
                    "truth file input"
                )
                assert "worlds" not in path.parts and "course" not in path.parts, (
                    "private fixture input"
                )
            return original(path, *args, **kwargs)

        return checked

    monkeypatch.setattr(builtins, "open", guard(real_open))
    monkeypatch.setattr(io, "open", guard(real_io))
    from benchmark_control import make_adapter
    from mission_pairs import load_pairs

    public = tmp_path / "public-mission.json"
    public.write_text(
        json.dumps(
            dict(
                endpoints=[
                    dict(latitude_deg=42.0, longitude_deg=-83.0),
                    dict(latitude_deg=42.001, longitude_deg=-83.0),
                ],
                inner=[
                    dict(latitude_deg=42.0003, longitude_deg=-83.0),
                    dict(latitude_deg=42.0006, longitude_deg=-83.0),
                ],
            )
        )
    )
    writer = Mock()
    writer.name = str(tmp_path / "telemetry.jsonl")
    node = ctl.Live(
        load_pairs(public.read_text()),
        writer,
        tmp_path / "GO",
        planner_adapter=make_adapter(planner, 8000),
    )
    node.lane_worker.shutdown()
    assert set(subscriptions) == allowed
    assert str(public) in opened
    # Prove these spies catch accidental access, without adding a runtime security layer.
    with pytest.raises(AssertionError):
        Node().create_subscription(None, "/ground_truth/odom", None, None)
    with pytest.raises(AssertionError):
        (tmp_path / "truth.json").read_text()


def test_events_keep_crossings_and_angular_rest_separate():
    rows = [
        (0.0, -1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (2.0, 1.0, 0.0, 0.0),
        (3.0, 1.0, 0.0, 0.2),
        (4.0, 1.0, 0.0, 0.2),
        (5.1, 1.0, 0.0, 0.2),
    ]
    e = crossing_events(rows, (0, 0, 0, 3), (0.92, 0.74))
    assert e["center_crossing_t"] == pytest.approx(1.0)
    assert e["full_body_crossing_t"] == pytest.approx(1.46)
    assert e["final_rest_t"] == pytest.approx(4.0)
    r = latency_metrics(
        [
            dict(
                wall=0,
                compute_ms=20,
                state="control",
                age={"scan": 0.1},
                diag={"publish_wall": 0.02},
            ),
            dict(
                wall=1,
                compute_ms=30,
                state="control",
                age={"scan": 0.2},
                diag={"publish_wall": 1.03},
            ),
        ],
        2.0,
    )
    assert r["held_command_s"]["max"] == pytest.approx(1.01)
    assert r["sensor_receipt_age_s"]["max"] == pytest.approx(0.23)


def test_shared_astar_route_and_real_mppi_on_observed_free_space():
    o = dict(
        t=0.0,
        pose=(0.0, 0.0, 0.0),
        ranges=np.full(360, np.inf),
        paint=np.empty((0, 4)),
        scan_stamp=0.0,
        perception={"hazards": []},
        mission=[(3.0, 0.0)] * 4,
        goal_index=0,
        mode="waypoints",
        entrance_active=True,
    )
    a = MapPlanner("observed_astar")
    b = MapPlanner("astar_mppi")
    va, wa, da = a.command(o)
    vb, wb, db = b.command(o)
    assert da["route"] == db["route"] and len(da["route"]) > 1
    assert 0 < va <= 1.2 and 0 <= vb <= 1.2 and abs(wb) <= 1.5
    assert da["planner_total_ms"] >= da["follower_ms"] >= 0


def test_registered_cloud_uses_lidar_height_and_attitude():
    p = registered_cloud([[1.0, 0.0, 0.0]], (10.0, 20.0, math.pi / 2), 0.0, 0.1, 0.2)
    assert p[0, 0] == pytest.approx(10.0)
    assert p[0, 1] == pytest.approx(20 + math.cos(0.1) + 0.3 * math.sin(0.1))
    assert p[0, 2] == pytest.approx(0.5 - math.sin(0.1) + 0.3 * math.cos(0.1))


def test_observation_pose_uses_observed_motion_history():
    from benchmark_planners import observation_pose

    pose = observation_pose((10.0, 20.0, math.pi), (2.0, 3.0, math.pi / 2), (1.0, 3.0, math.pi / 2))
    assert pose == pytest.approx((10.0, 19.0, math.pi))
    assert observation_pose((0.0, 0.0, 0.0), None, None) is None


def test_coverage_and_wrong_way_do_not_disqualify_a_finish(tmp_path, monkeypatch):
    import benchmark_score as scorer

    d = tmp_path / "attempt"
    (d / "control").mkdir(parents=True)
    (d / "capture").mkdir()
    (d / "execution.json").write_text(json.dumps(dict(end_wall=3.0, status="completed")))
    (d / "start.json").write_text(json.dumps(dict(wall=0.0, clock=0.0)))
    (d / "control/telemetry.jsonl").write_text("")
    (d / "capture/contacts.jsonl").write_text("")
    (d / "capture/truth.csv").write_text(
        "t,wall,x,y,z,yaw\n0,0,-1,0,0.3,0\n1,1,0,0,0.3,0\n2,2,1,0,0.3,0\n"
    )
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps(dict(centerline=[[0, -1, 0], [1, 0, 0]], lane_width_profile_m=[[0, 6], [1, 6]]))
    )
    monkeypatch.setattr(
        scorer.course,
        "score",
        lambda *args: dict(
            clean_pass=False,
            targets_hit=4,
            speed_rule_pass=True,
            violation_counts={"barrel": 0},
            ramp_verified=True,
            route_coverage_fraction=0.01,
            wrong_way_events=999,
            first_44ft_time_s=20.0,
            first_44ft_speed_mps=0.6,
        ),
    )
    result = scorer.score(d, truth)
    assert result["status"] == "clean_finish"
    assert result["diagnostics"]["route_coverage_fraction"] == 0.01
    assert result["diagnostics"]["wrong_way_events"] == 999
    assert "route_coverage_fraction" not in result["rule_outcomes"]


def test_waiting_zero_commands_reset_the_held_command_interval():
    rows = [
        dict(wall=t, compute_ms=0, state=state, age={}, diag={"publish_wall": t})
        for t, state in [(0.0, "control"), (0.1, "waiting"), (0.2, "waiting"), (0.3, "control")]
    ]
    result = latency_metrics(rows, 0.4)
    assert result["held_command_s"]["n"] == 4
    assert result["held_command_s"]["max"] == pytest.approx(0.1)
    assert result["compute_ms"]["n"] == 2


def test_terminal_rows_can_omit_planner_time():
    row = dict(
        wall=0,
        compute_ms=1,
        state="control",
        age={},
        diag={"publish_wall": 0.001, "planner_total_ms": None},
    )
    result = latency_metrics([row], 0.1)
    assert result["planner_total_ms"]["n"] == 0
    assert result["held_command_s"]["max"] == pytest.approx(0.099)


def test_final_rest_does_not_require_a_finish_crossing():
    samples = [(0, -2, 3, 0), (1, -2, 3, 0), (2, -2, 3, 0)]
    result = crossing_events(samples, (0, 0, 0, 1), (1, 0.8))
    assert result["full_body_crossing_t"] is None
    assert result["final_rest_t"] == 1


def test_a_pause_followed_by_motion_is_not_final_rest():
    samples = [(0, -1, 0, 0), (1, 1, 0, 0), (2, 1, 0, 0), (3, 1, 0, 0), (4, 2, 0, 0)]
    assert crossing_events(samples, (0, 0, 0, 1), (1, 0.8))["final_rest_t"] is None
