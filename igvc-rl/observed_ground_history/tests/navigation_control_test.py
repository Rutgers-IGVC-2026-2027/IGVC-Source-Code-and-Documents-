"""Behavioral checks for the sensor-only live controller."""

import json
import math

import numpy as np
import pytest

from finish_corridor import relative_gate
from rail_guard import RailGuard

from experiment.ground_profile import GroundProfile
from experiment.navigation import Navigator


MISSION = [(10.0, 0.0), (20.0, 0.0), (30.0, 0.0), (40.0, 0.0)]


def perceived_lane(y=0.0, yaw=0.0, hazards=None, confidence=1.0):
    return {
        "lane_heading": -yaw,
        "lane_offset_m": -y * math.cos(yaw),
        "lane_confidence": confidence,
        "lane_width_m": 3.5,
        "corridor_target_y_m": 0.0,
        "corridor_confidence": 0.0,
        "hazards": hazards or [],
    }


def test_goal_visit_needs_distinct_pose_but_paint_cannot_veto_it():
    nav = Navigator([(9.0, 0.0), (12.0, 0.0), (15.0, 0.0), (18.0, 0.0)])
    p = perceived_lane()
    assert nav.step(0.0, 0.0, 0.0, 0.0, p, [], 0.0, 0.0)[2]["mode"] == "lane_in"
    # An actual judge-radius visit must count even with adjacent paint visible.
    for i in range(15):
        nav.step(1 + i / 15, 8.3 + 0.06 * i, 0.0, 0.0, p, [], 0.0, 0.0)
    assert nav.goal_index == 1
    # Repeating one GNSS fix on a fresh controller never establishes a visit.
    fresh = Navigator([(9.0, 0.0), (12.0, 0.0), (15.0, 0.0), (18.0, 0.0)])
    fresh.step(0, 8.0, 0, 0, p, [], 0, 0)
    for i in range(20):
        fresh.step(1 + i / 15, 9.0, 0, 0, perceived_lane(confidence=0), [], 0, 0)
    assert fresh.goal_index == 0


def test_neighbor_lane_outside_judge_radius_or_wrong_heading_is_not_entrance():
    mission = [(9.0, 0.0), (12.0, 0.0), (15.0, 0.0), (18.0, 0.0)]
    for y, yaw in ((1.3, 0.0), (0.2, math.pi)):
        nav = Navigator(mission)
        nav.step(0, 0, y, yaw, perceived_lane(), [], 0, 0)
        for i in range(15):
            nav.step(1 + i / 15, 8.3 + 0.06 * i, y, yaw, perceived_lane(), [], 0, 0)
        assert nav.goal_index == 0


def test_high_confidence_neighbor_paint_yields_to_forward_judge_goal():
    mission = [(3.0, 0.7), (6.0, 0.7), (9.0, 0.7), (12.0, 0.7)]
    nav = Navigator(mission)
    nav.step(0, 0, 0, 0, perceived_lane(), [], 0, 0)
    nearby_paint = dict(perceived_lane(confidence=0.74), lane_offset_m=-0.6)
    _, w, d = nav.step(0.1, 0.1, 0, 0, nearby_paint, [], 0, 0)
    assert d["entrance_acquisition"]
    assert w > 0.0  # Turn toward judge goal, not the neighbor rail on the right.
    nav.step(1.0, 2.5, 0.5, 0, nearby_paint, [], 0, 0)
    _, _, d = nav.step(1.3, 2.72, 0.56, 0, nearby_paint, [], 0, 0)
    assert d["goal_index"] == 1


def test_short_and_late_entries_need_no_course_distance_constant():
    for entrance, weak_confidence in ((9.0, 0.0), (100.0, 0.45)):
        nav = Navigator([(entrance, 0.0), (entrance + 3, 0.0),
                         (entrance + 6, 0.0), (entrance + 9, 0.0)])
        for k in range(int((entrance + 0.5) * 15)):
            x = k / 15
            conf = 1.0 if x < entrance - 1.5 else weak_confidence
            nav.step(k / 15, x, 0, 0, perceived_lane(confidence=conf), [], 0, 0)
        assert nav.goal_index == 1


def test_early_avoidance_passes_barrel_and_stays_in_lane():
    nav = Navigator(MISSION)
    x = y = yaw = 0.0
    min_surface_gap = math.inf
    for k in range(180):
        dx, dy = 5.0 - x, -y
        hx = math.cos(yaw) * dx + math.sin(yaw) * dy
        hy = -math.sin(yaw) * dx + math.cos(yaw) * dy
        hazards = (
            [{"kind": "obstacle", "x_m": hx, "y_m": hy, "radius_m": 0.28, "confidence": 1.0}]
            if -0.5 < hx < 6.0 else []
        )
        v, w, _ = nav.step(k / 15, x, y, yaw, perceived_lane(y, yaw, hazards), [], 0, 0)
        x += v * math.cos(yaw) / 15
        y += v * math.sin(yaw) / 15
        yaw += w / 15
        min_surface_gap = min(min_surface_gap, math.hypot(5 - x, y) - 0.28)
        assert 0 <= v <= 1.2
        assert abs(w) <= 1.5
        assert abs(y) < 1.2
        if x > 7.0:
            break
    assert x > 7.0, "must not remain stopped in front of the barrel"
    assert min_surface_gap > 0.65


def test_front_scan_stops_and_bad_pose_fails_closed():
    nav = Navigator(MISSION)
    p = perceived_lane()
    v, _, _ = nav.step(0, 0, 0, 0, p, [0.55], 0.0, 0.1)
    assert v == 0.0
    assert nav.step(0.1, math.nan, 0, 0, p, [], 0, 0)[:2] == (0.0, 0.0)
    json.dumps(nav.step(0.2, 0, 0, 0, p, [], 0, 0)[2], allow_nan=False)


def test_missing_lanes_use_judge_goal_near_entrance():
    nav = Navigator([(9.0, 0.0), (12.0, 0.0), (15.0, 0.0), (18.0, 0.0)])
    p = perceived_lane(confidence=0.0)
    for i in range(110):
        x = i / 15
        nav.step(i / 15, x, -1.0, 0.0, perceived_lane(confidence=1 if x < 6.5 else 0), [], 0, 0)
    _, w, d = nav.step(110 / 15, 7.3, -1.0, 0.0, p, [], 0, 0)
    assert d["mode"] == "lane_in"
    assert w > 0.0
    assert d["distance_to_goal_m"] < 5.0


def test_far_hairpin_lane_loss_stops_and_searches_toward_visible_turn():
    nav = Navigator([(100, 0), (103, 0), (106, 0), (109, 0)])
    nav.step(0.0, 0.0, 0.0, 0.0, perceived_lane(), [], 0, 0)
    fading = perceived_lane(confidence=0.52)
    fading.update(turn_cue_rad=0.73, turn_cue_confidence=0.33)
    _, early_w, _ = nav.step(0.05, 0.05, 0.0, 0.0, fading, [], 0, 0)
    assert early_w > 0.0
    lost = perceived_lane(confidence=0)
    lost.update(turn_cue_rad=0.8, turn_cue_confidence=0.4)
    nav.step(0.1, 0.1, 0.0, 0.0, lost, [], 0, 0)
    v, w, diagnostics = nav.step(1.0, 0.3, 0.0, 0.0, lost, [], 0, 0)
    assert diagnostics["lane_searching"]
    assert v == 0.0
    assert w > 0.0


def test_weak_neighbor_rail_yields_to_compatible_entrance_goal():
    mission = [(3.71, -11.02), (7.2, -11.0), (10.7, -11.0), (14.2, -11.0)]
    nav = Navigator(mission)
    nav.step(0, -1.0, -11.4, 0, perceived_lane(), [], 0, 0)
    weak = perceived_lane(confidence=0.30)
    weak.update(lane_offset_m=-2.5, lane_heading=-0.1)
    _, w, d = nav.step(0.1, -0.9, -11.4, 0, weak, [], 0, 0)
    assert d["entrance_acquisition"]
    assert w > 0.0  # Goal is slightly north; the neighbor rail points south.
    strong = dict(weak, lane_confidence=0.9)
    _, w_strong, d_strong = nav.step(0.2, -0.8, -11.4, 0, strong, [], 0, 0)
    assert not d_strong["entrance_acquisition"]
    assert w_strong < w


def test_long_unmarked_entrance_acquisition_remains_active():
    mission = [(7.0, 0.0), (10.0, 0.0), (13.0, 0.0), (16.0, 0.0)]
    nav = Navigator(mission)
    nav.step(0, 0, 0, 0, perceived_lane(), [], 0, 0)
    for k in range(1, 250):
        x = min(6.5, 0.027 * k)
        _, _, diagnostics = nav.step(k / 15, x, 0, 0, perceived_lane(confidence=0), [], 0, 0)
        if k == 180:
            assert diagnostics["entrance_acquisition"]
            assert not diagnostics["lane_searching"]
    assert nav.goal_index == 1


def finish_navigator():
    nav = Navigator(MISSION)
    nav.goal_index = 4
    nav.mode = "lane_out"
    return nav


def gate_step(nav, stamp, x, distance=None, *, yaw=0., midpoint=0., heading=0.,
              pitch=0., camera_stamp=None, lane_offset=0.):
    camera_stamp = stamp if camera_stamp is None else camera_stamp
    p = dict(perceived_lane(yaw=yaw), finish_camera_stamp=camera_stamp,
             finish_motion_stamp=stamp, finish_motion_valid=True, lane_offset_m=lane_offset)
    if distance is not None:
        p.update(finish_confidence=.9, finish_distance_m=distance,
                 finish_midpoint_y_m=midpoint, finish_heading_rad=heading,
                 finish_projection_contract="body_ground_profile_v1", finish_pitch=pitch,
                 finish_profile_stamp=camera_stamp, lane_model=(0., 0., 0., 0., 3.5),
                 finish_profile=GroundProfile([.8, 7.], [0., 0.], 0.))
    return nav.step(stamp, x, 0., yaw, p, [], 0., 0.)


def test_finish_stripe_requires_distinct_observations_and_rear_clearance():
    nav = finish_navigator()
    for t, x, camera in [(1., 0., 1.), (1.05, 0., 1.), (1.1, .08, 1.1)]:
        assert not gate_step(nav, t, x, 2.-x, camera_stamp=camera)[2]["finish_armed"]
    assert gate_step(nav, 1.2, .16, 1.84)[2]["finish_armed"]
    assert not gate_step(nav, 2., 2.5)[2]["finished"]
    for t in [2.1, 2.17]:
        assert not gate_step(nav, t, 2.75)[2]["finished"]
    v, w, d = gate_step(nav, 2.24, 2.75)
    assert (v, w) == (0., 0.) and d["finished"]
    assert d["finish_progress_m"] >= d["finish_required_progress_m"]


def test_finish_ramp_range_error_does_not_stop_short():
    nav = finish_navigator()
    # The far stripe is outside the measured projection range.
    assert not gate_step(nav, .9, 0., 5.4, pitch=.12)[2]["finish_armed"]
    for t, x in [(1., .5), (1.1, .6), (1.2, .7)]:
        _, _, d = gate_step(nav, t, x, 5.4-x, pitch=.12)
    assert d["finish_armed"]
    assert not gate_step(nav, 2., 5.6)[2]["finished"]
    for t in [2.1, 2.17, 2.24]:
        _, _, d = gate_step(nav, t, 6.2)
    assert d["finished"]


def test_finish_midpoint_and_normal_correct_sideways_approach():
    nav = finish_navigator()
    for t, x in [(1., 0.), (1.1, .08), (1.2, .16)]:
        v, w, d = gate_step(nav, t, x, 2.-x, yaw=-.25, midpoint=.5, heading=.25)
    assert d["finish_armed"] and d["target_y_m"] > 0.
    assert w > 0. and v > 0.


@pytest.mark.parametrize("distance_to_gate", [1., 3.])
def test_finish_latch_ignores_distant_adjacent_rail_after_stripe_disappears(distance_to_gate):
    nav = finish_navigator()
    for t, x in [(1., 0.), (1.1, .08), (1.2, .16)]:
        gate_step(nav, t, x, 4.-x)
    x = 4. - distance_to_gate
    pose = (x, 0., 0.)
    v, w, diag = gate_step(nav, 2., x, lane_offset=-2.5)
    assert diag["finish_armed"]
    guard = RailGuard()
    guard.motion(2., 0., .45, wheel_stamp=2.)
    ranges = np.full(360, np.inf)
    ahead = np.linspace(1.01, 5.3, 50)
    rails = np.vstack([np.column_stack((ahead, np.full_like(ahead, side)))
                       for side in (-1.75, 1.75)])
    guard.remember(rails, pose, 2., ranges)
    gate = relative_gate(pose, nav.finish_status)
    inputs = dict(armed_finish=True, finish_gate=gate, motion_v=.45, motion_w=0.)
    linear, angular, path = guard.steer(pose, 2., v, w, [], ranges, **inputs)
    assert linear > 0 and abs(angular) < .05
    assert path["rollout_x_m"][-1] > 1.
    assert max(abs(y) for y in path["rollout_y_m"]) < .5
    assert path["minimum_gap_m"] >= .075

    # The same armed gate cannot authorize forward travel through a physical return.
    ranges[180] = .65
    linear, angular, path = guard.steer(pose, 2., v, w, [], ranges, **inputs)
    assert (linear, angular) == (0., 0.)
    assert path["stop_reason"] == "close_front_return"


def test_four_waypoints_bridge_a_lane_gap_with_noisy_position():
    mission = [(50.0, 0.0), (58.0, 2.0), (66.0, -2.0), (74.0, 0.0)]
    nav = Navigator(mission)
    x = y = yaw = 0.0
    for k in range(1800):
        confidence = 1.0 if x < 48.0 or x > 74.0 else 0.0
        p = perceived_lane(y, yaw, confidence=confidence)
        # Deterministic oscillation stands in for bounded GNSS position noise.
        measured_x = x + 0.12 * math.sin(0.37 * k)
        measured_y = y + 0.12 * math.cos(0.29 * k)
        v, w, diagnostics = nav.step(k / 15, measured_x, measured_y, yaw, p, [], 0, 0)
        x += v * math.cos(yaw) / 15
        y += v * math.sin(yaw) / 15
        yaw += w / 15
        if x > 77.0 and nav.goal_index == 4:
            break
    assert diagnostics["mode"] == "lane_out"
    assert x > 77.0
    assert abs(y) < 0.6
