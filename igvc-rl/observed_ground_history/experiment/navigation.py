"""Sensor-driven lane and judge-waypoint controller for the live Gazebo adapter.

The only global information used here is the four judge-issued ENU goals.  Pose is
the adapter's onboard GNSS/IMU/encoder estimate; perception and scan are live
sensor products.  No course geometry, route phase, or simulator pose is read.
"""

from __future__ import annotations

import math
from typing import Any
from lane_path import propose
from strong_two import StrongTwoFinishTracker
from oblique_finish import alignment_target


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def connected_approach(model, extent, target):
    """Require the segment to the target to stay inside the observed lane tube."""
    if model is None or extent is None or len(model) != 5:
        return False
    if not all(math.isfinite(v) for v in (*model, extent, *target)):
        return False
    if extent < 0.4 or target[0] < 0.0:
        return False
    from lane_memory import _paths
    import numpy as np
    stations = np.linspace(0., extent, 1 + math.ceil(extent/.20))
    cx, cy, nx, ny = (a[0] for a in _paths(np.asarray([model]), stations))
    fractions = np.linspace(0., 1., 1 + math.ceil(math.hypot(*target)/.20))
    dx = fractions[:, None]*target[0]-cx
    dy = fractions[:, None]*target[1]-cy
    near = np.argmin(dx*dx+dy*dy, axis=1)
    rows = np.arange(len(near))
    lateral = abs(dx[rows,near]*nx[near]+dy[rows,near]*ny[near])
    forward = dx[rows,near]*ny[near]-dy[rows,near]*nx[near]
    # Half-diagonal of body plus paint clearance, independent of yaw.
    return bool(np.all(lateral < model[4]/2-math.hypot(.46,.37)-.055)
                and np.all(abs(forward) <= .21) and np.all(np.diff(near) >= 0))


class Navigator:
    """Persistent 15 Hz controller; wait for sensor-derived roles when mission is None."""

    def __init__(self, mission: list[tuple[float, float]] | None) -> None:
        self.mission = None
        self._unordered_inner = False
        self.mission_events = []
        if mission is not None:
            self.set_mission(mission)
        self._visit_fixes = []
        self.entrance_active = False
        self.goal_index = 0
        self.mode = "lane_in"
        self._goal_evidence_origin: tuple[float, float, float] | None = None
        self._entrance_visited_at: float | None = None
        self._entrance_acquisition_latched = False
        self._lane_seen_at: float | None = None
        self._lane_lost_pose: tuple[float, float, float] | None = None
        self._search_direction = 1
        self._last_time: float | None = None
        self._last_v = 0.0
        self._last_w = 0.0
        self._lane_path_offset=0.
        self._last_avoid_y = 0.0
        self._blocked_since = None
        self._bypass_heading = None
        self._bypass_anchor = None
        self._avoid_track: tuple[float, float, int] | None = None
        self._lane_heading_world: float | None = None
        self._stable_lane_heading_world: float | None = None
        self._last_lane_turn = 0
        self._lane_lost_since: float | None = None
        self._lane_weak_since: float | None = None
        self._exit_reached_at: float | None = None
        self._exit_reached_pose: tuple[float, float] | None = None
        self._finish_candidate: tuple[float, float, float, float, float] | None = None
        self._finish_stripe_world: tuple[float, float] | None = None
        self._finish_heading_world: float | None = None
        self._finish_required_progress_m = 0.62
        self._finish_cross_origin: tuple[float, float, float] | None = None
        self.finished = False
        self.finish_tracker = StrongTwoFinishTracker()
        self.finish_status = {}

    def set_mission(self, mission, *, unordered_inner=False):
        if self.mission is not None or getattr(self,'goal_index',0)!=0:
            raise ValueError('mission can be assigned only once before progress')
        if len(mission)!=4 or any(len(goal)!=2 for goal in mission):
            raise ValueError('resolved mission needs four ENU goals')
        goals=[(_finite(x,math.nan),_finite(y,math.nan)) for x,y in mission]
        if any(not all(map(math.isfinite,goal)) for goal in goals):raise ValueError('invalid resolved mission')
        self.mission=goals
        self._unordered_inner=bool(unordered_inner)

    def set_approach(self, mission, fresh_fix_stamp):
        if self.goal_index != 0:
            return
        if self.entrance_active and self.mission != mission:
            raise ValueError('active entrance may not be replaced')
        self._entrance_fix_stamp = fresh_fix_stamp
        if self.mission != mission:
            self.mission = None
            self.set_mission(mission, unordered_inner=True)
            self._goal_evidence_origin = None
            self._entrance_acquisition_latched = False
            self._certified_approach = None
            self._visit_fixes = []
            self._approach_connected = False

    def observe_approach(self, t, pose, model, extent, open_segment=None):
        if self.goal_index or self.mission is None:
            return
        x,y,yaw = pose
        dx,dy = self.mission[0][0]-x,self.mission[0][1]-y
        c,s = math.cos(yaw),math.sin(yaw)
        local = (c*dx+s*dy, -s*dx+c*dy)
        observed = model is not None and extent is not None and extent >= max(.4, math.hypot(*local)-.20)
        supported_lane = observed and connected_approach(model,extent,local)
        # A gate may lie in the unmarked apron past the visible boundaries.
        # Only leave lane guidance along observed free ground, facing into the
        # section, with the last observed direction agreeing with the approach.
        incoming = self._stable_lane_heading_world
        first = self.mission[1]
        section = math.atan2(first[1]-self.mission[0][1], first[0]-self.mission[0][0])
        visibility = None
        if (not observed and incoming is not None and open_segment is not None
                and math.cos(section-incoming)>0 and math.cos(yaw-incoming)>0):
            visibility = open_segment(local)
        if observed or visibility is not None:
            self._approach_connected = supported_lane or visibility is True
            if self._approach_connected:
                self._certified_approach = (t,x,y,dx,dy)
            else:
                self._certified_approach = None
        else:
            last = self._certified_approach
            self._approach_connected = False
            if last is not None:
                at,ox,oy,ex,ey = last
                length = max(.01,math.hypot(ex,ey))
                along = ((x-ox)*ex+(y-oy)*ey)/length
                sideways = abs((x-ox)*ey-(y-oy)*ex)/length
                self._approach_connected = 0 <= t-at <= 3. and -.15 <= along <= length+.15 and sideways <= .37

        if self._approach_connected and not self.entrance_active:
            self.entrance_active = True
            self.mission_events.append(dict(event='entrance_pursuit_started', t=t,
                                            entrance=self.mission[0]))

    def _advance_goals(self, t: float, x: float, y: float, yaw: float) -> None:
        if self.mission is None or self.goal_index >= 4:
            return
        if self._unordered_inner and self.goal_index==1:
            first,other=self.mission[1],self.mission[2]
            if math.hypot(x-other[0],y-other[1])<=.68 and math.hypot(x-first[0],y-first[1])>.68:
                self.mission[1],self.mission[2]=other,first
                self._goal_evidence_origin=None
                self._visit_fixes=[]
                self.mission_events.append(dict(event='visited_other_inner_first',t=t,derived_order=list(self.mission)))
        gx, gy = self.mission[self.goal_index]
        distance = math.hypot(gx - x, gy - y)
        # Judge radius is 1.0 m. Keep a 5 cm localization margin while
        # requiring three independently stamped GNSS fixes and fused pose.
        radius = 0.95 if self.goal_index == 0 else 0.68
        if hasattr(self, '_visit_fix'):
            stamp, raw = self._visit_fix
            if self.goal_index == 0 and not self.entrance_active:
                self._visit_fixes = []
                return
            if stamp is None or raw is None or not -.04 <= t-stamp <= .25:
                self._visit_fixes = []
                return
            if self._visit_fixes and stamp == self._visit_fixes[-1]:
                return
            if self._visit_fixes and not 0 < stamp-self._visit_fixes[-1] <= .35:
                self._visit_fixes = []
            if distance > radius or math.dist(raw, (gx,gy)) > radius:
                self._visit_fixes = []
                return
            self._visit_fixes.append(stamp)
            if len(self._visit_fixes)<3:
                return
            if self._visit_fixes[-1]-self._visit_fixes[0] < .12:
                return
            self._visit_fixes = []
            accepted = True
        elif self.goal_index == 0:
            next_x, next_y = self.mission[1]
            expected_heading = math.atan2(next_y - gy, next_x - gx)
            eligible = abs(_wrap(expected_heading - yaw)) < 0.9
        else:
            eligible = True
        if not hasattr(self, '_visit_fix'):
            accepted = False
            if eligible and distance <= radius:
                if self._goal_evidence_origin is None:
                    self._goal_evidence_origin = (t, x, y)
                else:
                    origin_t, origin_x, origin_y = self._goal_evidence_origin
                    accepted = (
                        t - origin_t >= 0.12
                        and math.hypot(x - origin_x, y - origin_y) >= 0.18
                    )
            elif distance > 1.0 or not eligible:
                self._goal_evidence_origin = None
        if self.goal_index == 0:
            # The judge-issued target is authoritative once independent pose
            # movement confirms a visit in the correct travel direction.
            # Paint on a neighboring swath cannot veto a physical gate visit.
            if not accepted:
                return
            self._entrance_visited_at = t
            self.mission_events.append(dict(event='entrance_visited', t=t, entrance=self.mission[0]))
        elif not accepted:
            return
        self._goal_evidence_origin = None
        self.goal_index += 1
        if self.goal_index == 1:
            self.mode = "waypoints"
        elif self.goal_index == 4:
            self.mode = "lane_out"
            self._exit_reached_at = t
            self._exit_reached_pose = (x, y)
            previous, exit_goal = self.mission[2], self.mission[3]
            self._lane_heading_world = math.atan2(
                exit_goal[1] - previous[1], exit_goal[0] - previous[0]
            )

    @staticmethod
    def _scan_points(ranges: Any, angle_min: float, angle_increment: float) -> list[tuple[float, float]]:
        if ranges is None or not math.isfinite(angle_min) or not math.isfinite(angle_increment):
            return []
        if angle_increment == 0:
            return []
        points = []
        try:
            n = len(ranges)
        except TypeError:
            return []
        stride = max(1, n // 180)
        for i in range(0, n, stride):
            distance = _finite(ranges[i], math.inf)
            if not 0.12 < distance < 5.5:
                continue
            angle = angle_min + i * angle_increment
            if abs(_wrap(angle)) > 1.7:
                continue
            points.append((distance * math.cos(angle), distance * math.sin(angle)))
        return points

    @staticmethod
    def _path_clearance(
        lateral: float,
        lookahead: float,
        hazards: list[tuple[float, float, float]],
        scan_points: list[tuple[float, float]],
    ) -> tuple[float, float]:
        """Minimum signed clearance and first path collision distance."""
        curvature = 2.0 * lateral / max(lookahead * lookahead, 0.25)
        clearance = math.inf
        collision_at = math.inf
        for j in range(1, 19):
            arc = 0.25 * j
            theta = curvature * arc
            if abs(curvature) < 1e-5:
                px, py = arc, 0.5 * curvature * arc * arc
            else:
                px = math.sin(theta) / curvature
                py = (1.0 - math.cos(theta)) / curvature
            for hx, hy, inflated in hazards:
                if hx < -0.5 or hx > 5.5:
                    continue
                gap = math.hypot(hx - px, hy - py) - inflated
                clearance = min(clearance, gap)
                if gap < 0 and collision_at == math.inf:
                    collision_at = arc
            for sx, sy in scan_points:
                if sx < -0.2 or sx > 5.5:
                    continue
                gap = math.hypot(sx - px, sy - py) - 0.55
                clearance = min(clearance, gap)
                if gap < 0 and collision_at == math.inf:
                    collision_at = arc
        return clearance, collision_at

    def step(
        self,
        t: float,
        x: float,
        y: float,
        yaw: float,
        perception: dict[str, Any],
        scan_ranges: Any,
        scan_angle_min: float,
        scan_angle_increment: float,
        *, observe_only: bool = False,
    ) -> tuple[float, float, dict[str, Any]]:
        """Return bounded body speed, yaw rate, and inspectable control diagnostics."""
        t = _finite(t, math.nan)
        x, y, yaw = (_finite(value, math.nan) for value in (x, y, yaw))
        if not all(math.isfinite(value) for value in (t, x, y, yaw)):
            return 0.0, 0.0, {"mode": self.mode, "reason": "invalid_pose_or_time"}
        p = perception if isinstance(perception, dict) else {}
        dt = 1 / 15 if self._last_time is None else _clip(t - self._last_time, 0.0, 0.3)
        self._last_time = t

        lane_conf = _clip(_finite(p.get("lane_confidence")), 0.0, 1.0)
        corridor_conf = _clip(_finite(p.get("corridor_confidence")), 0.0, 1.0)
        lane_offset = _finite(p.get("lane_offset_m"))
        lane_heading = _clip(_finite(p.get("lane_heading")), -1.2, 1.2)
        if lane_conf > 0.4 and self._lane_lost_since is None:
            self._lane_heading_world = _wrap(yaw + lane_heading)
        if lane_conf > 0.6:
            self._lane_heading_world = _wrap(yaw + lane_heading)
            self._stable_lane_heading_world = self._lane_heading_world
            self._lane_lost_since = None
            self._lane_lost_pose = None
            if abs(lane_heading) > 0.07:
                self._last_lane_turn = 1 if lane_heading > 0 else -1
            self._lane_seen_at = t
            self._entrance_acquisition_latched = False
            self._lane_weak_since = None
        elif lane_conf < 0.55 and self._lane_weak_since is None:
            self._lane_weak_since = t
        if lane_conf < 0.4 and self._lane_lost_since is None:
            self._lane_lost_since = t
            self._lane_lost_pose = (x, y, yaw)
            if self._last_lane_turn:
                self._search_direction = self._last_lane_turn
            else:
                self._search_direction = 1 if self._last_w > 0.05 else -1
        turn_cue = _finite(p.get("turn_cue_rad"))
        turn_cue_conf = _clip(_finite(p.get("turn_cue_confidence")), 0.0, 1.0)
        if turn_cue_conf > 0.25 and abs(turn_cue) > 0.15:
            cue_side = 1 if turn_cue > 0 else -1
            if self._lane_lost_since is None or self._last_lane_turn == 0:
                self._last_lane_turn = cue_side
            if (
                self._lane_lost_since is not None and t - self._lane_lost_since < 2.0
                and cue_side == self._last_lane_turn
            ):
                self._search_direction = cue_side
        self._advance_goals(t, x, y, yaw)
        if self.finished:
            self._last_v = self._last_w = 0.0
            return 0.0, 0.0, {"mode": "finished", "goal_index": 4, "finished": True}

        finish_confidence = _clip(_finite(p.get("finish_confidence")), 0.0, 1.0)
        finish_distance = _finite(p.get("finish_distance_m"), math.nan)
        finish_midpoint_y = _finite(p.get("finish_midpoint_y_m"), math.nan)
        finish_heading = _finite(p.get("finish_heading_rad"), math.nan)
        live_stripe = finish_confidence >= 0.65 and 0.15 < finish_distance < 6.0
        if not math.isfinite(finish_midpoint_y):
            finish_midpoint_y = 0.0
        raw_finish = p.get("finish_raw", p)
        camera_stamp = p.get("finish_camera_stamp")
        eligible_finish = (
            self.mode == "lane_out" and self.goal_index >= 4
            and camera_stamp is not None
        )
        self.finish_status = self.finish_tracker.update(
            t, camera_stamp, (x, y, yaw), raw_finish, p.get("lane_model"),
            _finite(p.get("finish_pitch")), eligible=eligible_finish, strong_pair=p.get("strong_finish_pair"),
            ground_profile=p.get("finish_profile"),
            body_roll=_finite(p.get("finish_body_roll")),
            profile_stamp=p.get("finish_profile_stamp"),
            motion_stamp=p.get("finish_motion_stamp"),motion_valid=bool(p.get("finish_motion_valid",False)),
        )
        finish_progress = self.finish_status.get("progress_m")
        if self.finish_status.get("armed"):
            self._finish_stripe_world = tuple(self.finish_status["point_world"])
            self._finish_heading_world = self.finish_status["normal_world"]
            self._finish_required_progress_m = self.finish_status["required_progress_m"]
        else:
            self._finish_stripe_world = None
            self._finish_heading_world = None
        # A current rejected/inconsistent cue cannot steer the stored plane.
        live_stripe = bool(self.finish_status.get("observation_accepted"))
        if live_stripe:
            finish_distance = self.finish_status["accepted_distance_m"]
            finish_midpoint_y = self.finish_status["accepted_midpoint_y_m"]
            finish_heading = self.finish_status["accepted_heading_rad"]
        if self.finish_status.get("stop"):
            self.finished = bool(self.finish_status.get("finished"))
            if self.finished:
                self.mode = "finished"
            self._last_v = self._last_w = 0.0
            return 0.0, 0.0, {
                "mode": self.mode, "goal_index": self.goal_index,
                "finished": self.finished, "finish_stop": True,
                "finish_armed": bool(self.finish_status.get("armed")),
                "finish_progress_m": finish_progress,
                "finish_required_progress_m": self.finish_status.get("required_progress_m"),
                "finish_tracker": dict(self.finish_status),
            }

        if observe_only:
            return 0.0, 0.0, dict(mode=self.mode, goal_index=self.goal_index,
                                  finished=self.finished, finish_armed=bool(self.finish_status.get("armed")))

        distance_to_goal = math.inf
        goal_bearing = 0.0
        if self.goal_index < 4 and self.mission is not None:
            gx, gy = self.mission[self.goal_index]
            dx, dy = gx - x, gy - y
            distance_to_goal = math.hypot(dx, dy)
            goal_bearing = _wrap(math.atan2(dy, dx) - yaw)

        entrance_acquisition = False
        if self.mode == "lane_in" and distance_to_goal < 7.5 and self._stable_lane_heading_world is not None:
            entrance, interior = self.mission[0], self.mission[1]
            goal_section_heading = math.atan2(interior[1] - entrance[1], interior[0] - entrance[0])
            goal_local_x = distance_to_goal * math.cos(goal_bearing)
            goal_local_y = distance_to_goal * math.sin(goal_bearing)
            aligned = abs(_wrap(goal_section_heading - self._stable_lane_heading_world)) < 0.8
            weak_open = lane_conf < 0.55 and abs(goal_bearing) < 0.9
            corridor_visit = (
                lane_conf >= 0.55 and distance_to_goal < 4.0
                and goal_local_x > -0.4
                and abs(goal_local_y) < 1.25 + 0.15 * max(goal_local_x, 0.0)
            )
            entrance_acquisition = (
                self._lane_seen_at is not None
                and (t - self._lane_seen_at < 12.0 or self._entrance_acquisition_latched)
                and aligned and (weak_open or corridor_visit)
            )
            if entrance_acquisition:
                self._entrance_acquisition_latched = True

        if (self.mode == 'lane_in' and hasattr(self, '_entrance_fix_stamp')
                and distance_to_goal <= 7.5 and abs(goal_bearing) < 1.4):
            entrance_acquisition = self._approach_connected
        # Once independently connected approach evidence launched pursuit,
        # keep guiding to the nearby judge gate through a temporary loss of
        # paint. The current scan and registered paint guard still constrain
        # every proposed movement.
        if (self.mode == 'lane_in' and self.goal_index == 0 and
                self.entrance_active and distance_to_goal <= 2.5):
            entrance_acquisition = True
        elif hasattr(self, '_approach_connected') and not self._approach_connected:
            entrance_acquisition = False
        lookahead = 2.2
        lane_target = lane_offset + lookahead * math.tan(lane_heading)
        if corridor_conf > 0.3:
            corridor_target = _finite(p.get("corridor_target_y_m"), lane_target)
            lane_target = (1 - corridor_conf) * lane_target + corridor_conf * corridor_target
        if self.mode == "waypoints" and distance_to_goal < math.inf:
            desired_y = _clip(lookahead * math.sin(goal_bearing), -2.0, 2.0)
        elif entrance_acquisition:
            goal_target = _clip(lookahead * math.sin(goal_bearing), -2.0, 2.0)
            guide_weight = (
                _clip((0.65 - lane_conf) / 0.3, 0.4, 1.0)
                if lane_conf < 0.55 else _clip(1.25 - 0.2 * distance_to_goal, 0.5, 1.0)
            )
            if distance_to_goal < 2.0:
                guide_weight = max(guide_weight, .8)
            desired_y = (1.0 - guide_weight) * lane_target + guide_weight * goal_target
        elif self.mode == "lane_in" and lane_conf < 0.25:
            remembered_error = (
                _wrap(self._lane_heading_world - yaw)
                if self._lane_heading_world is not None else 0.0
            )
            desired_y = lookahead * math.tan(_clip(remembered_error, -0.7, 0.7))
        elif self.mode == "lane_out" and lane_conf < 0.25:
            # Drive in the last observed lane heading while paint is reacquired.
            remembered_error = (
                _wrap(self._lane_heading_world - yaw)
                if self._lane_heading_world is not None else 0.0
            )
            desired_y = lookahead * math.tan(_clip(remembered_error, -0.7, 0.7))
        else:
            desired_y = lane_target
        # A distant stripe observed over a ramp can project outside the
        # drivable lane. Follow the live corridor and avoid its hazards until
        # the observed gate is near, or its longitudinal rails actually end.
        use_finish_heading = (self._finish_heading_world is not None and
            (lane_conf < .58 or (finish_progress is not None and finish_progress > -1.35)))
        if use_finish_heading and live_stripe:
            stripe_y_target = finish_midpoint_y * lookahead / max(finish_distance, lookahead)
            if math.isfinite(finish_heading):
                stripe_y_target += 0.45 * lookahead * math.sin(
                    _clip(finish_heading, -0.9, 0.9)
                )
            stripe_weight = _clip(1.1 - finish_distance / 10.0, 0.55, 0.85)
            if abs(lane_target - stripe_y_target) > 0.8:
                desired_y = stripe_y_target
            else:
                desired_y = (1.0 - stripe_weight) * lane_target + stripe_weight * stripe_y_target
        elif use_finish_heading:
            heading_error = _wrap(self._finish_heading_world - yaw)
            stripe_x, stripe_y = self._finish_stripe_world
            center_offset = (
                -math.sin(self._finish_heading_world) * (stripe_x - x)
                + math.cos(self._finish_heading_world) * (stripe_y - y)
            )
            centerline_target = _clip(center_offset, -1.5, 1.5) + lookahead * math.sin(
                _clip(heading_error, -0.8, 0.8)
            )
            desired_y = (
                0.8 * centerline_target + 0.2 * lane_target
                if lane_conf > 0.65 and abs(lane_target - centerline_target) < 0.7
                else centerline_target
            )
        if (
            self.mode != "waypoints" and turn_cue_conf > 0.25 and abs(turn_cue) > 0.15
            and not entrance_acquisition and self._finish_heading_world is None
        ):
            # A low-confidence curved paint fragment cannot define a drivable
            # center, but its turn direction can bend the pursuit target before
            # both rails leave the camera.  Weight falls as lane confidence rises.
            cue_target = lookahead * math.sin(_clip(turn_cue, -1.1, 1.1))
            cue_weight = _clip(3.0 * (0.9 - lane_conf) * turn_cue_conf, 0.0, 0.75)
            desired_y = (1.0 - cue_weight) * desired_y + cue_weight * cue_target

        # This proposal precedes every existing corridor/path/obstacle and brake
        # constraint. It neither changes finish eligibility nor arms the tracker.
        if self.mode == 'lane_out' and self.goal_index >= 4 and self._finish_stripe_world is None:
            finish_target=alignment_target(p.get('finish_alignment',{}),lookahead)
            if finish_target is not None:
                desired_y=.65*finish_target+.35*desired_y
        exit_heading_error = p.get("exit_heading_error")
        if exit_heading_error is not None:
            desired_y = lookahead * math.sin(_clip(float(exit_heading_error),-.8,.8))
        width = _clip(_finite(p.get("lane_width_m"), 3.5), 2.0, 6.0)
        if self.mode != "waypoints" and lane_conf > 0.3 and not entrance_acquisition and not use_finish_heading:
            center_at_lookahead = lane_offset + lookahead * math.tan(lane_heading)
            lateral_limit = max(0.35, width / 2 - 0.58)
            lo, hi = center_at_lookahead - lateral_limit, center_at_lookahead + lateral_limit
        else:
            lo, hi = -1.65, 1.65
        lo, hi = max(-2.0, lo), min(2.0, hi)
        if lo > hi:
            lo, hi = -0.4, 0.4
        desired_y = _clip(desired_y, lo, hi)

        hazards: list[tuple[float, float, float]] = []
        for hazard in p.get("hazards", []):
            if not isinstance(hazard, dict) or _finite(hazard.get("confidence"), 1.0) < 0.25:
                continue
            hx = _finite(hazard.get("x_m"), math.nan)
            hy = _finite(hazard.get("y_m"), math.nan)
            radius = _clip(_finite(hazard.get("radius_m"), 0.3), 0.1, 1.5)
            if math.isfinite(hx) and math.isfinite(hy):
                hazards.append((hx, hy, radius + 0.56))
        scan_points = self._scan_points(scan_ranges, scan_angle_min, scan_angle_increment)

        # Choose a passing side while the obstacle is still several metres
        # ahead.  Tracking its estimated world position avoids left/right
        # oscillation as image and scan estimates jitter from frame to frame.
        relevant = [h for h in hazards if 0.0 < h[0] < 5.5 and abs(h[1]) < 1.8]
        if relevant:
            hx, hy, inflated = min(relevant, key=lambda h: h[0])
            wx = x + math.cos(yaw) * hx - math.sin(yaw) * hy
            wy = y + math.sin(yaw) * hx + math.cos(yaw) * hy
            if self._avoid_track is not None and math.hypot(wx - self._avoid_track[0], wy - self._avoid_track[1]) < 1.0:
                side = self._avoid_track[2]
            else:
                # Prefer the larger free side of the perceived lane.
                reference_y = desired_y if self.mode == "waypoints" else lane_offset
                side = -1 if hy >= reference_y else 1
            self._avoid_track = (wx, wy, side)
            avoidance_y = hy + side * (inflated + 0.15)
            # Only pull away when the direct desired route intersects the
            # inflated obstacle; otherwise retain the goal/lane path.
            if abs(desired_y - hy) < inflated + 0.2:
                desired_y = _clip(avoidance_y, lo, hi)

        candidate_set = [desired_y, self._last_avoid_y, 0.0]
        candidate_set += [lo + i * (hi - lo) / 16 for i in range(17)]
        best_y = desired_y
        best_score = -math.inf
        best_clearance = math.inf
        best_collision = math.inf
        for candidate in candidate_set:
            candidate = _clip(candidate, lo, hi)
            clearance, collision = self._path_clearance(candidate, lookahead, hazards, scan_points)
            # Preserve a stable side around obstacles; favor progress and the
            # perceived corridor when multiple paths have adequate clearance.
            collision_penalty = 100.0 if collision < 3.0 else 15.0 if collision < 4.5 else 0.0
            score = -collision_penalty - 1.5 * abs(candidate - desired_y)
            score -= 0.45 * abs(candidate - self._last_avoid_y) + .25 * abs(candidate)
            score += 7.0 * _clip(clearance, -1.0, 0.35)
            if relevant and (candidate - hy) * self._avoid_track[2] < 0:
                score -= 1.0
            if score > best_score:
                best_score, best_y = score, candidate
                best_clearance, best_collision = clearance, collision
        self._last_avoid_y = best_y

        curvature = 2.0 * best_y / (lookahead * lookahead)
        # The pursuit target already contains lane heading.  Adding a second
        # heading regulator would cancel the lateral command while passing a
        # barrel and make the robot stop in front of it.
        target_w = _clip(1.15 * curvature, -1.5, 1.5)
        if self.mode == "waypoints" and abs(goal_bearing) > 0.8:
            target_w = _clip(1.2 * goal_bearing, -1.5, 1.5)

        speed = 0.95 if self.mode != "waypoints" else 0.85
        speed *= _clip(1.0 - 0.38 * abs(target_w), 0.38, 1.0)
        if self.mode != "waypoints" and lane_conf < 0.65 and self._finish_stripe_world is None:
            speed = min(speed, 0.35 + 0.7 * lane_conf)
        lost_duration = t - self._lane_lost_since if self._lane_lost_since is not None else 0.0
        entrance_approach = (
            entrance_acquisition
        )
        reentry_window = (
            self.mode == "lane_out" and self._exit_reached_pose is not None
            and self._exit_reached_at is not None and t - self._exit_reached_at < 6.0
            and math.hypot(x - self._exit_reached_pose[0], y - self._exit_reached_pose[1]) < 2.0
        )
        searching = (
            exit_heading_error is None and lane_conf < 0.4 and self.mode != "waypoints"
            and not entrance_approach and not reentry_window
            and self._finish_stripe_world is None
        )
        if searching:
            # A paint outage on a hairpin is not permission to keep driving
            # straight.  Allow a short controlled coast, then sweep in place
            # around the last observed lane heading until perception recovers.
            lost_x, lost_y, lost_yaw = self._lane_lost_pose or (x, y, yaw)
            blind_displacement = math.hypot(x - lost_x, y - lost_y)
            if lost_duration < 0.6 and blind_displacement < 0.35:
                speed = min(speed, 0.22)
            else:
                speed = 0.0
                sweep = _wrap(yaw - lost_yaw)
                if sweep * self._search_direction > 1.4:
                    self._search_direction *= -1
                target_w = 0.48 * self._search_direction
        elif lane_conf < 0.4 and self.mode != "waypoints":
            speed = min(speed, 0.45)
        if self._finish_stripe_world is not None:
            speed = min(speed, 0.5)
        if self.mode == "waypoints":
            speed = min(speed, max(0.16, 0.55 * distance_to_goal))
            if abs(goal_bearing) > 1.25:
                speed = 0.0
                target_w = _clip(1.6 * goal_bearing, -1.5, 1.5)
        entrance_pivot_request = False
        if entrance_acquisition and distance_to_goal < 3.0:
            speed = min(speed, max(0.25, 0.45 * distance_to_goal))
        if entrance_acquisition and distance_to_goal < 1.5:
            speed = min(speed, max(.16, .32 * distance_to_goal))
            if abs(goal_bearing) > 1.55:
                # The target has reached the side/behind the body. Reorient
                # under the normal paint/LiDAR pivot guard before translating.
                speed = 0.0
                target_w = _clip(.8 * goal_bearing, -.6, .6)
                entrance_pivot_request = True
        if p.get("crossing_cue"):
            speed = min(speed, 0.45)
        if p.get("stop_cue"):
            speed = 0.0
            target_w = 0.0

        # Front scan is a last-resort physical stop.  The predicted path also
        # brakes ahead of a collision rather than waiting for contact.
        sector = p.get("scan_free_distance_m")
        front = _finite(sector.get("center"), math.inf) if isinstance(sector, dict) else math.inf
        if scan_points:
            front = min(front, *(math.hypot(px, py) for px, py in scan_points if px > 0 and abs(py) < 0.5)) if any(px > 0 and abs(py) < 0.5 for px, py in scan_points) else front
        if front < 0.72 or best_collision < 0.9:
            speed = 0.0
        elif front < 2.0:
            speed = min(speed, max(0.12, 0.55 * (front - 0.72)))
        if best_collision < math.inf:
            speed = min(speed, max(0.0, 0.48 * (best_collision - 0.7)))

        lane_path = None
        lane_path_abstention = None
        near_paint = any(o.get("kind")=="pothole" and -.45 < o["x_m"] < 5.3 and abs(o["y_m"]) < 2.1 for o in p.get("hazards",[]))
        if (near_paint and p.get("lane_model") is not None and lane_conf>=.58 and self.mode!="waypoints"
                and not entrance_acquisition and not searching and exit_heading_error is None
                and not use_finish_heading and not p.get("stop_cue")):
            proposal=propose(p["lane_model"],p.get("hazards",[]),self._lane_path_offset)
            support=p.get('lane_live_support')
            model=p['lane_model']
            near_side=0 if model[1]<0 else 1
            near_side_unobserved=(isinstance(support,(tuple,list)) and len(support)==2
                                  and _finite(support[near_side],math.inf)<.5)
            if (proposal and proposal.get('origin_lane_veto_recoverable')
                    and proposal['free']<=0 and near_side_unobserved
                    and _finite(p.get('raw_lane_confidence'),1.)<.45
                    and _finite(p.get('lane_paired_extent_m'),math.inf)<.4):
                # The only immediate veto came from an inferred rail across
                # the common starting footprint. Let the ordinary current
                # LiDAR/hazard planner propose motion, then the registered
                # observed-paint guard remains the final marked-lane veto.
                lane_path_abstention='unobserved_near_rail_at_origin'
            else:
                lane_path=proposal
            if lane_path:
                self._lane_path_offset=lane_path["offset"]
                curve=lane_path["k"]
                speed=min(.50 if self._finish_stripe_world is not None else .94,math.sqrt(.55/max(.03,abs(curve))))
                speed=min(speed,math.sqrt(max(0,1.5*(lane_path["free"]-.65))))
                if front<.72:
                    speed=0.
                elif front<1.5:
                    speed=min(speed,max(.12,.6*(front-.65)))
                target_w=_clip(speed*curve,-1.25,1.25)
                best_collision=lane_path["free"]
                best_clearance=lane_path["clearance"]
        # A close drum on a curve can block every forward arc. Choose one
        # pivot direction from the observed return and keep it through the turn.
        close_discs = [(obj["x_m"],obj["y_m"]) for obj in p.get("hazards",[])
                       if obj.get("kind")=="pothole" and .45<obj["x_m"]<2.1 and abs(obj["y_m"])<1]
        blocked_by_drum = best_collision < .9 and ((.67 < front < 1.6 and bool(scan_points)) or bool(close_discs))
        if self._bypass_heading is None:
            if blocked_by_drum:
                if self._blocked_since is None:
                    self._blocked_since = t
                elif t - self._blocked_since > .6:
                    ahead = [(ax,ay) for ax,ay in scan_points if 0 < ax < 1.7 and abs(ay) < .8]
                    ahead.extend(close_discs)
                    if ahead:
                        nearest = min(ahead,key=lambda point: math.hypot(*point))
                        side = -1 if nearest[1] > 0 else 1
                        if abs(nearest[1]) < .12 and self._avoid_track is not None:
                            side = self._avoid_track[2]
                        self._bypass_heading = _wrap(yaw + side * .92)
                        self._bypass_anchor = (x,y,t)
            else:
                self._blocked_since = None
        if self._bypass_heading is not None and not p.get("stop_cue"):
            bx,by,bt = self._bypass_anchor
            delta = _wrap(self._bypass_heading - yaw)
            if math.hypot(x-bx,y-by) > .95 or t-bt>6:
                self._bypass_heading = None
                self._blocked_since = None
            elif abs(delta) > .12:
                speed = 0.
                target_w = _clip(1.8*delta,-.85,.85)
            elif best_collision >= .9 and front > .78:
                speed = min(speed,.34)
                target_w = _clip(.55*target_w+.9*delta,-.55,.55)

        # Command smoothing prevents abrupt wheel reversals but never delays a
        # stop requested by perception or clearance.
        if speed > self._last_v:
            speed = min(speed, self._last_v + 0.9 * dt)
        target_w = _clip(target_w, self._last_w - 3.5 * dt, self._last_w + 3.5 * dt)
        speed = _clip(speed, 0.0, 1.2)
        self._last_v, self._last_w = speed, target_w
        diagnostics = {
            "mode": self.mode,
            "goal_index": self.goal_index,
            "distance_to_goal_m": distance_to_goal if self.goal_index < 4 and math.isfinite(distance_to_goal) else None,
            "entrance_visit_recent": (
                self._entrance_visited_at is not None and t - self._entrance_visited_at < 6.0
            ),
            "lane_lost_s": (t - self._lane_lost_since) if self._lane_lost_since is not None else 0.0,
            "lane_weak_s": (t - self._lane_weak_since) if self._lane_weak_since is not None else 0.0,
            "lane_searching": searching,
            "entrance_acquisition": entrance_acquisition,
            "entrance_pivot_request": entrance_pivot_request,
            "finish_armed": self._finish_stripe_world is not None,
            "finish_tracker": dict(self.finish_status),
            "finish_confidence": finish_confidence,
            "finish_progress_m": finish_progress,
            "finish_required_progress_m": (
                self._finish_required_progress_m if self._finish_stripe_world is not None else None
            ),
            "finished": False,
            "lane_confidence": lane_conf,
            "turn_cue_rad": turn_cue,
            "turn_cue_confidence": turn_cue_conf,
            "target_y_m": best_y,
            "desired_y_m": desired_y,
            "clearance_m": best_clearance if math.isfinite(best_clearance) else None,
            "collision_distance_m": best_collision if math.isfinite(best_collision) else None,
            "front_distance_m": front if math.isfinite(front) else None,
            "entrance_connected": getattr(self, '_approach_connected', None),
            "hazard_count": len(hazards),
            "bypass_heading": self._bypass_heading,
            "lane_path": lane_path,
            "lane_path_abstention": lane_path_abstention,
            "hazards_body": [[round(x,2),round(y,2),round(rad-.55,2)] for x,y,rad in hazards],
            "scan_point_count": len(scan_points),
        }
        return speed, target_w, diagnostics
