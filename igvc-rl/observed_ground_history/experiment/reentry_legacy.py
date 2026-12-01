"""Conservative, onboard-only lane reacquisition after the fourth judge goal.

The waypoint segment supplies a short forward travel direction, not a course map.
The selector checks whether a *current* camera corridor agrees with that
direction before allowing rolling lane memory to steer the navigator. It never
creates obstacles or relaxes the navigator's LiDAR and hazard stops.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


def _number(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class ReentryDecision:
    perception: dict[str, Any]
    lane_confirmed: bool
    speed_cap_mps: float | None
    turn_rate_radps: float | None
    reason: str
    handoff_complete: bool = False


class ReentrySelector:
    """Filter the handoff from No Man's Land to a visible forward lane.

    Call once per control tick after `perceive` and `LaneMemory.update`, before
    `Navigator.step`. `camera_stamp` is the actual camera header time; repeated
    control ticks on one image cannot confirm a corridor. `exit_pose`, when
    supplied, is the onboard estimated pose when the fourth goal was accepted.
    """

    def __init__(self, mission: list[tuple[float, float]], *,
                 blind_travel_limit_m: float = 2.4) -> None:
        if len(mission) != 4:
            raise ValueError("mission needs four judge-issued ENU goals")
        self.mission = [(_number(x), _number(y)) for x, y in mission]
        if not all(math.isfinite(c) for goal in self.mission for c in goal):
            raise ValueError("mission coordinates must be finite")
        px, py = self.mission[2]
        ex, ey = self.mission[3]
        if math.hypot(ex - px, ey - py) < .5:
            raise ValueError("last two judge goals are too close for heading")
        # Fit a local travel axis to the two GPS pairs. A transverse offset
        # to the final target should not turn into a continuing yaw command.
        a,b,c,d=self.mission
        self.heading=math.atan2(c[1]+d[1]-a[1]-b[1],c[0]+d[0]-a[0]-b[0])
        self.cross_origin=(sum(g[0] for g in self.mission)/4,sum(g[1] for g in self.mission)/4)
        self.blind_travel_limit_m = max(.8, float(blind_travel_limit_m))
        self._exit_pose: tuple[float, float] | None = None
        self._candidate: tuple[float, float, float, float, float, float] | None = None
        self.handoff_complete = False
        self._scan_since = None

    def _lateral_from_exit(self, x: float, y: float) -> float:
        ex, ey = self.cross_origin
        return -math.sin(self.heading) * (x - ex) + math.cos(self.heading) * (y - ey)

    def _candidate_geometry(self, x: float, y: float, yaw: float,
                            p: dict[str, Any]) -> tuple[bool, float, float]:
        confidence = _number(p.get("lane_confidence"), 0.0)
        relative_heading = _number(p.get("lane_heading"))
        target_y = _number(p.get("corridor_target_y_m"))
        if not math.isfinite(target_y):
            offset = _number(p.get("lane_offset_m"))
            target_y = offset + 2.0 * math.tan(relative_heading)
        if (confidence < .58 or not math.isfinite(relative_heading)
                or not math.isfinite(target_y)):
            return False, math.nan, math.nan
        world_heading = _wrap(yaw + relative_heading)
        # A neighboring rail seen sideways can have strong pixel support.
        # Require a forward corridor, near the judge exit ray, whose tangent
        # agrees with the direction between the final two judge goals.
        if (abs(_wrap(world_heading - self.heading)) > 1.15
                or abs(relative_heading) > 1.1
                or abs(self._lateral_from_exit(x, y)) > 2.35):
            return False, world_heading, math.nan
        model = p.get("lane_model")
        if model is not None:
            # Registration is at the body. A lane that starts turning immediately
            # after the exit can legitimately leave the extrapolated GPS ray.
            offset = _number(model[1])
            if abs(offset) > .5 * _number(model[4], 3.3) - .22:
                return False, world_heading, math.nan
            center_lateral = self._lateral_from_exit(
                x-math.sin(world_heading)*offset, y+math.cos(world_heading)*offset)
        else:
            lookahead_x = x + 2.0 * math.cos(yaw) - target_y * math.sin(yaw)
            lookahead_y = y + 2.0 * math.sin(yaw) + target_y * math.cos(yaw)
            center_lateral = self._lateral_from_exit(lookahead_x, lookahead_y)
        if abs(center_lateral) > 1.9:
            return False, world_heading, center_lateral
        return True, world_heading, center_lateral

    @staticmethod
    def _live_pair(memory_diagnostics: dict[str, Any]) -> bool:
        support = memory_diagnostics.get("live_support")
        try:
            left, right = (_number(support[0]), _number(support[1]))
        except (TypeError, IndexError, KeyError):
            return False
        return left >= .75 and right >= .75 and left + right >= 1.9

    @staticmethod
    def _veto(raw: dict[str, Any]) -> dict[str, Any]:
        # Keep live hazards, finish markings and scan sectors. Only the
        # unconfirmed lane interpretation is hidden from Navigator.
        result = dict(raw)
        result.update(lane_confidence=0.0, corridor_confidence=0.0,
                      lane_heading=0.0, lane_offset_m=0.0,
                      corridor_target_y_m=0.0)
        return result

    def update(self, t: float, x: float, y: float, yaw: float,
               raw_perception: dict[str, Any],
               remembered_perception: dict[str, Any],
               memory_diagnostics: dict[str, Any], *, goal_index: int,
               camera_stamp: float | None = None,
               exit_pose: tuple[float, float] | None = None,
               finish_armed: bool = False) -> ReentryDecision:
        raw = raw_perception if isinstance(raw_perception, dict) else {}
        remembered = remembered_perception if isinstance(remembered_perception, dict) else raw
        if goal_index < 4:
            self._exit_pose = None
            self._candidate = None
            self.handoff_complete = False
            return ReentryDecision(dict(remembered), False, None, None, "before_exit")
        if self.handoff_complete:
            return ReentryDecision(dict(remembered), True, None, None,
                                   "reentry_handed_off", True)
        if finish_armed:
            self.handoff_complete = True
            return ReentryDecision(dict(remembered), True, None, None,
                                   "finish_armed", True)
        t, x, y, yaw = map(_number, (t, x, y, yaw))
        if not all(map(math.isfinite, (t, x, y, yaw))):
            return ReentryDecision(self._veto(raw), False, 0.0, 0.0, "invalid_pose")
        if exit_pose is not None and all(math.isfinite(_number(v)) for v in exit_pose):
            self._exit_pose = (_number(exit_pose[0]), _number(exit_pose[1]))
        elif self._exit_pose is None:
            self._exit_pose = (x, y)

        stamp = _number(camera_stamp, t)
        # A high-confidence current paired lane is the strongest candidate.
        # Otherwise rolling memory must show both rails in this image, not
        # just in its history window. Reject a frozen camera stamp.
        fresh = -.05 <= t - stamp <= .25
        raw_ok = fresh and _number(raw.get("lane_confidence"), 0.0) >= .68
        memory_ok = fresh and self._live_pair(memory_diagnostics or {})
        source = remembered
        valid, world_heading, center_lateral = False, math.nan, math.nan
        for candidate, evidence in ((raw, raw_ok), (remembered, memory_ok)):
            if not evidence:
                continue
            valid, world_heading, center_lateral = self._candidate_geometry(
                x, y, yaw, candidate)
            if valid:
                source = candidate
                break
        if valid:
            old = self._candidate
            if old is None or t - old[1] > 2.2:
                self._candidate = (stamp, t, x, y, world_heading, center_lateral)
            else:
                old_stamp, old_t, old_x, old_y, old_heading, old_lateral = old
                stable = (abs(_wrap(world_heading - old_heading)) < .22
                          and abs(center_lateral - old_lateral) < .42)
                independent = (stamp - old_stamp >= .10 and t - old_t >= .12
                               and math.hypot(x - old_x, y - old_y) >= .12)
                if stable and independent:
                    forward = ((x - old_x) * math.cos(old_heading)
                               + (y - old_y) * math.sin(old_heading))
                    # Commit only after a short physical forward lock. Later
                    # curved paint is then governed by ordinary lane control,
                    # not by the exit waypoint's now-obsolete direction.
                    if stamp - old_stamp >= .28 and t - old_t >= .3 and forward >= .20:
                        self.handoff_complete = True
                        return ReentryDecision(dict(source), True, None, None,
                                               "reentry_handed_off", True)
                    return ReentryDecision(dict(source), True, .45, None,
                                           "rails_provisional")
                if stable and stamp - old_stamp >= .14 and t - old_t >= .15:
                    # Let fresh paired observations initiate a short, slow
                    # physical confirmation even after a stationary scan.
                    return ReentryDecision(dict(source), True, .24, None,
                                           "rails_provisional")
                if not stable:
                    self._candidate = (stamp, t, x, y, world_heading, center_lateral)
        else:
            self._candidate = None

        ex, ey = self._exit_pose
        progress = (x - ex) * math.cos(self.heading) + (y - ey) * math.sin(self.heading)
        heading_error = _wrap(self.heading - yaw)
        # First align in place; then allow only a short forward approach to
        # expose the rails. A missing lane cannot cause an unlimited drive.
        if progress > self.blind_travel_limit_m or abs(self._lateral_from_exit(x, y)) > 1.45:
            if self._scan_since is None:
                self._scan_since = t
            scan_heading = self.heading + .94 * math.sin(.53 * (t-self._scan_since))
            return ReentryDecision(self._veto(raw),False,0.,
                                   _clip(1.8*_wrap(scan_heading-yaw),-.62,.62),
                                   "scan_for_paired_rails")
        if abs(heading_error) > .35:
            cap, reason = 0.0, "align_exit_heading"
        else:
            cap, reason = .35, "seeking_fresh_rails"
        turn = _clip(1.2 * heading_error, -1.0, 1.0) if cap == 0.0 else None
        return ReentryDecision(self._veto(raw), False, cap, turn, reason)
