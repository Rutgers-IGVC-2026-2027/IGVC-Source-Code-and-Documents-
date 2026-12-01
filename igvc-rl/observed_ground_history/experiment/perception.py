"""Onboard-only lane, painted-pothole and planar-scan perception.

Coordinates are in the robot frame: x forward, y left, angles positive left.
The default camera calibration is the retained Rutgers Gazebo robot camera:
640 x 360, 1.371459 rad horizontal FOV, 1.10 m height, 0.0934056 rad down.
``pitch`` is an *additional* positive-down body pitch in radians. The image
must be an undistorted BGR image from the centered forward optical camera.
This module never reads a course map, ground truth, or Gazebo world state.
"""

from __future__ import annotations

import math

import cv2
from image_features import for_image
import numpy as np

CAMERA_HEIGHT_M = 1.100000024
CAMERA_DOWN_RAD = 0.09340555221
CAMERA_HFOV_RAD = 1.3714590218125724
NOMINAL_LANE_WIDTH_M = 3.6
MAX_SCAN_M = 20.0


def _ground_points(u: np.ndarray, v: np.ndarray, width: int, height: int,
                   pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Intersect optical rays with a flat local ground plane."""
    if hasattr(pitch,"ground_points"):
        return pitch.ground_points(u,v,width,height,CAMERA_HEIGHT_M,CAMERA_DOWN_RAD,CAMERA_HFOV_RAD)
    fx = (width / 2) / math.tan(CAMERA_HFOV_RAD / 2)
    fy = fx  # square Gazebo pixels
    du = (u.astype(np.float64) - (width - 1) / 2) / fx
    dv = (v.astype(np.float64) - (height - 1) / 2) / fy
    down = CAMERA_DOWN_RAD + float(np.clip(pitch, -0.18, 0.18))
    vertical = math.sin(down) + math.cos(down) * dv
    forward = math.cos(down) - math.sin(down) * dv
    with np.errstate(divide="ignore", invalid="ignore"):
        x = CAMERA_HEIGHT_M * forward / vertical
        y = -CAMERA_HEIGHT_M * du / vertical
    return x, y


def _white_blobs(bgr: np.ndarray, pitch: float,
                 hsv: np.ndarray | None = None) -> tuple[list[dict], list[dict]]:
    height, width = bgr.shape[:2]
    # White paint is neutral and bright in the actual Gazebo renderer. A local
    # threshold retains it through mild shadowing while excluding gray asphalt.
    if hsv is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 170), (179, 65, 255))
    v_white, u_white = np.where(mask > 0)
    gx, gy = _ground_points(u_white, v_white, width, height, pitch)
    allowed = (gx >= .55) & (gx <= 9.) & (np.abs(gy) <= 5.)
    mask[v_white[~allowed], u_white[~allowed]] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    # A finish stripe can physically touch both rails, creating one U-shaped
    # component. Split only long horizontal image runs before lane fitting;
    # finish detection still uses the untouched BGR image below.
    transverse = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT,
                                                               (max(80, width // 4), 1)))
    transverse = cv2.dilate(transverse,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(transverse))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    lines: list[dict] = []
    potholes: list[dict] = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < max(12, width * height // 18000):
            continue
        left, top, box_w, box_h = stats[label, :4]
        local_y, local_x = np.where(labels[top:top+box_h, left:left+box_w] == label)
        ys, xs = local_y + top, local_x + left
        gx, gy = _ground_points(xs, ys, width, height, pitch)
        valid = np.isfinite(gx) & np.isfinite(gy)
        gx, gy = gx[valid], gy[valid]
        if len(gx) < 12:
            continue
        # Projected extrema are noisy at the horizon; robust ranges keep a
        # handful of sky/obstacle pixels from changing classification.
        x0, x1 = np.percentile(gx, [5, 95])
        y0, y1 = np.percentile(gy, [5, 95])
        xspan, yspan = x1 - x0, y1 - y0
        if 0.30 <= xspan <= 1.05 and 0.30 <= yspan <= 1.05:
            ratio = xspan / max(yspan, 1e-6)
            # A short diagonal dash can have a square axis-aligned bounding
            # box, yet remains extremely thin along its principal axis. The
            # retained seed-2 camera produced false potholes from 82:1 and
            # 154:1 elongated lane fragments; its painted disc was 1.05:1.
            compact_cov = np.cov(np.stack((gx, gy)))
            compact_eig = np.linalg.eigvalsh(compact_cov)
            elongation = compact_eig[1] / max(compact_eig[0], 1e-5)
            if 0.55 <= ratio <= 1.8 and elongation <= 3.0 and np.min(gx) < 7.0:
                potholes.append(dict(kind="pothole", x_m=float(np.median(gx)),
                                     y_m=float(np.median(gy)), radius_m=float(np.clip(max(max(xspan, yspan) / 2, .305), .305, .43)),
                                     confidence=float(np.clip(len(gx) / 80, .35, .9))))
                continue
            if elongation > 3.0:
                # An isolated short diagonal dash is also insufficient rail
                # evidence. Letting it fall through as a line selected an
                # adjacent corridor in the seed-2 re-entry replay.
                continue
        if xspan < 0.45 or len(gx) < 20:
            continue
        # A true boundary is longitudinally thin, including curved and dashed
        # pieces. Thick/compact components are scenery or paint discs.
        cov = np.cov(np.stack((gx, gy)))
        eig = np.linalg.eigvalsh(cov)
        if eig[1] / max(eig[0], 1e-5) < 5.0:
            continue
        bins = np.arange(.5, 9.51, .5)
        samples = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (gx >= lo) & (gx < hi)
            if np.count_nonzero(sel) >= 3:
                samples.append((float(np.median(gx[sel])), float(np.median(gy[sel]))))
        if len(samples) < 2:
            continue
        lines.append(dict(samples=samples, length=float(xspan),
                          side=float(np.median(gy))))
    return lines, potholes


def _lane_from_lines(lines: list[dict]) -> dict:
    # Interpolate each component near 2 and 4 m, then pair only plausible
    # left/right rails. This makes unpainted No Man's Land report no lane.
    def value(line: dict, at: float) -> float | None:
        pairs = sorted(line["samples"])
        xx, yy = np.array(pairs).T
        if at < xx[0] - 1.5 or at > xx[-1] + 1.5:
            return None
        if at < xx[0]:
            return float(yy[0] + (at - xx[0]) * (yy[min(2, len(yy)-1)] - yy[0]) / max(xx[min(2, len(xx)-1)] - xx[0], .1))
        if at > xx[-1]:
            return float(yy[-1] + (at - xx[-1]) * (yy[-1] - yy[max(0, len(yy)-3)]) / max(xx[-1] - xx[max(0, len(xx)-3)], .1))
        return float(np.interp(at, xx, yy))

    pairs = []
    for l in lines:
        for r in lines:
            if l is r or l["side"] <= r["side"]:
                continue
            # Two point pair at the same lookahead avoids mistaking unrelated
            # short paint fragments for corridor edges.
            for at in (2.0, 3.0, 4.0, 5.0):
                ly, ry = value(l, at), value(r, at)
                if ly is None or ry is None:
                    continue
                width = ly - ry
                if 2.45 <= width <= 4.65:
                    # Prefer the corridor enclosing the robot. An adjacent
                    # lane can have longer visible rails at a lane ending;
                    # length alone selected it in the first finish replay.
                    center = (ly + ry) / 2
                    nearest_l = min(abs(sample_x - 2.) for sample_x, _ in l["samples"])
                    nearest_r = min(abs(sample_x - 2.) for sample_x, _ in r["samples"])
                    score = (l["length"] + r["length"]
                             - abs(width - NOMINAL_LANE_WIDTH_M)
                             - 2.0 * abs(center) - .8 * (nearest_l + nearest_r)
                             - .2 * abs(at - 2))
                    pairs.append((score, l, r, width))
                    break
    if pairs:
        _, l, r, width = max(pairs, key=lambda p: p[0])
        centers = []
        for at in (1.2, 2.0, 3.0, 4.0, 5.0):
            ly, ry = value(l, at), value(r, at)
            if ly is not None and ry is not None and 2.3 < ly - ry < 4.8:
                centers.append((at, (ly + ry) / 2))
        if not centers:
            centers = [(2.0, (value(l, 2.0) + value(r, 2.0)) / 2)]
        xx, yy = np.array(centers).T
        slope = float(np.polyfit(xx, yy, 1)[0]) if len(centers) >= 2 else 0.0
        target = float(np.interp(2., xx, yy)) if xx[0] <= 2 <= xx[-1] else float(yy[0] + (2 - xx[0]) * slope)
        offset = float(target - 2 * slope)
        conf = float(np.clip(.45 + .06 * min(l["length"] + r["length"], 8), .45, .93))
        left_at2, right_at2 = value(l, 2.0), value(r, 2.0)
        if left_at2 is None or right_at2 is None:
            # Distant rails may first enter the image beyond 3.5 m. Report a
            # conservative extrapolation, never cast a missing value to float.
            left_at2 = target + width / 2
            right_at2 = target - width / 2
            conf = min(conf, .45)
        return dict(lane_heading=math.atan(slope), lane_offset_m=offset,
                    lane_confidence=conf, lane_width_m=float(width),
                    corridor_target_y_m=target, corridor_confidence=conf,
                    left_boundary_m=float(left_at2),
                    right_boundary_m=float(right_at2))
    # One verified rail supports a cautious estimate, never full confidence.
    candidates = [line for line in lines if abs(line["side"]) > .7 and value(line, 2.0) is not None]
    if candidates:
        line = max(candidates, key=lambda p: p["length"])
        at1, at2 = value(line, 1.2), value(line, 3.2)
        slope = (at2 - at1) / 2 if at1 is not None and at2 is not None else 0.0
        side = 1 if line["side"] > 0 else -1
        center = value(line, 2.0) - side * NOMINAL_LANE_WIDTH_M / 2
        return dict(lane_heading=math.atan(slope), lane_offset_m=float(center - 2 * slope),
                    lane_confidence=.30, lane_width_m=NOMINAL_LANE_WIDTH_M,
                    corridor_target_y_m=float(center), corridor_confidence=.30,
                    left_boundary_m=float(value(line, 2.0)) if side > 0 else None,
                    right_boundary_m=float(value(line, 2.0)) if side < 0 else None)
    return dict(lane_heading=0., lane_offset_m=0., lane_confidence=0.,
                lane_width_m=NOMINAL_LANE_WIDTH_M, corridor_target_y_m=0.,
                corridor_confidence=0., left_boundary_m=None, right_boundary_m=None)


def _scan_obstacles(ranges, angle_min: float, angle_increment: float) -> tuple[list[dict], dict]:
    sectors = {"left": MAX_SCAN_M, "center": MAX_SCAN_M, "right": MAX_SCAN_M}
    if ranges is None:
        return [], sectors
    arr = np.asarray(ranges, dtype=np.float64).reshape(-1)
    if not len(arr) or not math.isfinite(angle_increment) or angle_increment == 0:
        return [], sectors
    angles = angle_min + angle_increment * np.arange(len(arr))
    valid = np.isfinite(arr) & (arr >= .12) & (arr < MAX_SCAN_M)
    for name, lo, hi in (("right", -.80, -.24), ("center", -.24, .24), ("left", .24, .80)):
        nearby = arr[valid & (angles >= lo) & (angles < hi)]
        if len(nearby):
            sectors[name] = float(np.min(nearby))
    # Cluster contiguous scan rays at compatible range, splitting at gaps.
    forward_ids = np.where(valid & (angles >= -1.15) & (angles <= 1.15) & (arr <= 9))[0]
    clusters: list[list[int]] = []
    for idx in forward_ids:
        if not clusters or idx != clusters[-1][-1] + 1 or abs(arr[idx] - arr[clusters[-1][-1]]) > .45:
            clusters.append([int(idx)])
        else:
            clusters[-1].append(int(idx))
    hazards = []
    for ids in clusters:
        if len(ids) < 2:
            continue
        radius = float(np.clip(np.median(arr[ids]) * abs(angle_increment) * len(ids) / 2, .16, .5))
        nearest = float(np.percentile(arr[ids], 15))
        angle = float(np.median(angles[ids]))
        hazards.append(dict(kind="obstacle", x_m=float((nearest + radius) * math.cos(angle)),
                            y_m=float((nearest + radius) * math.sin(angle)),
                            radius_m=radius, confidence=float(np.clip(len(ids) / 6, .45, .95))))
    return hazards, sectors


def _turn_cue(bgr: np.ndarray, pitch: float, lane_confidence: float,
              hsv: np.ndarray | None = None) -> tuple[float, float]:
    """Find a *hint* from a lone curved paint arc after paired rails vanish.

    A transverse dashed arc can show turn handedness while it cannot locate a
    drivable center. This cue deliberately never raises lane confidence.
    """
    if lane_confidence >= .8:
        return 0., 0.
    height, width = bgr.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 170), (179, 65, 255)) > 0
    vv, uu = np.where(white)
    xx, yy = _ground_points(uu, vv, width, height, pitch)
    valid = (xx >= 2.) & (xx < 7.) & (np.abs(yy) < 5.)
    xx, yy = xx[valid], yy[valid]
    if len(xx) < 200:
        return 0., 0.
    samples = []
    for lo in np.arange(2., 6.6, .5):
        in_bin = (xx >= lo) & (xx < lo + .5)
        if np.count_nonzero(in_bin) > 8:
            samples.append((lo + .25, float(np.median(yy[in_bin]))))
    if len(samples) < 5 or samples[-1][0] - samples[0][0] < 2.:
        return 0., 0.
    xy = np.asarray(samples)
    slope, intercept = np.polyfit(xy[:, 0], xy[:, 1], 1)
    residual = float(np.sqrt(np.mean((xy[:, 1] - (slope * xy[:, 0] + intercept)) ** 2)))
    if abs(slope) < .25 or residual > .8:
        return 0., 0.
    confidence = float(np.clip(.7 * (1 - residual / 1.2), .2, .55))
    return float(np.clip(math.atan(slope), -1.1, 1.1)), confidence


def _finish_stripe(bgr: np.ndarray, pitch: float, lane: dict,
                   hsv: np.ndarray | None = None, features=None) -> tuple[float, float | None, float | None, float | None]:
    """Recognize solid transverse paint across two approach rails.

    The stripe must occupy most lateral ground bins at nearly one forward
    distance. Curved/dashed hairpin paint cannot meet that geometry. This is
    an observed visual cue, not knowledge of a mapped finish coordinate.
    """
    left = lane["left_boundary_m"]
    right = lane["right_boundary_m"]
    if lane["lane_confidence"] < .45 or left is None or right is None:
        return 0., None, None, None
    height, width = bgr.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    coarse = cv2.inRange(hsv, (0, 0, 145), (179, 65, 255))
    coarse[:int(height * .52), :] = 0
    horizontal = cv2.morphologyEx(coarse, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1)))
    if not np.any(horizontal):
        return 0., None, None, None
    value = hsv[:, :, 2]
    local = features.blur7 if features is not None else cv2.GaussianBlur(value, (0, 0), 7)
    # The thin distant finish stripe antialiases to V≈155 against V≈115
    # asphalt. Require both neutral color and local contrast, so a bright
    # uniform ramp surface cannot masquerade as paint.
    white = ((value >= 135) & (hsv[:, :, 1] <= 65) &
             (value.astype(np.int16) - local.astype(np.int16) >= 20))
    vv, uu = np.where(white)
    xx, yy = _ground_points(uu, vv, width, height, pitch)
    valid = (xx >= 1.5) & (xx <= 7.5) & (np.abs(yy) < 5.)
    xx, yy = xx[valid], yy[valid]
    if len(xx) < 150:
        return 0., None, None, None
    slope = math.tan(lane["lane_heading"])
    candidates = []
    for distance in np.arange(1.8, 6.51, .12):
        l = left + slope * (distance - 2.)
        r = right + slope * (distance - 2.)
        if not (2.45 <= l - r <= 4.65):
            continue
        inside = (np.abs(xx - distance) < .15) & (yy >= r + .16) & (yy <= l - .16)
        lateral = yy[inside]
        if len(lateral) < 55:
            continue
        bins = np.linspace(r + .16, l - .16, 25)
        hist, _ = np.histogram(lateral, bins)
        coverage = np.count_nonzero(hist >= 2) / len(hist)
        if coverage >= .75:
            candidates.append((float(coverage), float(distance)))
    if not candidates:
        return 0., None, None, None
    best_coverage, distance = max(candidates, key=lambda item: (item[0], -item[1]))
    beyond = (xx > distance + .45) & (xx < min(distance + 1.7, 8.))
    near_left = np.abs(yy - (left + slope * (xx - 2.))) < .16
    near_right = np.abs(yy - (right + slope * (xx - 2.))) < .16
    rail_pixels_after = np.count_nonzero(beyond & (near_left | near_right))
    if rail_pixels_after > 100:
        return 0., None, None, None
    l = left + slope * (distance - 2.)
    r = right + slope * (distance - 2.)
    stripe = (np.abs(xx - distance) < .30) & (yy >= r + .24) & (yy <= l - .24)
    sx, sy = xx[stripe], yy[stripe]
    samples = []
    edges = np.linspace(r + .24, l - .24, 21)
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (sy >= low) & (sy < high)
        if np.count_nonzero(in_bin) >= 3:
            samples.append(((low + high) / 2, float(np.median(sx[in_bin]))))
    if len(samples) < 14:
        return 0., None, None, None
    stripe_points = np.asarray(samples)
    if stripe_points[-1, 0] - stripe_points[0, 0] < 2.:
        return 0., None, None, None
    dx_dy, x_at_y0 = np.polyfit(stripe_points[:, 0], stripe_points[:, 1], 1)
    residual = float(np.sqrt(np.mean((stripe_points[:, 1] -
                                      (dx_dy * stripe_points[:, 0] + x_at_y0)) ** 2)))
    if residual > .22:
        return 0., None, None, None
    # Fit uses interior points so the rails do not tilt the normal. Recover
    # actual transverse endpoints from the longest continuous run of pixels
    # close to that fitted stripe, including the portions near the rails.
    on_stripe = ((np.abs(xx - (dx_dy * yy + x_at_y0)) < .12) &
                 (yy >= r - .15) & (yy <= l + .15))
    edges = np.arange(r - .15, l + .26, .10)
    support, _ = np.histogram(yy[on_stripe], edges)
    supported = np.where(support >= 3)[0]
    runs: list[list[int]] = []
    for index in supported:
        if not runs or index != runs[-1][-1] + 1:
            runs.append([int(index)])
        else:
            runs[-1].append(int(index))
    if not runs:
        return 0., None, None, None
    best_run = max(runs, key=len)
    if len(best_run) * .10 < 2.:
        return 0., None, None, None
    midpoint_y = float((edges[best_run[0]] + edges[best_run[-1] + 1]) / 2)
    midpoint_x = float(dx_dy * midpoint_y + x_at_y0)
    normal_heading = float(math.atan(-dx_dy))
    confidence = float(np.clip(.6 + .3 * best_coverage + .08 * lane["lane_confidence"], .65, .95))
    return confidence, midpoint_x, normal_heading, midpoint_y


def perceive(bgr, scan_ranges, scan_angle_min, scan_angle_increment, pitch=0.0, *, features=None) -> dict:
    """Estimate a drivable corridor from the live image and scan.

    A missing/invalid image returns zero lane confidence. Scan clearance is
    finite 20 m when no return is seen, so the caller must separately enforce
    message freshness. Finish fields are observed stripe geometry in the body
    frame: distance is midpoint forward x, midpoint y is positive left, and
    heading is the stripe normal (+left) relative to the robot. All three are
    None when the stripe is absent; the caller must latch and track a confirmed
    stripe across later frames. No state is carried between calls.
    """
    hazards, clearance = _scan_obstacles(scan_ranges, scan_angle_min, scan_angle_increment)
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        lane = _lane_from_lines([])
        paint = []
        turn_cue, turn_confidence = 0., 0.
        finish_confidence, finish_distance, finish_heading, finish_midpoint_y = 0., None, None, None
    else:
        features = for_image(bgr, features)
        hsv = features.hsv
        lines, paint = _white_blobs(bgr, pitch, hsv)
        lane = _lane_from_lines(lines)
        turn_cue, turn_confidence = _turn_cue(bgr, pitch, lane["lane_confidence"], hsv)
        finish_confidence, finish_distance, finish_heading, finish_midpoint_y = _finish_stripe(bgr, pitch, lane, hsv, features)
    hazards.extend(paint)
    target = lane["corridor_target_y_m"]
    # Move the 2 m corridor target away from exclusions while respecting the
    # observed rails. A local planner may still choose a further-ahead route.
    lo = lane["right_boundary_m"] + .48 if lane["right_boundary_m"] is not None else -1.7
    hi = lane["left_boundary_m"] - .48 if lane["left_boundary_m"] is not None else 1.7
    for hazard in hazards:
        if .35 <= hazard["x_m"] <= 3.7 and abs(hazard["y_m"] - target) < hazard["radius_m"] + .55:
            margin = hazard["radius_m"] + .58
            options = [hazard["y_m"] - margin, hazard["y_m"] + margin]
            feasible = [p for p in options if lo <= p <= hi]
            if feasible:
                target = min(feasible, key=lambda p: abs(p - target))
    lane["corridor_target_y_m"] = float(np.clip(target, lo, hi)) if lo <= hi else float(target)
    lane["hazards"] = hazards
    lane["scan_free_distance_m"] = clearance
    lane["crossing_cue"] = False
    lane["stop_cue"] = False
    lane["turn_cue_rad"] = turn_cue
    lane["turn_cue_confidence"] = turn_confidence
    lane["finish_confidence"] = finish_confidence
    lane["finish_distance_m"] = finish_distance
    lane["finish_heading_rad"] = finish_heading
    lane["finish_midpoint_y_m"] = finish_midpoint_y
    return lane


# Exact dependency closure of FinishTracker._observation and ObliqueFinish.merge_raw.
# This special pass is NEVER the main driving perception dictionary.
FINISH_OBSERVATION_FIELDS = ('lane_confidence', 'lane_heading', 'finish_confidence',
    'finish_distance_m', 'finish_heading_rad', 'finish_midpoint_y_m')


def perceive_finish(bgr, pitch, *, features=None) -> dict:
    """Exact six-field finish observation; independently unused outputs omitted.

    Runs the original white-component classification, lane pairing and finite
    stripe geometry. In particular, painted-disc classification/continue rules
    still determine which components may become rails. No turn cue, scan or
    driving target is returned. The caller adds the measured-profile contract.
    The normal driving perceive() call and its hazard/target behavior are intact.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        lane = _lane_from_lines([])
        confidence, distance, heading, midpoint = 0., None, None, None
    else:
        features = for_image(bgr, features)
        hsv = features.hsv
        lines, _paint = _white_blobs(bgr, pitch, hsv)
        lane = _lane_from_lines(lines)
        confidence, distance, heading, midpoint = _finish_stripe(bgr, pitch, lane, hsv, features)
    return dict(lane_confidence=lane['lane_confidence'], lane_heading=lane['lane_heading'],
                finish_confidence=confidence, finish_distance_m=distance,
                finish_heading_rad=heading, finish_midpoint_y_m=midpoint)
