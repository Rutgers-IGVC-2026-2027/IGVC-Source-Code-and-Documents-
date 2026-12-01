"""Short-lived onboard paint tracking for the calibrated forward camera.

Call LaneMemory.update once per camera stamp. Pose is local Cartesian metres,
yaw is positive left, pitch is additional positive down, and time is seconds.
Pose should be interpolated to camera time when possible. Optional signed wheel
speed improves registration when GNSS fixes are noisy or arrive in steps.
The returned mapping preserves the perception ABI and its hazard detections.
"""
from __future__ import annotations

from collections import deque
import ctypes
import math
from pathlib import Path

import cv2
import numpy as np


_CELL = 0.065
_X_MIN, _Y_MIN = -1.35, -6.1
_COLS, _ROWS = 155, 189
_HEIGHT, _DOWN, _HFOV = 1.100000024, 0.09340555221, 1.3714590218125724
_WIDTH = 3.6
_HISTORY_S = 2.35
_STATIONS = np.arange(-0.75, 6.46, 0.45, dtype=np.float32)
_STATION_WEIGHT = np.interp(_STATIONS, [-.75, .5, 2., 4.3, 6.5],
                            [.60, .83, 1., .85, .48]).astype(np.float32)
_VEHICLE_MARGIN = .52
_CURVATURES = np.array([-.44, -.38, -.31, -.25, -.19, -.13, -.07, 0.,
                        .07, .13, .19, .25, .31, .38, .44], dtype=np.float32)
_ONSETS = (0., 1.8)
_WIDTHS = (3.2, _WIDTH, 4.0)
_HEADING_STEPS = np.linspace(-.42, .42, 7)
_OFFSET_STEPS = np.linspace(-.60, .60, 7)


def _compiled_scorer():
    path = Path(__file__).with_name("lane_score.so")
    if not path.is_file():
        return None
    try:
        function = ctypes.CDLL(str(path)).lane_score
        function.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 16
        function.restype = None
        return function
    except (OSError, AttributeError):
        return None


_LANE_SCORE = _compiled_scorer()


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _grid():
    gy, gx = np.indices((_ROWS, _COLS), dtype=np.float32)
    return gx * _CELL + _X_MIN, gy * _CELL + _Y_MIN


def _path_geometry(heading, offset, curvature, onset, stations):
    straight = np.minimum(stations, onset)
    curve_s = stations - straight
    phi = curvature * curve_s
    along = straight + curve_s * np.sinc(phi / np.pi)
    across = .5 * curvature * curve_s**2 * np.sinc(.5 * phi / np.pi)**2
    c, s = np.cos(heading), np.sin(heading)
    x = along * c - (offset + across) * s
    y = along * s + (offset + across) * c
    theta = heading + phi
    return x, y, -np.sin(theta), np.cos(theta)


def _paths(models, stations):
    """Center and unit left normal at arc-length stations."""
    return _path_geometry(*models.T[:4, :, None], stations)


def _grid_index(values, origin):
    cells = values - origin
    cells /= _CELL
    return np.rint(cells, out=cells).astype(np.int32)


def _raster_indices(x, y):
    gx, gy = _grid_index(x, _X_MIN), _grid_index(y, _Y_MIN)
    # Viewing the signed indices as unsigned also rejects negative indices.
    valid = (gx.view(np.uint32) < _COLS) & (gy.view(np.uint32) < _ROWS)
    gy *= _COLS
    gy += gx
    return np.where(valid, gy, -1)


def _sample_geometry(x, y, nx, ny, half):
    left = _raster_indices(x + half * nx, y + half * ny)
    right = _raster_indices(x - half * nx, y - half * ny)
    interior = (_raster_indices(x, y),
                _raster_indices(x - _VEHICLE_MARGIN * nx, y - _VEHICLE_MARGIN * ny),
                _raster_indices(x + _VEHICLE_MARGIN * nx, y + _VEHICLE_MARGIN * ny))
    return left, right, interior, ny**2 - nx**2, 2 * nx * ny


def _candidate_bank(*axes):
    grid = np.ix_(*(np.asarray(axis, dtype=np.float32) for axis in axes))
    models = np.empty(tuple(len(axis) for axis in axes) + (5,), dtype=np.float32)
    for i, values in enumerate(grid):
        models[..., i] = values
    # Keep station geometry broadcast across independent axes. In particular,
    # centerline samples and normals do not depend on candidate lane width.
    heading, offset, curvature, onset, width = (values[..., None] for values in grid)
    geometry = _sample_geometry(
        *_path_geometry(heading, offset, curvature, onset, _STATIONS), .5 * width)
    shape = geometry[0].shape
    return models.reshape(-1, 5), tuple(np.ascontiguousarray(np.broadcast_to(v, shape))
                                         if not isinstance(v, tuple)
                                         else tuple(np.ascontiguousarray(np.broadcast_to(item, shape))
                                                    for item in v)
                                         for v in geometry)


_GLOBAL_BANK = _candidate_bank(np.linspace(-.82, .82, 9), np.linspace(-1.4, 1.4, 9),
                               _CURVATURES, _ONSETS, _WIDTHS)
_REFINE_OFFSETS = np.stack(np.meshgrid(
    (-.07, 0., .07), (-.12, 0., .12), (-.035, 0., .035),
    (-.65, 0., .65), (-.18, 0., .18), indexing="ij"), axis=-1).reshape(-1, 5).astype(np.float32)


class _RailField:
    """Nearest paint distance, direction and age on an ego-frame raster."""

    def __init__(self, points):
        gx = _grid_index(points[:, 0], _X_MIN)
        gy = _grid_index(points[:, 1], _Y_MIN)
        valid = (gx >= 0) & (gx < _COLS) & (gy >= 0) & (gy < _ROWS)
        gx, gy, points = gx[valid], gy[valid], points[valid]
        raster = np.ones((_ROWS, _COLS), dtype=np.uint8)
        raster[gy, gx] = 0
        self.present = bool(len(points))
        if self.present:
            distance, labels = cv2.distanceTransformWithLabels(
                raster, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            table = np.zeros((int(labels.max()) + 1, 3), dtype=np.float32)
            latest = np.full(len(table), -1, dtype=np.int32)
            # Frames are oldest first. At a repeated cell, use the newest one.
            np.maximum.at(latest, labels[gy, gx], np.arange(len(points), dtype=np.int32))
            observed = latest >= 0
            table[observed] = points[latest[observed], 2:]
            distance = distance.ravel() * _CELL
            # The last entry represents samples outside the raster.
            cells = np.zeros((_ROWS * _COLS + 1, 5), dtype=np.float32, order="F")
            cells[:-1, :3] = table[labels.ravel()]
            self._cos, self._sin, self._recency, self._proximity, self._intrusion = cells.T
            self._proximity[:-1] = np.maximum(0., 1. - distance / .36)
            self._intrusion[:-1] = np.maximum(0., 1. - distance / .39) * self._recency[:-1]

    def support(self, x, y, nx, ny):
        return self.rail_support(_raster_indices(x, y), ny**2 - nx**2, 2 * nx * ny)

    def rail_support(self, cells, cosine, sine):
        # Doubled angle treats a paint tangent as an unoriented line.
        support = self._cos[cells]
        support *= cosine
        support -= self._sin[cells] * sine
        support -= .05
        support /= .95
        np.maximum(0., support, out=support)
        np.multiply(self._proximity[cells], support, out=support)
        support *= self._recency[cells]
        return support

    def intrusion(self, cells):
        return self._intrusion[cells]


class LaneMemory:
    """Fit a short two-rail corridor from current and recently observed paint."""

    def __init__(self):
        self._gx, self._gy = _grid()
        self._moments = (self._gx, self._gy, self._gx**2,
                         self._gx * self._gy, self._gy**2)
        self._close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._history = deque(maxlen=20)
        self._pose = None
        self._speed = 0.0
        self._last_stamp = None
        self._prior = None
        self._last_keyframe = -math.inf
        self._cached_lane = None
        self.last_paint = np.empty((0, 4), dtype=np.float32)
        self.diagnostics = {}

    def _paint(self, bgr, pitch):
        if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
                or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 2):
            return np.empty((0, 4), dtype=np.float32)
        height, width = bgr.shape[:2]
        valid = (self._gx > .68) & (self._gx < 8.5)
        if hasattr(pitch,"projection"):
            u,v=pitch.projection(self._gx,self._gy,width,height,_HEIGHT,_DOWN,_HFOV)
        else:
            focal = width / (2 * math.tan(_HFOV / 2))
            down = _DOWN + np.clip(pitch, -.18, .18)
            c, s = math.cos(down), math.sin(down)
            depth = self._gx * c + _HEIGHT * s
            depth = np.where(valid, depth, 1.)
            u = (width - 1) / 2 - focal * self._gy / depth
            v = (height - 1) / 2 + focal * (_HEIGHT * c - self._gx * s) / depth
        u[~valid] = -1
        b, g, r = cv2.split(bgr)
        bright = cv2.min(cv2.min(b, g), r)
        chroma = cv2.subtract(cv2.max(cv2.max(b, g), r), bright)
        white = cv2.bitwise_and(cv2.inRange(bright, 152, 255), cv2.inRange(chroma, 0, 43))
        bev = cv2.remap(white, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        raw = (bev >= 110).astype(np.uint8)
        connected = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, self._close)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
        # Closing links dashed paint. Compact components, including isolated
        # circular paint hazards, cannot enter the temporal map.
        sizes = stats[:, cv2.CC_STAT_WIDTH:cv2.CC_STAT_HEIGHT + 1] * _CELL
        admissible = (np.max(sizes, axis=1) >= .83) & (stats[:, cv2.CC_STAT_AREA] > 10)
        admissible[0] = False
        mask = (raw & admissible[labels]).astype(np.float32)
        if not np.any(mask):
            return np.empty((0, 4), dtype=np.float32)

        def local_sum(values):
            return cv2.boxFilter(values, -1, (15, 15), normalize=False,
                                 borderType=cv2.BORDER_CONSTANT)

        iy, ix = np.nonzero(mask)
        weight = local_sum(mask)[iy, ix]
        mx, my, mxx, mxy, myy = [local_sum(mask * values)[iy, ix] / weight
                                 for values in self._moments]
        xx, xy, yy = mxx - mx**2, mxy - mx * my, myy - my**2
        anisotropy = np.hypot(xx - yy, 2 * xy)
        well_formed = (weight >= 5) & (anisotropy > .012) & (anisotropy > .54 * (xx + yy))
        # A lattice subsample keeps a dense rail from being overweighted.
        take = well_formed & ((ix + iy) % 2 == 0)
        iy, ix = iy[take], ix[take]
        return np.column_stack((self._gx[iy, ix], self._gy[iy, ix],
                                (xx[take] - yy[take]) / anisotropy[take],
                                2 * xy[take] / anisotropy[take])).astype(np.float32)

    def _motion(self, x, y, yaw, t, wheel_speed):
        if self._pose is None or t < self._last_stamp or t - self._last_stamp > 1.05:
            self._history.clear()
            self._prior = None
            self._last_keyframe = -math.inf
            self._speed = 0.0
            return x, y, yaw

        dt = t - self._last_stamp
        old_x, old_y, old_yaw = self._pose
        delta_yaw = _wrap(yaw - old_yaw)
        if math.hypot(x - old_x, y - old_y) > 2.2 or abs(delta_yaw) > .95:
            self._history.clear()
            self._prior = None
            self._last_keyframe = -math.inf
            self._speed = 0.0
            return x, y, yaw

        mid_yaw = old_yaw + .5 * delta_yaw
        c, s = math.cos(mid_yaw), math.sin(mid_yaw)
        using_wheels = wheel_speed is not None and math.isfinite(wheel_speed)
        speed = float(np.clip(wheel_speed, -2.5, 2.5)) if using_wheels else self._speed
        pred_x, pred_y = old_x + c * speed * dt, old_y + s * speed * dt
        ex, ey = x - pred_x, y - pred_y
        along, lateral = c * ex + s * ey, -s * ex + c * ey
        if not using_wheels:
            self._speed = float(np.clip(self._speed + 3.2 * dt * np.clip(along, -.7, .7), -1., 2.5))
        along *= min(1., dt / (.85 if using_wheels else .36))
        lateral *= min(1., dt / .90)
        return pred_x + c * along - s * lateral, pred_y + s * along + c * lateral, yaw

    @staticmethod
    def _in_ego(points, source, target):
        sx, sy, sh = source
        tx, ty, th = target
        c, s = math.cos(sh - th), math.sin(sh - th)
        ct, st = math.cos(th), math.sin(th)
        dx, dy = sx - tx, sy - ty
        c2, s2 = c*c - s*s, 2*c*s
        px, py, tangent_c, tangent_s = points.T
        return np.column_stack((c * px - s * py + ct * dx + st * dy,
                                s * px + c * py - st * dx + ct * dy,
                                c2 * tangent_c - s2 * tangent_s,
                                s2 * tangent_c + c2 * tangent_s))

    def _prior_model(self, pose, t):
        if self._prior is None or t - self._prior[2] > _HISTORY_S:
            return None
        model, old_pose, _ = self._prior
        distance = np.arange(-1.2, 3.51, .12, dtype=np.float32)
        x, y, nx, ny = _paths(model[None], distance)
        path = np.column_stack((x[0], y[0], ny[0]**2 - nx[0]**2, -2*nx[0]*ny[0]))
        projected = self._in_ego(path, old_pose, pose)
        i = int(np.argmin(np.sum(projected[:, :2]**2, axis=1)))
        if i in (0, len(distance) - 1):
            return None
        u, v = projected[i + 1, :2] - projected[i - 1, :2]
        heading = math.atan2(v, u)
        if abs(heading) > 1.38:
            return None
        offset = -math.sin(heading) * projected[i, 0] + math.cos(heading) * projected[i, 1]
        return np.array([heading, offset, model[2], max(0., model[3] - distance[i]), model[4]],
                        dtype=np.float32)

    def _field(self, current, pose, t):
        while self._history and t - self._history[0][0] > _HISTORY_S:
            self._history.popleft()
        samples = []
        for frame_t, frame_pose, frame in self._history:
            if math.hypot(frame_pose[0] - pose[0], frame_pose[1] - pose[1]) > 3.25:
                continue
            cloud = self._in_ego(frame, frame_pose, pose)
            recency = .85 - .35 * (t - frame_t) / _HISTORY_S
            samples.append(np.column_stack((cloud, np.full(len(cloud), recency, dtype=np.float32))))
        samples.append(np.column_stack((current, np.ones(len(current), dtype=np.float32))))
        if len(current) and t - self._last_keyframe >= .17 - 1e-6:
            self._history.append((t, pose, current))
            self._last_keyframe = t
        return _RailField(np.vstack(samples))

    @staticmethod
    def _score(models, field, prior, geometry=None, *, use_native=True):
        if geometry is None:
            geometry = _sample_geometry(*_paths(models, _STATIONS), .5 * models[:, 4, None])
        if use_native and _LANE_SCORE is not None:
            left, right, interior, cosine, sine = geometry
            center, inner_right, inner_left = interior
            arrays = [models, left, right, center, inner_right, inner_left,
                      cosine, sine, field._cos, field._sin, field._recency,
                      field._proximity, field._intrusion, _STATION_WEIGHT]
            arrays = [np.ascontiguousarray(a) for a in arrays]
            prior_array = np.ascontiguousarray(prior, dtype=np.float32) if prior is not None else None
            result = np.empty(len(models), dtype=np.float32)
            _LANE_SCORE(len(models), len(_STATIONS), _ROWS * _COLS,
                        *(a.ctypes.data for a in arrays),
                        prior_array.ctypes.data if prior_array is not None else 0,
                        result.ctypes.data)
            # Native float reductions can move an exact tie by one ulp. The
            # reference NumPy ranking decides every near-winning candidate.
            cutoff = np.partition(result, -min(4, len(result)))[-min(4, len(result))]
            near = np.flatnonzero(result >= cutoff - 1e-3)
            if len(near):
                def select(item):
                    if isinstance(item, tuple):
                        return tuple(select(part) for part in item)
                    return item.reshape(-1, len(_STATIONS))[near]
                exact_geometry = tuple(select(item) for item in geometry)
                result[near] = LaneMemory._score(models[near], field, prior, exact_geometry,
                                                 use_native=False)
            return result
        left_cells, right_cells, interior_cells, cosine, sine = geometry
        left = field.rail_support(left_cells, cosine, sine)
        right = field.rail_support(right_cells, cosine, sine)
        left_sum, right_sum = [(edge * _STATION_WEIGHT).sum(axis=-1) for edge in (left, right)]
        paired = np.minimum(left_sum, right_sum)
        near = np.max(np.maximum(left[..., :8], right[..., :8]), axis=-1)
        # Penalize any connected rail inside the modeled vehicle footprint.
        center, inner_right, inner_left = interior_cells
        interior = np.maximum(field.intrusion(center), field.intrusion(inner_right))
        interior = np.maximum(interior, field.intrusion(inner_left))
        score = (left_sum + right_sum + .68 * paired + .4 * near
                 - 1.5 * interior.sum(axis=-1)).ravel()
        paired = paired.ravel()
        h, d, k, onset, w = models.T
        score -= .25 * np.abs(d) + .20 * np.abs(h) + .30 * np.abs(w - _WIDTH)
        if prior is not None:
            ph, pd, pk, po, pw = prior
            # Anchor side and direction near the robot during one-rail fits.
            continuity = (1.55 * np.abs(d-pd) + 1.9 * np.abs(h-ph)
                          + .46 * np.abs(w-pw))
            effective_k = k * np.clip(1 - onset / 4, 0, 1)
            prior_k = pk * np.clip(1 - po / 4, 0, 1)
            continuity += 2.4 * np.abs(effective_k - prior_k)
            score -= continuity / (1. + .27 * paired)
        score[.5 * w * np.abs(k) > .87] = -np.inf
        return score

    def _fit(self, field, prior):
        if prior is None:
            models, geometry = _GLOBAL_BANK
        else:
            models, geometry = _candidate_bank(prior[0] + _HEADING_STEPS, prior[1] + _OFFSET_STEPS,
                                               np.unique(np.append(_CURVATURES, prior[2])), _ONSETS,
                                               np.unique(np.append(_WIDTHS, prior[4])))
        scores = self._score(models, field, prior, geometry)
        top = models[np.argpartition(scores, -4)[-4:]]
        refined = (top[:, None] + _REFINE_OFFSETS).reshape(-1, 5)
        refined[:, 3] = refined[:, 3].clip(0., 3.)
        refined[:, 4] = refined[:, 4].clip(2.75, 4.45)
        return refined[np.argmax(self._score(refined, field, prior))]

    @staticmethod
    def _at_lookahead(model):
        x, y, nx, ny = _paths(model[None], np.linspace(-1.1, 4.4, 57, dtype=np.float32))
        x, y, nx, ny = x[0], y[0], nx[0], ny[0]
        half = model[4] / 2
        # Keep the first forward crossing when a tight path doubles back.
        def lateral_at_two(xx, yy):
            crossings = np.flatnonzero((xx[:-1] < 2.) & (xx[1:] >= 2.))
            if not len(crossings):
                return float(yy[np.argmax(xx)])
            i = crossings[0]
            return float(yy[i] + (2 - xx[i]) * (yy[i + 1] - yy[i]) / (xx[i + 1] - xx[i]))

        return (lateral_at_two(x, y),
                lateral_at_two(x + half * nx, y + half * ny),
                lateral_at_two(x - half * nx, y - half * ny))

    @staticmethod
    def _with_lane(base, lane):
        result = dict(base)
        result.update(lane)
        target = result["corridor_target_y_m"]
        lo = result["right_boundary_m"] + _VEHICLE_MARGIN
        hi = result["left_boundary_m"] - _VEHICLE_MARGIN
        if lo > hi:
            return result
        for hazard in result.get("hazards", ()):
            hx, hy, radius = (hazard.get(key, math.nan) for key in ("x_m", "y_m", "radius_m"))
            if .35 <= hx <= 3.7 and abs(hy - target) < radius + .55:
                options = [point for point in (hy - radius - .58, hy + radius + .58)
                           if lo <= point <= hi]
                if options:
                    target = min(options, key=lambda point: abs(point - target))
        result["corridor_target_y_m"] = float(np.clip(target, lo, hi))
        return result

    def update(self, bgr, x, y, yaw, pitch, t, existing_perception, *, wheel_speed_mps=None):
        """Add current paint, fit the corridor and merge it with perception."""
        base = dict(existing_perception)
        if not all(value is not None and math.isfinite(value) for value in (x, y, yaw, t)):
            return base
        if self._last_stamp == t:
            return self._with_lane(base, self._cached_lane) if self._cached_lane else base
        pose = self._motion(x, y, yaw, t, wheel_speed_mps)
        self._pose, self._last_stamp = pose, t
        self._cached_lane = None
        current = self._paint(bgr, pitch)
        self.last_paint = current
        prior = self._prior_model(pose, t)
        field = self._field(current, pose, t)
        self.diagnostics = {"paint_cells": len(current), "keyframes": len(self._history)}
        if not field.present:
            return base
        model = self._fit(field, prior)
        current_field = _RailField(np.column_stack((current, np.ones(len(current), dtype=np.float32))))
        px, py, nx, ny = _paths(model[None], _STATIONS)
        half = .5 * model[4]

        def supports(source):
            return np.stack([source.support(px + half * side * nx, py + half * side * ny, nx, ny)[0]
                             for side in (1, -1)]) if source.present else np.zeros((2, len(_STATIONS)))

        edge_support = supports(field)
        total = (edge_support * _STATION_WEIGHT).sum(axis=1)
        # Extent in metres for a contiguous observed corridor; support sums are dimensionless.
        extent = 0.
        for station, strength in zip(_STATIONS, edge_support.min(axis=0)):
            if station <= .6:
                continue
            if strength <= .15:
                break
            extent = float(station)
        self.diagnostics["paired_extent_m"] = extent
        live = (supports(current_field) * _STATION_WEIGHT).sum(axis=1)
        self.diagnostics.update(curvature=float(model[2]), onset_m=float(model[3]),
                                support=total.tolist(), live_support=live.tolist())
        paired = min(total) >= 1.0 and sum(total) >= 3.25
        anchored = (prior is not None and max(total) >= 1.85 and sum(total) >= 2.15
                    and abs(model[1] - prior[1]) < .68 and abs(model[0] - prior[0]) < .49)
        if not (paired or anchored):
            return base
        if min(live) >= .60 or (anchored and max(live) >= 1.3):
            self._prior = (model, pose, t)

        if paired and min(live) >= .60:
            confidence = np.clip(.53 + .045 * sum(total), .58, .93)
        elif paired:
            confidence = np.clip(.49 + .038 * sum(total), .52, .80)
        else:
            confidence = np.clip(.43 + .045 * max(total), .47, .74)
        if max(live) < .43:
            last_seen = self._prior[2] if self._prior is not None else -math.inf
            confidence *= np.clip(1 - .48 * (t - last_seen), 0., .93)
        if confidence < .25:
            return base

        target, left, right = self._at_lookahead(model)
        # Encode the 2 m curved lookahead in the legacy heading/offset pair.
        # With the near heading as reference this also feeds its 2.2 m tracker.
        heading = float(np.clip(model[0], -1.12, 1.12))
        offset = target - 2. * math.tan(heading)
        self._cached_lane = dict(lane_model=tuple(float(v) for v in model), lane_heading=heading, lane_offset_m=offset,
                                  lane_width_m=float(model[4]), lane_confidence=float(confidence),
                                  corridor_target_y_m=target, corridor_confidence=float(confidence),
                                  left_boundary_m=max(left, target + _VEHICLE_MARGIN),
                                  right_boundary_m=min(right, target - _VEHICLE_MARGIN))
        return self._with_lane(base, self._cached_lane)
