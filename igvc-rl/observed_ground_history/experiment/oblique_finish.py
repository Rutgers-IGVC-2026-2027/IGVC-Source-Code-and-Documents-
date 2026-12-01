"""Live camera/profile finish observations. No course, judge, seed, or stop output.

BGR calibration and body-ground-profile contract match existing perception.py.
A repeated U topology may suggest alignment and furnish a raw stripe to the
UNCHANGED FinishTracker. It never supplies a near-body lane model or arms a gate.
"""
import math
import cv2
from image_features import for_image
import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def candidates(image, profile, *, features=None):
    """Return metric transverse paint with diagnostic incoming/outgoing support."""
    features = for_image(image, features)
    hsv = features.hsv
    value = hsv[:, :, 2]
    local = features.blur7
    mask = ((value >= 135) & (hsv[:, :, 1] <= 65) &
            (value.astype(np.int16) - local.astype(np.int16) >= 20)).astype('uint8') * 255
    mask[:int(image.shape[0] * .52)] = 0
    lines = cv2.HoughLinesP(mask, 1, np.pi / 720, 40, minLineLength=70, maxLineGap=8)
    if lines is None:
        return []
    vv, uu = np.where(mask)
    xx, yy = profile.ground_points(uu, vv, image.shape[1], image.shape[0],
                                   1.100000024, .09340555221, 1.3714590218125724)
    points = np.column_stack([xx, yy])
    valid = (np.isfinite(points).all(axis=1) & (xx >= max(.7, profile.x[0])) &
             (xx <= min(9., profile.x[-1])) & (abs(yy) < 6.))
    points, uu, vv = points[valid], uu[valid], vv[valid]
    result = []
    # Bound work independently of image clutter. Tie order is deterministic.
    lines = sorted(lines[:, 0].tolist(), key=lambda q: (-math.hypot(q[2]-q[0], q[3]-q[1]), q))[:64]
    for x1, y1, x2, y2 in lines:
        length = math.hypot(x2-x1, y2-y1)
        near = abs((y2-y1)*(uu-x1)-(x2-x1)*(vv-y1)) / length < 1.7
        p = points[near]
        if len(p) < 60:
            continue
        center = np.median(p, axis=0)
        _, _, vh = np.linalg.svd(p-center, full_matrices=False)
        tangent = vh[0]
        normal = np.array([tangent[1], -tangent[0]])
        if normal[0] < 0:
            normal = -normal
        heading = math.atan2(normal[1], normal[0])
        if abs(heading) > .9:
            continue
        tangent = np.array([-normal[1], normal[0]])
        rho = float(np.median((p[:, 0]*normal[0]+p[:, 1]*normal[1])))
        across = (points[:, 0]*normal[0]+points[:, 1]*normal[1])-rho
        along = (points[:, 0]*tangent[0]+points[:, 1]*tangent[1])
        edges = np.arange(-8., 8.01, .10)
        counts, _ = np.histogram(along[abs(across) < .075], edges)
        runs = []
        for index in np.flatnonzero(counts >= 3):
            if not runs or index != runs[-1][-1]+1:
                runs.append([int(index)])
            else:
                runs[-1].append(int(index))
        if not runs:
            continue
        run = max(runs, key=len)
        lo, hi = float(edges[run[0]]), float(edges[run[-1]+1])
        width = hi-lo
        if not 2.45 <= width <= 4.65:
            continue
        midpoint = rho*normal + (lo+hi)/2*tangent
        endpoints = [rho*normal+q*tangent for q in (lo, hi)]
        if min(e[0] for e in endpoints) < profile.x[0] or max(e[0] for e in endpoints) > profile.x[-1]:
            continue
        residual = float(np.sqrt(np.mean(((p[:, 0]*normal[0]+p[:, 1]*normal[1])-rho)**2)))
        if residual > .07:
            continue
        def support(endpoint, low, high):
            h, _ = np.histogram(across[(abs(along-endpoint) < .14) &
                                       (across > low) & (across < high)],
                                np.arange(low, high+.001, .1))
            return float(np.count_nonzero(h >= 2)*.1)
        incoming = [support(e, -1.2, -.2) for e in (lo, hi)]
        outgoing = [support(e, .25, 1.25) for e in (lo, hi)]
        reasons = []
        if min(incoming) < .4 or max(incoming) < .7:
            reasons.append('unpaired_incoming_terminations')
        if max(outgoing) > .2:
            reasons.append('paint_continues_beyond_gate')
        if not 1.5 <= midpoint[0] <= 5.:
            reasons.append('outside_near_range')
        record = dict(x_m=float(midpoint[0]), y_m=float(midpoint[1]), heading_rad=heading,
                      width_m=width, residual_m=residual, incoming_m=incoming,
                      outgoing_m=outgoing, rejected=reasons, image_line=[x1, y1, x2, y2])
        if not any(np.linalg.norm(midpoint-np.array([r['x_m'], r['y_m']])) < .2 and
                   abs(wrap(heading-r['heading_rad'])) < .1 for r in result):
            result.append(record)
    return result


class ObliqueFinish:
    def __init__(self):
        self.pending = []
        self.last_stamp = None
        self.cached = None

    def reset(self):
        self.pending = []
        self.last_stamp = None
        self.cached = None

    def update(self, image, profile, camera_stamp, profile_stamp, pose, *, pitch=0., roll=0., eligible=False, features=None):
        """Only caller's live mission progress gates eligibility; no hidden route input.

        Fresh repeated frames cannot manufacture persistence. Missing profile,
        attitude, time reversal, mission exit, and unsupported geometry reset it.
        Returned raw geometry remains subject to FinishTracker's corridor, width,
        axis, rear-crossing, attitude, freshness and stop-at-rest checks.
        """
        reason = None
        values = [camera_stamp, profile_stamp, pitch, roll, *pose]
        if not eligible:
            reason = 'ineligible_mission_phase'
        elif any(v is None or not math.isfinite(v) for v in values):
            reason = 'invalid_stamp_pose_or_attitude'
        elif profile is None or not hasattr(profile, 'ground_points') or not hasattr(profile, 'z_at'):
            reason = 'missing_measured_profile'
        elif not hasattr(profile, 'x') or not hasattr(profile, 'roughness') or len(profile.x) < 2 or not np.isfinite(profile.x).all() or np.any(np.diff(profile.x) <= 0):
            reason = 'invalid_measured_profile_knots'
        elif abs(profile_stamp-camera_stamp) >= .18:
            reason = 'stale_measured_profile'
        elif abs(pitch) > .18 or abs(roll) > .035:
            reason = 'unsupported_body_attitude'
        elif not math.isfinite(profile.roughness) or profile.roughness > .075:
            reason = 'rough_measured_profile'
        elif image is None or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            reason = 'invalid_image'
        elif self.last_stamp is not None and camera_stamp < self.last_stamp:
            reason = 'time_reversal'
        if reason:
            self.reset()
            return dict(state=reason, stable=False, candidates=[])
        if camera_stamp == self.last_stamp:
            return dict(self.cached, repeated_stamp=True)
        self.last_stamp = camera_stamp
        cs = candidates(image, profile, features=features)
        good = [c for c in cs if not c['rejected']]
        if len(good) != 1:
            self.pending = []
            out = dict(state='ambiguous_topology' if len(good)>1 else 'no_bilateral_termination', stable=False, candidates=cs)
        else:
            candidate = good[0]
            x, y, yaw = pose
            c, s = math.cos(yaw), math.sin(yaw)
            # Same leveling as FinishTracker._horizontal, including base floor datum.
            z = float(profile.z_at(candidate['x_m']))-.30
            yr = math.cos(roll)*candidate['y_m']-math.sin(roll)*z
            zr = math.sin(roll)*candidate['y_m']+math.cos(roll)*z
            xr = math.cos(pitch)*candidate['x_m']+math.sin(pitch)*zr
            world = np.array([x+c*xr-s*yr, y+s*xr+c*yr])
            normal = wrap(yaw+candidate['heading_rad'])
            self.pending = [p for p in self.pending if 0 <= camera_stamp-p['stamp'] <= .4]
            if self.pending:
                old = self.pending[-1]
                n = np.array([math.cos(normal), math.sin(normal)])
                side = np.array([-n[1], n[0]])
                delta = world-old['world']
                if (abs(delta @ n) > .20 or abs(delta @ side) > .25 or
                    abs(wrap(normal-old['normal'])) > .12 or
                    abs(candidate['width_m']-old['width']) > .25):
                    self.pending = []
            self.pending.append(dict(stamp=camera_stamp, pose=pose, world=world, normal=normal, width=candidate['width_m']))
            first = self.pending[0]
            stable = (len(self.pending) >= 3 and camera_stamp-first['stamp'] >= .12 and
                      math.hypot(x-first['pose'][0], y-first['pose'][1]) >= .10)
            out = dict(state='stable_bilateral_termination' if stable else 'confirming_bilateral_termination',
                       stable=stable, candidates=cs, observation=candidate,
                       stamps=len(self.pending), span_s=camera_stamp-first['stamp'])
        self.cached = out
        return out

    @staticmethod
    def merge_raw(raw, observation):
        """Preserve observed lane evidence and all existing tracker prerequisites."""
        result = dict(raw)
        if observation.get('stable') and result.get('finish_confidence', 0.) < .65:
            c = observation['observation']
            result.update(finish_confidence=.85, finish_distance_m=c['x_m'],
                          finish_midpoint_y_m=c['y_m'], finish_heading_rad=c['heading_rad'],
                          finish_projection_contract='body_ground_profile_v1')
        return result


def alignment_target(observation, lookahead):
    """A pursuit target only, before existing corridor/obstacle/brake safeguards."""
    if not observation.get('stable'):
        return None
    c = observation['observation']
    if not 1.5 <= c['x_m'] <= 5. or abs(c['heading_rad']) > .7:
        return None
    return c['y_m']*lookahead/max(c['x_m'], lookahead) + .45*lookahead*math.sin(c['heading_rad'])
