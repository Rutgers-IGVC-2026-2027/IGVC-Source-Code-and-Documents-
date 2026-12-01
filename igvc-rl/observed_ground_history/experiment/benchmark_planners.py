"""Observed-map adapters. Only onboard data and the public mission enter here."""

import math
import time

import numpy as np
from lane_memory import _paths
from scipy.ndimage import distance_transform_edt

from igvc_rl.planning.astar import NoPathError, astar
from igvc_rl.planning.costmap import Costmap

# ASSUMPTION (existing surrogate command contract at 9c07efe): use the same final speed and yaw clips for all planners.
SPEED, YAW = 1.2, 1.5
# ASSUMPTION (observed-map smoke configuration): use 0.15 m cells and a radius from the 0.92 by 0.74 m body box.
CELL, RADIUS = 0.15, math.hypot(0.46, 0.37)


def body_to_world(points, pose):
    p = np.asarray(points, float).reshape(-1, 2)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return p @ np.array([[c, s], [-s, c]]) + pose[:2]


def observation_pose(current, local_now, local_then):
    """Move the onboard global estimate back using observed wheel/IMU motion."""
    if local_now is None or local_then is None:
        return None
    angle = current[2] - local_now[2]
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = local_then[0] - local_now[0], local_then[1] - local_now[1]
    return (
        current[0] + c * dx - s * dy,
        current[1] + s * dx + c * dy,
        current[2] + math.remainder(local_then[2] - local_now[2], 2 * math.pi),
    )


def registered_cloud(points, pose, roll, pitch, ground_z):
    """Apply the serialized LiDAR/base extrinsic and onboard roll, pitch and yaw."""
    p = np.asarray(points, float).reshape(-1, 3).copy()
    # ASSUMPTION (robot.pilot.sdf lidar pose): LiDAR sits 0.30 m above base_link.
    p[:, 2] += 0.30
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(pose[2]),
        math.sin(pose[2]),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    # ASSUMPTION (robot.pilot.sdf base_link pose): the base center starts 0.30 m above local ground.
    return p @ (rz @ ry @ rx).T + [pose[0], pose[1], ground_z + 0.30]


def observed_goal(o):
    pose = o["pose"]
    mission = o["mission"]
    idx = o["goal_index"]
    # ASSUMPTION (rolling planner horizon): pursue at most 4 m of currently observed route per update.
    horizon = 4.0
    if mission is not None and idx < 4 and (o["mode"] == "waypoints" or o["entrance_active"]):
        delta = np.asarray(mission[idx]) - pose[:2]
        d = np.linalg.norm(delta)
        return np.asarray(pose[:2]) + delta * min(1.0, horizon / max(d, 1e-9))
    model = o["perception"].get("lane_model")
    if model is not None:
        extent = o.get("extent")
        if extent is not None:
            # ASSUMPTION (short observed fit): keep a 0.5 m local lookahead when visible paint is short.
            horizon = min(horizon, max(0.5, float(extent)))
        cx, cy, _, _ = _paths(np.asarray([model]), np.asarray([horizon]))
        return body_to_world([[float(cx[0, 0]), float(cy[0, 0])]], pose)[0]
    heading = o.get("last_lane_heading")
    if heading is None:
        return np.asarray(pose[:2])
    return np.asarray(pose[:2]) + horizon * np.array([math.cos(heading), math.sin(heading)])


class ObservedMap:
    def __init__(self):
        self.free = set()
        self.blocked = set()
        self.last_scan = None

    def update(self, o):
        if o["scan_stamp"] == self.last_scan:
            return
        self.last_scan = o["scan_stamp"]
        pose = o.get("scan_pose", o["pose"])
        for i, value in enumerate(o["ranges"]):
            if np.isnan(value):
                continue
            # ASSUMPTION (rolling sensor map): retain rays to 8 m within the modeled 20 m LiDAR range.
            distance = min(float(value), 8.0)
            angle = -math.pi + i * math.pi / 180
            local = np.linspace(0, distance, max(2, math.ceil(distance / (CELL / 2))))[:, None] * [
                [math.cos(angle), math.sin(angle)]
            ]
            cells = np.floor(body_to_world(local, pose) / CELL).astype(int)
            self.free.update(map(tuple, cells))
            if np.isfinite(value) and value < 8.0:
                self.blocked.add(tuple(cells[-1]))
        paint = np.asarray(o["paint"])
        if len(paint):
            self.blocked.update(
                map(
                    tuple,
                    np.floor(
                        body_to_world(paint[:, :2], o.get("paint_pose", o["pose"])) / CELL
                    ).astype(int),
                )
            )
        for h in o["perception"].get("hazards", []):
            # Visual pothole and obstacle points are observed evidence, not generator geometry.
            self.blocked.add(
                tuple(np.floor(body_to_world([[h["x_m"], h["y_m"]]], pose)[0] / CELL).astype(int))
            )

    def grid(self, pose):
        keys = np.array(list(self.free | self.blocked), int)
        if not len(keys):
            return None
        lo = keys.min(axis=0) - 1
        hi = keys.max(axis=0) + 1
        size = hi - lo + 1
        free = np.zeros((size[1], size[0]), bool)
        cells = np.array(list(self.free), int) - lo
        free[cells[:, 1], cells[:, 0]] = True
        if self.blocked:
            blocked = np.array(list(self.blocked), int) - lo
            free[blocked[:, 1], blocked[:, 0]] = False
        clearance = distance_transform_edt(free) * CELL
        occupied = clearance <= RADIUS
        return Costmap.from_occupancy(occupied, CELL, lo * CELL)


def pursuit(route, pose):
    if route is None or len(route) < 2:
        return 0.0, 0.0
    delta = np.asarray(route) - pose[:2]
    near = int(np.argmin(np.sum(delta * delta, axis=1)))
    # ASSUMPTION (shared follower): use 1 m lookahead on the observed route.
    target = delta[-1]
    for point in delta[near:]:
        if np.linalg.norm(point) >= 1.0:
            target = point
            break
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = c * target[0] + s * target[1], -s * target[0] + c * target[1]
    heading = math.atan2(y, x)
    # ASSUMPTION (shared follower): slow in proportion to the remaining observed path distance.
    v = min(SPEED, 1.5 * float(np.linalg.norm(delta[-1]))) * max(0.0, math.cos(heading))
    if x < 0:
        v = 0.0
    w = float(np.clip(2 * v * y / max(float(target @ target), 1e-9), -YAW, YAW))
    if x < 0:
        w = float(np.clip(heading, -YAW, YAW))
    return v, w


class MapPlanner:
    def __init__(self, name, seed=8000):
        if name not in ("observed_astar", "astar_mppi"):
            raise ValueError(name)
        self.name = name
        self.map = ObservedMap()
        self.rng = np.random.default_rng(seed)

    def attach(self, node):
        pass

    def command(self, o):
        started = time.perf_counter()
        self.map.update(o)
        grid = self.map.grid(o["pose"])
        goal = observed_goal(o)
        route = []
        try:
            if grid is not None:
                route = astar(grid, o["pose"][:2], goal, smooth=False)
        except NoPathError:
            pass
        planned = time.perf_counter()
        v, w = pursuit(route, o["pose"])
        if self.name == "astar_mppi" and len(route) > 1:
            v, w = self.mppi(grid, route, o["pose"], (v, w))
        end = time.perf_counter()
        return (
            v,
            w,
            dict(
                planner=self.name,
                route=np.asarray(route).tolist(),
                goal=goal.tolist(),
                representation_and_planning_ms=1000 * (planned - started),
                follower_ms=1000 * (end - planned),
                planner_total_ms=1000 * (end - started),
            ),
        )

    def mppi(self, grid, route, pose, base):
        # ASSUMPTION (smoke rollout budget): evaluate 48 control sequences over 15 steps of 0.1 s.
        count, steps, dt = 48, 15, 0.1
        controls = self.rng.normal(size=(count, steps, 2)) * [0.3, 0.5] + base
        controls[:, :, 0] = np.clip(controls[:, :, 0], 0, SPEED)
        controls[:, :, 1] = np.clip(controls[:, :, 1], -YAW, YAW)
        controls[0] = base
        xy = np.tile(pose[:2], (count, 1)).astype(float)
        yaw = np.full(count, pose[2])
        cost = np.zeros(count)
        for k in range(steps):
            xy += dt * controls[:, k, 0, None] * np.column_stack((np.cos(yaw), np.sin(yaw)))
            yaw += dt * controls[:, k, 1]
            cost += np.min(np.sum((xy[:, None] - np.asarray(route)[None]) ** 2, axis=2), axis=1)
            cost[~grid.cells_free(grid.world_to_grid(xy))] = np.inf
        cost += np.linalg.norm(xy - np.asarray(route)[-1], axis=1)
        good = np.isfinite(cost)
        if not good.any():
            return 0.0, 0.0
        weights = np.exp(-(cost[good] - cost[good].min()))
        weights /= weights.sum()
        command = weights @ controls[good, 0]
        # Reject an averaged action if its short rollout leaves observed free space.
        xy = np.array(pose[:2], float)
        yaw = pose[2]
        for _ in range(steps):
            xy += dt * command[0] * np.array([math.cos(yaw), math.sin(yaw)])
            yaw += dt * command[1]
            if not grid.is_free(xy):
                return tuple(controls[np.argmin(cost), 0])
        return tuple(command)
