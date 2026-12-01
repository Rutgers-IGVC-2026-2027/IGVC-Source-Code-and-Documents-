"""ROS interface for genuine CMU nodes. Only observed state and public goals enter."""

import math
import time

import numpy as np
from benchmark_planners import observed_goal, pursuit, registered_cloud


class CMUAdapter:
    def __init__(self):
        self.path = None
        self.path_stamp = None
        self.pose_at_path = None
        self.last_pose = None
        self.previous = None
        self.z = 0.0
        self.last_scan = None
        self.pose_history = {}

    def attach(self, node):
        from geometry_msgs.msg import PointStamped
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import PointCloud2

        self.node = node
        self.pose_pub = node.create_publisher(Odometry, "/benchmark/pose", 5)
        self.cloud_pub = node.create_publisher(PointCloud2, "/benchmark/cloud_registered", 5)
        self.goal_pub = node.create_publisher(PointStamped, "/benchmark/goal", 5)
        self.paint_pub = node.create_publisher(PointCloud2, "/benchmark/cmu/added_obstacles", 5)
        node.create_subscription(Path, "/benchmark/cmu_path", self.receive, qos)

    def receive(self, msg):
        if self.last_pose is None:
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if not self.pose_history:
            return
        key = min(self.pose_history, key=lambda t: abs(t - stamp))
        # ASSUMPTION (ROS stamp conversion): accept only a matching published observed pose.
        if abs(key - stamp) > 1e-5:
            return
        position, quaternion, sent_wall, sensor_wall = self.pose_history[key]
        from cmu_benchmark.frames import vehicle_path_to_odom

        points = [(p.pose.position.x, p.pose.position.y, p.pose.position.z) for p in msg.poses]
        self.path = np.asarray(vehicle_path_to_odom(points, position, quaternion), float).reshape(
            -1, 3
        )[:, :2]
        self.path_stamp = stamp
        self.received_wall = time.monotonic()
        self.path_input_wall = sent_wall
        self.path_sensor_receipt_wall = sensor_wall
        self.path_response_ms = 1000 * (self.received_wall - sent_wall)

    def command(self, o):
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import PointStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointField
        from sensor_msgs_py import point_cloud2
        from std_msgs.msg import Header

        started = time.perf_counter()
        t = o["t"]
        pose = o["pose"]
        self.last_pose = pose
        if self.previous is not None:
            # ASSUMPTION (onboard wheel/IMU integration): integrate ground rise without simulator altitude.
            self.z -= o["wheel"] * math.sin(o["pitch"]) * (t - self.previous)
        self.previous = t
        seconds, nanos = divmod(round(t * 1e9), 1_000_000_000)
        stamp = Time(sec=seconds, nanosec=nanos)
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        # ASSUMPTION (robot.pilot.sdf base_link pose): publish its 0.30 m center above estimated ground.
        odom.pose.pose.position.x = float(pose[0])
        odom.pose.pose.position.y = float(pose[1])
        odom.pose.pose.position.z = self.z + 0.30
        cr, sr, cp, sp, cy, sy = (
            math.cos(o["roll"] / 2),
            math.sin(o["roll"] / 2),
            math.cos(o["pitch"] / 2),
            math.sin(o["pitch"] / 2),
            math.cos(pose[2] / 2),
            math.sin(pose[2] / 2),
        )
        q = odom.pose.pose.orientation
        q.w = cr * cp * cy + sr * sp * sy
        q.x = sr * cp * cy - cr * sp * sy
        q.y = cr * sp * cy + sr * cp * sy
        q.z = cr * cp * sy - sr * sp * cy
        self.pose_history[t] = (
            (pose[0], pose[1], self.z + 0.30),
            (q.x, q.y, q.z, q.w),
            time.monotonic(),
            o["source_receipt_wall"],
        )
        # ASSUMPTION (path freshness): retain five seconds of observed poses for delayed path transforms.
        self.pose_history = {k: v for k, v in self.pose_history.items() if t - k <= 5.0}
        self.pose_pub.publish(odom)
        goal = observed_goal(o)
        g = PointStamped()
        g.header = odom.header
        g.point.x = float(goal[0])
        g.point.y = float(goal[1])
        self.goal_pub.publish(g)
        conversion = 0.0
        if o["cloud"] is not None and self.last_scan != o["scan_stamp"]:
            self.last_scan = o["scan_stamp"]
            begin = time.perf_counter()
            scan_pitch, scan_roll = o.get("scan_attitude", (o["pitch"], o["roll"]))
            scan_z = self.z + o["wheel"] * math.sin(scan_pitch) * (t - o["scan_stamp"])
            raw = np.asarray(o["cloud"])
            # ASSUMPTION (robot.pilot.sdf collision envelope): remove returns inside the modeled 0.92 by 0.74 m body projection.
            raw = raw[(abs(raw[:, 0]) > 0.46) | (abs(raw[:, 1]) > 0.37)]
            points = registered_cloud(raw, o["scan_pose"], scan_roll, scan_pitch, scan_z)
            cloud_t = o["scan_stamp"]
            cloud_stamp = Time(sec=int(cloud_t), nanosec=int(round((cloud_t - int(cloud_t)) * 1e9)))
            fields = [
                PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate(("x", "y", "z", "intensity"))
            ]
            cloud = np.zeros(
                len(points), dtype=[(n, np.float32) for n in ("x", "y", "z", "intensity")]
            )
            for i, n in enumerate(("x", "y", "z")):
                cloud[n] = points[:, i]
            self.cloud_pub.publish(
                point_cloud2.create_cloud(Header(stamp=cloud_stamp, frame_id="odom"), fields, cloud)
            )
            conversion = 1000 * (time.perf_counter() - begin)
        paint = np.asarray(o["paint"])
        if len(paint):
            from benchmark_planners import body_to_world

            begin = time.perf_counter()
            xy = body_to_world(paint[:, :2], o["paint_pose"])
            # ASSUMPTION (observed paint representation): give CMU the same camera paint points as occupied boundaries.
            marked = np.zeros(
                len(xy), dtype=[(n, np.float32) for n in ("x", "y", "z", "intensity")]
            )
            marked["x"], marked["y"], marked["z"] = xy[:, 0], xy[:, 1], self.z
            fields = [
                PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate(("x", "y", "z", "intensity"))
            ]
            self.paint_pub.publish(
                point_cloud2.create_cloud(Header(stamp=stamp, frame_id="odom"), fields, marked)
            )
            conversion += 1000 * (time.perf_counter() - begin)
        # ASSUMPTION (fresh observed CMU path): stop when the path is older than 0.5 simulation seconds.
        stale = self.path_stamp is None or not 0 <= t - self.path_stamp <= 0.5
        route = []
        v = w = 0.0
        if not stale and self.path is not None and len(self.path) > 1:
            # The genuine CMU path is local to the vehicle pose when computed.
            route = self.path
            v, w = pursuit(route, pose)
        total = 1000 * (time.perf_counter() - started)
        return (
            v,
            w,
            dict(
                planner="cmu_observed",
                goal=goal.tolist(),
                route=np.asarray(route).tolist(),
                cmu_path_stale=stale,
                cloud_conversion_ms=conversion,
                cmu_path_sensor_receipt_wall=getattr(self, "path_sensor_receipt_wall", None),
                cmu_pose_to_path_response_ms=getattr(self, "path_response_ms", None),
                cmu_state_to_command_age_ms=1000 * (time.monotonic() - self.path_input_wall)
                if self.path_stamp is not None
                else None,
                cmu_path_age_s=None if self.path_stamp is None else t - self.path_stamp,
                planner_total_ms=total,
                follower_ms=total - conversion,
            ),
        )
