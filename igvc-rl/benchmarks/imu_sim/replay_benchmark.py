"""Replay Gazebo inputs at their captured cadence and audit both detector lanes."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Imu, PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32, read_points_numpy
from std_msgs.msg import Header, String
from tf2_msgs.msg import TFMessage

NS = 1_000_000_000
LANES = ("truth", "lio")
POINT_DTYPE = np.dtype({
    "names": ["x", "y", "z", "intensity", "ring", "time"],
    "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
    "offsets": [0, 4, 8, 16, 20, 24],
    "itemsize": 32,
})
FIELDS = [
    PointField(name=key, offset=POINT_DTYPE.fields[key][1], count=1,
               datatype=PointField.UINT16 if key == "ring" else PointField.FLOAT32)
    for key in POINT_DTYPE.names
]


def stamp(message):
    return message.header.stamp.sec * NS + message.header.stamp.nanosec


def header(stamp_ns, frame):
    sec, nanosec = divmod(int(stamp_ns), NS)
    return Header(stamp=Time(sec=sec, nanosec=nanosec), frame_id=frame)


def replay_cloud(scan_ns, xyz):
    points = np.zeros(len(xyz), dtype=POINT_DTYPE)
    for axis, values in zip("xyz", xyz.T, strict=True):
        points[axis] = values
    points["intensity"] = 1.
    points["ring"] = np.tile(np.arange(16, dtype=np.uint16), (len(xyz)+15)//16)[:len(xyz)]
    # Gazebo's GPU cloud is a snapshot. All points share the true acquisition
    # time. An artificial 10 ms start offset encodes that exact common end
    # stamp in FAST-LIO's seconds-since-start point format.
    points["time"] = 0.01
    msg = PointCloud2(header=header(scan_ns - 10_000_000, "sim_lidar_imu"),
                     height=1, width=len(xyz), fields=FIELDS, is_bigendian=False,
                     point_step=POINT_DTYPE.itemsize, row_step=points.nbytes, is_dense=True)
    msg.data = points.tobytes()
    return msg


class Dataset:
    def __init__(self, folder):
        self.folder = folder
        data = np.load(folder / "sensors.npz")
        self.scene = json.loads((folder / "scene.json").read_text())
        self.capture = json.loads((folder / "capture.json").read_text())
        self.profile = json.loads((folder / "profile.json").read_text())
        self.imu = data["imu"]
        self.truth = data["truth"]
        self.stamps = data["scan_stamps"]
        self.points = data["xyz"]
        self.offsets = np.r_[0, np.cumsum(data["point_counts"])]
        self.index = {int(s): i for i, s in enumerate(self.stamps)}
        self.rotations = Slerp(self.truth[:, 0] / NS, Rotation.from_quat(self.truth[:, 4:8]))
        self.scored = int(self.capture["start_ns"] + 3 * NS)
        if np.any(np.diff(self.stamps) <= 0) or np.any(np.diff(self.truth[:, 0]) <= 0):
            raise ValueError("Expected unique, increasing cloud and truth stamps")

    def raw(self, index):
        xyz = self.points[self.offsets[index]:self.offsets[index + 1]] + self.scene["mount"]
        return np.asarray(xyz, dtype=np.float32)

    def truth_at(self, t_ns):
        t = np.clip(t_ns, self.truth[0, 0], self.truth[-1, 0])
        position = np.array([np.interp(t, self.truth[:, 0], self.truth[:, k]) for k in (1, 2, 3)])
        return position, self.rotations(t / NS)

    def labels(self, xyz):
        if not len(xyz):
            return 0, 0
        samples = np.array(self.profile["samples"])
        x, y, z = xyz.T
        floor = np.interp(y, samples[:, 0], samples[:, 1])
        region = (
            (np.abs(x) <= self.profile["width"]/2 + .005)
            & (y >= self.profile["start"]) & (y <= self.profile["end"])
            & (np.abs(z - floor) < .025)
        )
        barrel = self.scene["barrel"]
        barrel_count = 0
        if barrel:
            cx, cy, radius, height = barrel
            barrel_floor = np.interp(cy, samples[:, 0], samples[:, 1])
            in_barrel = ((x-cx)**2 + (y-cy)**2 <= (radius + .015)**2) & (
                z >= barrel_floor + .10) & (z <= barrel_floor + height + .025)
            barrel_count = int(in_barrel.sum())
        return int(region.sum()) if self.scene["ramp"] else 0, barrel_count


class Benchmark(Node):
    def __init__(self, dataset, output):
        super().__init__("imu_sim_benchmark")
        self.data, self.output = dataset, output
        self.inputs = {}
        self.odom, self.cloud, self.lio_tf = {}, {}, {}
        self.relay, self.status, self.clusters, self.incline = {}, {}, {}, {}
        self.unmatched = []
        self.duplicates = []
        self.anchor = None
        self.release = None
        self.imu_pub = self.create_publisher(Imu, "/unilidar/imu", 100)
        self.scan_pub = self.create_publisher(PointCloud2, "/unilidar/cloud", 20)
        self.tf_pub = self.create_publisher(TFMessage, "/tf", 100)
        self.branch = {lane: self.create_publisher(PointCloud2, f"/{lane}/input", 10)
                       for lane in LANES}
        self.create_subscription(Odometry, "/Odometry", self.on_odom, 40)
        self.create_subscription(PointCloud2, "/cloud_registered_body", self.on_body, 40)
        self.create_subscription(TFMessage, "/tf", self.on_tf, 100)
        for lane in LANES:
            self.create_subscription(String, f"/{lane}/status",
                                     lambda msg, lane=lane: self.on_status(lane, msg), 40)
            self.create_subscription(PointCloud2, f"/{lane}/clusters",
                                     lambda msg, lane=lane: self.on_cloud(self.clusters, lane, msg),
                                     qos_profile_sensor_data)
            self.create_subscription(PointCloud2, f"/{lane}/incline",
                                     lambda msg, lane=lane: self.on_cloud(self.incline, lane, msg),
                                     qos_profile_sensor_data)
        self.pending = []  # Send TF first, then release the same cloud to both nodes.

    def sensor_key(self, stamp_ns, stage):
        idx = np.searchsorted(self.data.stamps, stamp_ns)
        candidates = self.data.stamps[max(0, idx-1):min(len(self.data.stamps), idx+1)]
        if len(candidates):
            best = int(min(candidates, key=lambda value: abs(value-stamp_ns)))
            if abs(best - stamp_ns) <= 200_000:  # 0.2 ms round-trip stamp allowance
                return best
        self.unmatched.append((stage, stamp_ns))
        return None

    def record(self, output, key, val):
        if key in output:
            self.duplicates.append(str(key))
        output[key] = val

    def on_odom(self, msg):
        t = self.sensor_key(stamp(msg), "odometry")
        if t is not None:
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            self.record(self.odom, t, (time.monotonic(), np.array([p.x, p.y, p.z]),
                                        Rotation.from_quat([q.x, q.y, q.z, q.w]), stamp(msg)))
            self.pair(t)

    def on_body(self, msg):
        t = self.sensor_key(stamp(msg), "body_cloud")
        if t is not None:
            xyz = read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
            self.record(self.cloud, t, (time.monotonic(), xyz, stamp(msg)))
            self.pair(t)

    def on_tf(self, msg):
        for tf in msg.transforms:
            if tf.header.frame_id == "camera_init" and tf.child_frame_id == "body":
                t = self.sensor_key(stamp(tf), "fast_lio_tf")
                if t is not None:
                    self.record(self.lio_tf, t, (time.monotonic(), stamp(tf)))
                    self.pair(t)

    def pair(self, t):
        if t in self.relay or t not in self.odom or t not in self.cloud or t not in self.lio_tf:
            return
        t_truth, r_truth = self.data.truth_at(t)
        _, t_est, r_est, _ = self.odom[t]
        if self.anchor is None:
            # Anchor translation and yaw once. Preserve the estimated roll and pitch.
            yaw = r_truth.as_euler("xyz")[2] - r_est.as_euler("xyz")[2]
            align = Rotation.from_euler("z", yaw)
            self.anchor = (align, t_truth - align.apply(t_est))
        align, offset = self.anchor
        r_est, t_est = align * r_est, align.apply(t_est) + offset
        points = self.cloud[t][1]
        distance_sq = np.sum(points.astype(np.float64)**2, axis=1)
        points = points[(distance_sq >= .6**2) & (distance_sq <= 8.**2)]
        transforms = []
        for lane, rot in zip(LANES, (r_truth, r_est), strict=True):
            transform = TransformStamped(header=header(t, f"{lane}_level"),
                                         child_frame_id=f"{lane}_body")
            q = transform.transform.rotation
            q.x, q.y, q.z, q.w = rot.as_quat()
            transforms.append(transform)
        self.tf_pub.publish(TFMessage(transforms=transforms))
        now = time.monotonic()
        self.relay[t] = {"tf_published_wall": now, "truth_position": t_truth,
                         "estimate_position": t_est, "truth_rpy": r_truth.as_euler("xyz", degrees=True),
                         "estimate_rpy": r_est.as_euler("xyz", degrees=True),
                         "points": points}
        self.pending.append((now + .006, t))

    def on_status(self, lane, msg):
        fields = json.loads(msg.data)
        if fields["state"] == "ok":
            t_ns = int(round(fields["stamp_sec"] * NS))
            t = self.sensor_key(t_ns, f"{lane}_status")
            if t is not None:
                self.record(self.status, (lane, t), (time.monotonic(), fields))
        else:
            self.unmatched.append((f"{lane}:{fields['state']}", fields["stamp_sec"]))

    def on_cloud(self, output, lane, msg):
        t = stamp(msg)
        if t in self.data.index:
            xyz = read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
            self.record(output, (lane, t), xyz)

    def pump(self, until):
        while time.monotonic() < until and rclpy.ok():
            now = time.monotonic()
            while self.pending and self.pending[0][0] <= now:
                _, t = self.pending.pop(0)
                rec = self.relay[t]
                rec["cloud_published_wall"] = time.monotonic()
                for lane in LANES:
                    msg = create_cloud_xyz32(header(t, f"{lane}_body"), rec["points"])
                    self.branch[lane].publish(msg)
            due = self.pending[0][0] if self.pending else until
            rclpy.spin_once(self, timeout_sec=max(0., min(.006, until-now, due-now)))

    def publish_inputs(self):
        def ready():
            return (self.imu_pub.get_subscription_count() and self.scan_pub.get_subscription_count()
                    and all(pub.get_subscription_count() for pub in self.branch.values()))
        deadline = time.monotonic() + 8.
        while not ready() and time.monotonic() < deadline:
            self.pump(time.monotonic() + .05)
        if not ready():
            raise RuntimeError("FAST-LIO or detector input subscriptions did not join")
        imu = self.data.imu
        lo = np.searchsorted(imu[:, 0], self.data.capture["start_ns"])
        hi = np.searchsorted(imu[:, 0], self.data.capture["last_ns"] + 1)
        return_times = [(int(row[0]), 0, row) for row in imu[lo:hi]]
        for k, t in enumerate(self.data.stamps):
            # Publish a snapshot once a future IMU sample is eligible.
            return_times.append((int(t) + 6_000_000, 1, k))
        messages = sorted(return_times, key=lambda row: (row[0], row[1]))
        first_ns = messages[0][0]
        self.release = time.monotonic()
        for t, message, data in messages:
            nominal = self.release + (t - first_ns) / NS
            self.pump(nominal)
            if message == 0:
                msg = Imu(header=header(data[0], "sim_lidar_imu"))
                msg.orientation_covariance[0] = -1.
                msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = data[1:4]
                msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = data[4:7]
                self.imu_pub.publish(msg)
            else:
                s = int(self.data.stamps[data])
                xyz = self.data.raw(data)
                radius = np.sum(xyz**2, axis=1)
                xyz = xyz[(radius > .25**2) & (radius <= 16.**2)]
                msg = replay_cloud(s, xyz)
                wall = time.monotonic()
                self.inputs[s] = (wall, nominal, len(xyz))
                self.scan_pub.publish(msg)
        self.pump(time.monotonic() + 1.)

    def save(self):
        frames = []
        clouds = {}
        imu_stamps = self.data.imu[:, 0]
        for t in map(int, self.data.stamps):
            capture = self.inputs.get(t)
            truth_pos, truth_rot = self.data.truth_at(t)
            coverage = imu_stamps[np.searchsorted(imu_stamps, t-10_000_000, side="right")-1:
                                  np.searchsorted(imu_stamps, t, side="left")+1]
            row = {"stamp_ns": t, "scored": t >= self.data.scored,
                   "sent": capture is not None, "imu_bracketed": bool(
                       len(coverage) and coverage[0] <= t-10_000_000 and coverage[-1] >= t),
                   "imu_gap_ms": float(np.max(np.diff(coverage))/1e6) if len(coverage) > 1 else None,
                   "input_points": capture[2] if capture else 0,
                   "input_schedule_lag_ms": (capture[0]-capture[1])*1000 if capture else None,
                   "odom": t in self.odom, "body": t in self.cloud, "estimator_tf": t in self.lio_tf,
                   "relay": t in self.relay, "x_m": truth_pos[0], "y_m": truth_pos[1],
                   "z_m": truth_pos[2]}
            if capture is not None and t in self.odom:
                row["estimate_latency_ms"] = (self.odom[t][0] - capture[0])*1000
                row["estimate_stamp_error_ns"] = self.odom[t][3] - t
            if t in self.relay:
                relay = self.relay[t]
                for idx, axis in enumerate(("roll", "pitch", "yaw")):
                    row[f"truth_{axis}_deg"] = relay["truth_rpy"][idx]
                    row[f"lio_{axis}_deg"] = relay["estimate_rpy"][idx]
                    row[f"{axis}_error_deg"] = float(np.remainder(
                        relay["estimate_rpy"][idx] - relay["truth_rpy"][idx] + 180., 360.) - 180.)
                row["position_error_m"] = float(np.linalg.norm(
                    relay["estimate_position"] - relay["truth_position"]))
            for lane in LANES:
                status = self.status.get((lane, t))
                cluster = self.clusters.get((lane, t))
                incline = self.incline.get((lane, t))
                row[f"{lane}_status"] = status is not None
                row[f"{lane}_cloud"] = cluster is not None
                if status and capture:
                    row[f"{lane}_latency_ms"] = (status[0]-capture[0])*1000
                    row[f"{lane}_compute_ms"] = status[1]["processing_ms"]
                    row[f"{lane}_cluster_count"] = status[1]["clusters"]
                    row[f"{lane}_incline_count"] = status[1]["inclined_ground_points"]
                if cluster is not None:
                    actual = truth_rot.apply(cluster) + truth_pos if len(cluster) else cluster
                    row[f"{lane}_ramp_points"], row[f"{lane}_barrel_points"] = self.data.labels(actual)
                    clouds[f"{lane}_clusters_{t}"] = cluster
                if incline is not None:
                    clouds[f"{lane}_incline_{t}"] = incline
            if t in self.relay:
                clouds[f"body_{t}"] = self.relay[t]["points"]
            frames.append(row)
        (self.output / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in frames))
        (self.output / "diagnostics.json").write_text(json.dumps(
            {"unmatched_or_non_ok": self.unmatched, "duplicate_keys": self.duplicates}, indent=2) + "\n")
        np.savez_compressed(self.output / "detector-clouds.npz", **clouds)
        return frames


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
rclpy.init()
runner = Benchmark(Dataset(args.input), args.output)
try:
    runner.publish_inputs()
    rows = runner.save()
    print(json.dumps({"frames": len(rows), "post_warmup_frames": sum(r["scored"] for r in rows),
                      "odom": sum(r["odom"] for r in rows), "relay": sum(r["relay"] for r in rows),
                      **{lane: sum(r[f"{lane}_status"] for r in rows) for lane in LANES}}), flush=True)
finally:
    runner.destroy_node()
    rclpy.try_shutdown()
