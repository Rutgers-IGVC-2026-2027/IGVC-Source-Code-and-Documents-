"""Time-align unmodified IMU yaw and wheel speed on their sensor timestamps."""
from bisect import bisect_left
from collections import deque
from threading import Lock, Thread
import math
import time
from startup_epoch import StartupEpoch

class MotionBuffer:
    def __init__(self):
        self.lock = Lock()
        self.startup = StartupEpoch()
        self.attitudes = deque(maxlen=256)
        self.imu = deque(maxlen=512)
        self.wheel = deque(maxlen=256)
        self.overflow = 0
        self.late = 0
        self.rejected = 0
        self.reset = False
        self.total = 0
        self.max_batch = 0
        self.stamps = {}

    def remember_attitude(self, stamp, pitch, roll):
        if not all(math.isfinite(x) for x in (stamp, pitch, roll)):
            return
        with self.lock:
            if self.attitudes and stamp < self.attitudes[-1][0]:
                self.attitudes.clear()
            if not self.attitudes or stamp > self.attitudes[-1][0]:
                self.attitudes.append((stamp,pitch,roll))

    def attitudes_at(self, scan_stamp, camera_stamp):
        with self.lock:
            rows=list(self.attitudes)
        times=[r[0] for r in rows]
        result=[]
        for t in (scan_stamp,camera_stamp):
            i=bisect_left(times,t)
            if i<len(rows) and abs(times[i]-t)<1e-7:
                result.append(rows[i][1:])
                continue
            if i==0 or i==len(rows) or times[i]-times[i-1]>.06:
                return None
            f=(t-times[i-1])/(times[i]-times[i-1])
            result.append(tuple(a+f*math.atan2(math.sin(b-a),math.cos(b-a))
                                for a,b in zip(rows[i-1][1:],rows[i][1:])))
        return result

    def put(self, key, stamp, value):
        with self.lock:
            self.startup.observe(key,stamp,value,time.monotonic())
            if not math.isfinite(stamp) or not math.isfinite(value):
                self.rejected += 1
                self.reset = True
                return
            prev = self.stamps.get(key)
            if prev is not None and stamp < prev:
                self.reset = True
                self.rejected += 1
                return
            if prev == stamp:
                return
            self.stamps[key] = stamp
            q = getattr(self, key)
            if len(q) == q.maxlen:
                self.overflow += 1
                self.reset = True
            q.append((stamp, value))

    def establish_startup_epoch(self,guard,clock,wall):
        with self.lock:
            if self.startup.committed:return True
            if not self.startup.qualify(clock,wall):return False
            # A genuinely new guard only. Never discard or reanchor paint,
            # valid motion, or a latched failure after initialization.
            if (guard._motion_stamp is not None or guard.frames or guard._history
                    or not guard._registration_valid):
                self.startup.reason='guard_already_initialized';return False
            wheels=list(self.wheel)
            ready=[z for z in self.imu if wheels and wheels[0][0]<=z[0]<=wheels[-1][0]]
            if not ready or len(wheels)<2:return False
            epoch,yaw=ready[-1]
            bound=bisect_left([z[0]for z in wheels],epoch)
            if bound==0 and wheels[0][0]!=epoch:return False
            a,b=(wheels[bound],wheels[bound]) if wheels[bound][0]==epoch else wheels[bound-1:bound+1]
            if b[0]-a[0]>.06 or max(abs(a[1]),abs(b[1]))>.01:return False
            speed=a[1] if a[0]==b[0] else a[1]+(b[1]-a[1])*(epoch-a[0])/(b[0]-a[0])
            # Discard only certified pre-motion buffered startup samples.
            self.imu=deque((z for z in self.imu if z[0]>epoch),maxlen=512)
            self.wheel=deque((z for z in self.wheel if z[0]>=a[0]),maxlen=256)
            self.reset=False
            guard.motion(epoch,yaw,speed,wheel_stamp=epoch)
            if not guard._registration_valid:return False
            self.startup.committed=True;self.startup.epoch=epoch
            self.startup.reason='committed_once_before_paint_or_motion'
            return True

    def apply(self, guard):
        with self.lock:
            if self.reset:
                guard.invalidate_ingress()
                return
            if len(self.wheel) < 2 or not self.imu:
                return
            wheels = list(self.wheel)
            stamps = [w[0] for w in wheels]
            ready = []
            while self.imu and self.imu[0][0] <= stamps[-1]:
                t, yaw = self.imu.popleft()
                bound = bisect_left(stamps, t)
                if bound == 0 and stamps[0] != t:
                    self.late += 1
                    continue
                if stamps[bound] == t:
                    speed = wheels[bound][1]
                else:
                    a, b = wheels[bound-1:bound+1]
                    if b[0] - a[0] > .12:
                        guard.invalidate_ingress()
                        return
                    speed = a[1] + (b[1]-a[1]) * ((t-a[0])/(b[0]-a[0]))
                ready.append((t, yaw, speed))
            # Keep the older bracket with the next not-yet-paired IMU. In
            # normal operation IMU is faster, but wheel messages may arrive first.
            earliest = self.imu[0][0] if self.imu else self.stamps.get('imu', -math.inf)
            while len(self.wheel) > 2 and self.wheel[1][0] <= earliest:
                self.wheel.popleft()
            self.total += len(ready)
            self.max_batch = max(self.max_batch, len(ready))
        for t, yaw, speed in ready:
            guard.motion(t, yaw, speed, wheel_stamp=t)

    def status(self):
        with self.lock:
            return dict(startup_epoch=self.startup.status(),integrated=self.total,max_batch=self.max_batch,overflow=self.overflow,
                        discarded_before_first_wheel=self.late,rejected=self.rejected,
                        latest=dict(self.stamps))

class MotionIngress:
    def __init__(self):
        from rclpy.node import Node
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Imu
        from nav_msgs.msg import Odometry

        self.buffer = MotionBuffer()
        self.node = Node('rutgers_onboard_motion')
        self.executor = SingleThreadedExecutor()
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST,depth=256)
        def time_s(m):
            return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        def imu(m):
            q = m.orientation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            pitch=math.asin(max(-1.,min(1.,2*(q.w*q.y-q.z*q.x))))
            roll=math.atan2(2*(q.w*q.x+q.y*q.z),1-2*(q.x*q.x+q.y*q.y))
            self.buffer.remember_attitude(time_s(m),pitch,roll)
            self.buffer.put('imu',time_s(m),yaw)
        def wheel(m):
            self.buffer.put('wheel',time_s(m),m.twist.twist.linear.x)
        self.node.create_subscription(Imu,'/igvc/imu',imu,qos)
        self.node.create_subscription(Odometry,'/odom',wheel,qos)
        self.executor.add_node(self.node)
        self.thread = Thread(target=self.executor.spin,name='imu-wheel-receive',daemon=True)
        self.thread.start()

    def close(self):
        self.executor.shutdown(timeout_sec=2.)
        self.thread.join(timeout=2.)
        self.node.destroy_node()
