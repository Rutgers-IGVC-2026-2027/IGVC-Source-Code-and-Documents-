"""One startup-only stationary sensor epoch; no recovery after issuing motion.

Qualify one continuous second of raw wheel/IMU evidence while commands remain
zero. No startup paint is accepted by the controller before commitment. Once
committed this class cannot clear failures, reset motion, or create a new epoch.
"""
from collections import deque
import math

class StartupEpoch:
    def __init__(self):
        self.samples={k:deque(maxlen=512) for k in ('imu','wheel')}
        self.last={}
        self.command_nonzero=False
        self.motion_seen=False
        self.committed=False
        self.epoch=None
        self.restarts=0
        self.reason='warming_stationary_streams'
        self.fatal=False

    def note_command(self,v,w):
        if not math.isfinite(v) or not math.isfinite(w) or v!=0. or w!=0.:
            self.command_nonzero=True

    def observe(self,key,stamp,value,wall):
        if self.committed:return
        if key not in self.samples:return
        if not all(math.isfinite(x) for x in (stamp,value,wall)):
            self.samples[key].clear();self.reason='invalid_sample';self.fatal=True;return
        prev=self.last.get(key)
        if key=='wheel' and abs(value)>.01:self.motion_seen=True
        if prev and stamp>prev[0] and key=='imu':
            delta=math.atan2(math.sin(value-prev[1]),math.cos(value-prev[1]))
            if abs(delta)>.002 or abs(delta)/(stamp-prev[0])>.02:self.motion_seen=True
        if prev and stamp<prev[0]:self.fatal=True;self.reason='regressed_sensor_stamp';return
        if prev and stamp==prev[0]:
            if value!=prev[1]:self.fatal=True;self.reason='changed_duplicate_sample'
            return
        if prev and (stamp<prev[0] or stamp-prev[0]>.06 or wall-prev[2]>.15):
            # Only pre-epoch proof is restarted. There is no paint/frame yet.
            self.samples[key].clear();self.restarts+=1
        self.last[key]=(stamp,value,wall)
        self.samples[key].append((stamp,value,wall))
        while len(self.samples[key])>1 and stamp-self.samples[key][0][0]>1.25:
            self.samples[key].popleft()

    def qualify(self,clock,wall):
        if self.committed:return True
        if self.fatal:return False
        if self.command_nonzero or self.motion_seen:
            self.reason='motion_seen_before_epoch';return False
        if clock is None or not math.isfinite(clock):return False
        for key,n in (('imu',80),('wheel',35)):
            z=self.samples[key]
            if len(z)<n or z[-1][0]-z[0][0]<1.0:
                self.reason='warming_stationary_streams';return False
            if not -.02<=clock-z[-1][0]<=.12 or not 0<=wall-z[-1][2]<=.12:
                self.reason='stale_stream';return False
        self.reason='stationary_epoch_ready';return True

    def status(self):
        return dict(committed=self.committed,epoch=self.epoch,reason=self.reason,
                    pre_epoch_window_restarts=self.restarts,motion_seen=self.motion_seen,
                    nonzero_command_seen=self.command_nonzero,fatal=self.fatal,
                    counts={k:len(v) for k,v in self.samples.items()})
