"""Passive deterministic inference on live BGR, measured motion and prior proposed steering."""
from pathlib import Path
import time
import numpy as np
from sensor_adapter import ground_paint_from_bgr,encode_rail_points,gate_missing_paint

class Shadow:
    def __init__(self,weights):
        try:
            archive = np.load(weights, allow_pickle=False)
        except FileNotFoundError:
            self.weights = None
            return
        with archive as f:
            self.weights=tuple(f[k].copy() for k in ('w1','b1','w2','b2','wa','ba'))
        self.previous=0.
        self.stamp=None
        self.last=None

    def action(self,obs):
        w,b,v,c,q,d=self.weights
        return np.tanh(np.tanh(np.tanh(obs@w.T+b)@v.T+c)@q.T+d)

    def observe(self,image,pitch,stamp,wheel,yaw_rate):
        if self.weights is None:
            return {"available": False, "reason": "weights_missing"}
        if stamp==self.stamp:return self.last
        start=time.perf_counter()
        points=ground_paint_from_bgr(image,pitch)
        obs=encode_rail_points(points,wheel,yaw_rate,self.previous)
        a=float(self.action(obs).item());limited,supported=gate_missing_paint(obs,a)
        self.previous=limited
        self.stamp=stamp
        self.last=dict(camera_stamp=stamp,action=a,gated_action=limited,visible_bins=int((obs[10:20]>.5).sum()),supported=supported,compute_ms=(time.perf_counter()-start)*1000)
        return self.last
