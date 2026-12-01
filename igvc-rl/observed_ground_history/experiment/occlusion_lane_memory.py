"""Reject RGB ground-paint samples behind current physical LiDAR BEFORE fitting.

Same ray neighborhood and+.08m visibility margin as existing RailGuard.remember.
No boundary inference, confidence promotion, physical return removal or map input.
"""
import math
import numpy as np
from adaptive_rails import AdaptiveLaneMemory

class OcclusionLaneMemory(AdaptiveLaneMemory):
    def __init__(self):
        super().__init__()
        self._visibility_scan=None
        self.visibility={}
        self.last_unfiltered_paint=np.empty((0,4),np.float32)
        self.last_occluded=np.empty(0,bool)

    def update(self,bgr,x,y,yaw,pitch,t,existing_perception,*,wheel_speed_mps=None,
               scan_ranges=None,scan_stamp=None):
        scan=None
        if (scan_ranges is not None and scan_stamp is not None
                and math.isfinite(scan_stamp) and math.isfinite(t)
                and abs(scan_stamp-t)<.18):
            candidate=np.asarray(scan_ranges)
            if candidate.shape==(360,) and not np.isnan(candidate).any() and np.all(candidate>0):
                scan=candidate
        self._visibility_scan=scan
        try:
            result=super().update(bgr,x,y,yaw,pitch,t,existing_perception,
                                 wheel_speed_mps=wheel_speed_mps)
        finally:
            self._visibility_scan=None
        if self.visibility:self.diagnostics['paint_visibility']=dict(self.visibility)
        return result

    def _paint(self,bgr,pitch):
        points=super()._paint(bgr,pitch)
        self.last_unfiltered_paint=points
        self.last_occluded=np.zeros(len(points),bool)
        scan=self._visibility_scan
        if scan is not None and len(points):
            px,py=points[:,:2].T
            ray=np.rint(np.rad2deg(np.arctan2(py,px))+180).astype(int)%360
            obstacle=np.minimum.reduce([scan[(ray+offset)%360] for offset in (-1,0,1)])
            self.last_occluded=np.hypot(px,py)>=obstacle+.08
        self.visibility=dict(applied=scan is not None,original_points=len(points),
                             removed=int(self.last_occluded.sum()),
                             visible_points=int((~self.last_occluded).sum()),
                             physical_scan_unchanged=True)
        return points[~self.last_occluded]
