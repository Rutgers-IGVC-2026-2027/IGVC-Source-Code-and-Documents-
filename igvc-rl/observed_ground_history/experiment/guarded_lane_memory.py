"""QA candidate: a two-stamp current-frame escape from a conflicting prior.
Drop-in API: replace LaneMemory() with GuardedLaneMemory(). No truth input.
"""
import math
import numpy as np
from lane_memory import LaneMemory,_RailField,_paths,_STATIONS,_STATION_WEIGHT

class GuardedLaneMemory(LaneMemory):
    def __init__(self):
        super().__init__();self.reacquiring=False;self._fresh_field=None;self._pending=None;self.reset_events=[];self.last_comparison={}
    def _field(self,current,pose,t):
        self._fresh_field=_RailField(np.column_stack((current,np.ones(len(current),np.float32))))
        return super()._field(current,pose,t)
    def _fit(self,field,prior):
        existing=super()._fit(field,prior)
        live=self._fresh_field
        if prior is None or live is None or not live.present:return existing
        fresh=super()._fit(live,None)
        x,y,nx,ny=_paths(fresh[None],_STATIONS);half=fresh[4]/2
        supports=[float((live.support(x+side*half*nx,y+side*half*ny,nx,ny)*_STATION_WEIGHT).sum()) for side in (-1,1)]
        old_score=float(self._score(existing[None],live,None)[0]);new_score=float(self._score(fresh[None],live,None)[0])
        old_y=self._at_lookahead(existing)[0];new_y=self._at_lookahead(fresh)[0]
        strong=min(supports)>=.85 and sum(supports)>=5.
        conflict=abs(new_y-old_y)>.75 and new_score-old_score>3.
        self.last_comparison=dict(stamp=self._last_stamp,support=supports,old_y=old_y,new_y=new_y,score_gain=new_score-old_score,strong=strong,conflict=conflict)
        # A strong pair can also belong to the adjacent lane. A robot that
        # has been continuously following a rail cannot jump across it in
        # two camera stamps. Compare the center at the robot, independently
        # of how the candidates curve at their 2 m lookahead.
        current_center_shift=abs(float(existing[1]-fresh[1]))
        heading_shift=abs(math.atan2(math.sin(existing[0]-fresh[0]),math.cos(existing[0]-fresh[0])))
        if not self.reacquiring and (current_center_shift>.65 or heading_shift>.60):
            self._pending=None
            return existing
        if not(strong and conflict):self._pending=None;return existing
        x,y,yaw=self._pose;heading=yaw+float(fresh[0]);normal=np.array([-math.sin(heading),math.cos(heading)]);center=np.array([x,y])+float(fresh[1])*normal
        candidate=(self._last_stamp,center,heading)
        if self._pending is not None:
            t0,c0,h0=self._pending;dt=self._last_stamp-t0
            dh=abs(math.atan2(math.sin(heading-h0),math.cos(heading-h0)))
            lateral=abs(float((center-c0)@normal))
            if .025<=dt<=.25 and dh<.30 and lateral<.45:
                self.reset_events.append(dict(self.last_comparison,heading_step=dh,lateral_step=lateral))
                self._prior=None
                # Retain the newest current stamp only; all other history is stale.
                if self._history:
                    newest=self._history[-1];self._history.clear();self._history.append(newest)
                self._pending=None
                return fresh
        self._pending=candidate
        return existing
