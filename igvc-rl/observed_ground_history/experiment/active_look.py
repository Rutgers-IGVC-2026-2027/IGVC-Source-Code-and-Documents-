"""Actively look into a visual turn after the observed outer rail begins disappearing."""
import math
from collections import deque

def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))

class CornerLook:
    def __init__(self):
        self.history=deque()
        self.target=None
        self.started=None
        self.origin=None
        self.last_scan=None
        self.weak_since=None

    def update(self,t,pose,wheel,raw,model,support,v,w,available,pivot_clear):
        x,y,yaw=pose
        sign=0
        if model is not None and len(support)==2:
            h,d,k,onset,width=model
            strongest=max(support); side=1 if support[0]>support[1] else -1
            if strongest>2.8 and min(support)<.33*strongest and abs(k)>.17 and side*k<0 and abs(h)<.68 and abs(d)<.75:
                sign=1 if k>0 else -1
        self.history.append((t,yaw,sign))
        while self.history and t-self.history[0][0]>2.7:self.history.popleft()
        if self.target is not None:
            if not available or not pivot_clear() or t-self.started>4.:
                self.target=None
                return 0.,0.,{'phase':'aborted'}
            if abs(wheel)>.14:
                return 0.,0.,{'phase':'braking'}
            err=wrap(self.target-yaw)
            if abs(err)<.075:
                self.target=None
                return 0.,0.,{'phase':'observed'}
            return 0.,max(-.72,min(.72,1.8*err)),{'phase':'looking','angle_remaining':err}
        self.weak_since=(self.weak_since if self.weak_since is not None else t) if raw<=.33 else None
        if not available or v<.28 or self.weak_since is None or t-self.weak_since<.12:return v,w,None
        if self.last_scan and (math.hypot(x-self.last_scan[0],y-self.last_scan[1])<2.7 or t-self.last_scan[2]<5.5):return v,w,None
        if len(self.history)<7 or t-self.history[0][0]<1.2:return v,w,None
        turn=wrap(yaw-self.history[0][1]);direction=1 if turn>0 else -1
        if abs(turn)<.34 or sum(s==direction for _,_,s in self.history)<len(self.history)*.53:return v,w,None
        if not pivot_clear():return v,w,None
        self.last_scan=(x,y,t);self.started=t
        self.target=wrap(yaw+direction*max(.48,min(.76,abs(turn))))
        return 0.,0.,{'phase':'start','turn':turn,'requested_yaw':self.target}
