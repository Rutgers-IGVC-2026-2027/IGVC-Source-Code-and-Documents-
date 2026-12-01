"""Align a relative onboard IMU yaw to ENU using GNSS and wheel motion only."""
import math
from collections import deque
def wrap(x): return math.atan2(math.sin(x),math.cos(x))
class Heading:
    def __init__(self):
        self.history=deque()
        self.bias=None
        self.prev=None
        self.east=self.north=0.
        self.last_fix=None
    def update(self,t,x,y,relative,speed,fix_stamp):
        if self.prev is not None:
            dt=min(max(t-self.prev,0),.25)
            self.east+=speed*math.cos(relative)*dt
            self.north+=speed*math.sin(relative)*dt
        self.prev=t
        if self.last_fix!=fix_stamp:
            self.last_fix=fix_stamp
            self.history.append((t,x,y,self.east,self.north))
            while self.history and t-self.history[0][0]>4: self.history.popleft()
            if self.history:
                _,ax,ay,ae,an=self.history[0]
                delta=math.hypot(x-ax,y-ay)
                relative_delta=math.hypot(self.east-ae,self.north-an)
                if delta>1.5 and relative_delta>1.5 and .65<delta/relative_delta<1.45:
                    candidate=wrap(math.atan2(y-ay,x-ax)-math.atan2(self.north-an,self.east-ae))
                    self.bias=candidate if self.bias is None else wrap(self.bias+.04*wrap(candidate-self.bias))
        return wrap(relative+(self.bias or 0.))
