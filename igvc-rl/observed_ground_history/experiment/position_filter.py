"""Estimate ENU translation from live speed and yaw, corrected by fresh GNSS fixes."""
import math

class OnboardPosition:
    def __init__(self):
        self.xy=None
        self.t=None
        self.fix=None

    def update(self,t,x,y,yaw,speed,fix_stamp):
        if self.xy is None or t < self.t or t-self.t > .8:
            self.xy=(x,y)
            self.t=t
            self.fix=fix_stamp
            return self.xy
        dt=t-self.t
        self.t=t
        px=self.xy[0]+speed*dt*math.cos(yaw)
        py=self.xy[1]+speed*dt*math.sin(yaw)
        if fix_stamp!=self.fix:
            interval=max(.025,min(.5,fix_stamp-self.fix))
            self.fix=fix_stamp
            dx,dy=x-px,y-py
            # Bound the influence of one fix while wheel/IMU motion continues.
            gain=(1-math.exp(-interval/.62))*min(1.,.65/max(.01,math.hypot(dx,dy)))
            px+=gain*dx;py+=gain*dy
        self.xy=(px,py)
        return self.xy
