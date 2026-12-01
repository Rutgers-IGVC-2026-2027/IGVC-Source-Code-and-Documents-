"""Use IMU-measured tilt to follow a sustained ramp grade at reduced speed."""
import math

def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))

class GradeAxis:
    def __init__(self):
        self.axis=None
        self.candidate=None
        self.last_tilt=None
        self.start=None

    def update(self,t,pose,pitch,roll,v,w,model,hazards):
        x,y,h=pose
        tilt_sign=1 if pitch<0 else -1
        credible=.058<abs(pitch)<.20 and abs(roll)<.14
        if credible:
            correction=math.atan2(tilt_sign*math.sin(roll),-tilt_sign*math.sin(pitch))
            measured=wrap(h+correction)
            if abs(correction)<1.05:
                if self.candidate is None or t-self.candidate[2]>.35 or abs(wrap(measured-self.candidate[0]))>.17:
                    self.candidate=(measured,t,t)
                else:
                    old,since,_=self.candidate
                    filtered=wrap(old+.28*wrap(measured-old))
                    self.candidate=(filtered,since,t)
                    if t-since>.18:
                        self.axis=filtered
                        self.last_tilt=t
                        self.start=(x,y)
        if self.axis is None:return v,w,None
        if t-self.last_tilt>2.4 or math.hypot(x-self.start[0],y-self.start[1])>1.0:
            self.axis=None
            return v,w,None
        error=wrap(self.axis-h)
        # Preserve the independent obstacle braking and turn-in-place decisions.
        if v<.16 or abs(error)>.99 or any(-.35<q['x_m']<1.9 and abs(q['y_m'])<.95 for q in hazards):
            return v,w,None
        centering=0.
        if model is not None and len(model)==5:
            mh,d,_,_,width=model
            if abs(wrap(mh-error))<.36 and abs(d)+.58<width/2:
                centering=max(-.22,min(.22,.38*d))
        speed=min(v,.52 if abs(error)<.21 else .32)
        turn=max(-.80,min(.80,1.7*error+centering))
        return speed,turn,dict(heading_error=error,axis=self.axis,age_s=t-self.last_tilt,centering=centering)
