"""Follow the last paired curve through an ambiguous corner, then reacquire rails."""
import math
import numpy as np

def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))

class ObservedCurve:
    def __init__(self):
        self.track=None
        self.previous=None
        self.latched=False
        self.good_since=None

    @staticmethod
    def path(model, pose):
        x,y,yaw=pose
        h,d,k,onset,width=model
        station=np.arange(-.6,5.81,.075)
        straight=np.minimum(station,onset)
        curved=station-straight
        theta=k*curved
        u=straight+curved*np.sinc(theta/np.pi)
        b=d+.5*k*curved**2*np.sinc(.5*theta/np.pi)**2
        c,s=math.cos(yaw+h),math.sin(yaw+h)
        return np.column_stack((x+c*u-s*b,y+s*u+c*b)),yaw+h+theta

    def command(self,clock,pose,raw,model,support,v,w,hazards):
        x,y,yaw=pose
        admissible=False
        if model is not None and len(support)==2:
            h,d,k,onset,width=model
            body=.46*abs(math.sin(h))+.37*abs(math.cos(h))
            admissible=abs(d)+body+.10 < width/2
            paired=admissible and min(support)>1.0 and sum(support)>5.0 and raw>.54
        else:
            paired=False
        if self.track:
            stamp,path,tangents,curvature=self.track
            nearest=int(np.argmin(np.sum((path-[x,y])**2,axis=1)))
            gap=float(np.linalg.norm(path[nearest]-[x,y]))
            if clock-stamp>15.0 or gap>1.30:
                self.track=None
                self.latched=False
            elif self.latched and paired:
                agrees=abs(wrap(yaw+h-tangents[nearest]))<.35 and abs(d)<1.15
                self.good_since=(self.good_since or clock) if agrees else None
                if self.good_since and clock-self.good_since>.35:
                    self.latched=False
                    self.track=None
            elif self.latched:
                self.good_since=None
        if paired and not self.latched:
            if abs(k)<.30:
                self.track=None
            elif self.previous and self.previous[1]*k>0 and clock-self.previous[0]<.45:
                path,tangents=self.path(model,pose)
                self.track=(clock,path,tangents,k)
            self.previous=(clock,k)
        if self.track is None:return v,w,None
        if raw<.45:self.latched=True
        if not self.latched or v<.16:return v,w,None
        if any(-.46<h['x_m']<2.4 and abs(h['y_m'])<1.15 for h in hazards):
            return v,w,None
        stamp,path,tangents,k=self.track
        nearest=int(np.argmin(np.sum((path-[x,y])**2,axis=1)))
        i=min(nearest+19,len(path)-1)
        dx,dy=path[i]-[x,y]
        forward=math.cos(yaw)*dx+math.sin(yaw)*dy
        side=-math.sin(yaw)*dx+math.cos(yaw)*dy
        error=wrap(tangents[i]-yaw)
        if nearest+12>=len(path) or forward<.30:
            # Rotate toward the last observed outgoing tangent while the camera
            # looks for its continuation. The caller verifies current clearance.
            return 0.,float(np.clip(1.25*error,-.65,.65)),{'phase':'reacquire','error':error,'age_s':clock-stamp,'track_error_m':float(np.linalg.norm(path[nearest]-[x,y]))}
        speed=min(v,.57)
        pursuit=float(np.clip(2*side/max(.3,dx*dx+dy*dy),-1.35,1.35))
        # Include observed curvature and measured skid in low-speed turn tracking.
        turn=speed*(1.32*pursuit+.22*k)+.28*wrap(tangents[nearest]-yaw)
        return speed,float(np.clip(turn,-.95,.95)),{'phase':'follow','k':k,'pursuit':pursuit,'target_y':float(side),'age_s':clock-stamp}

def pivot_free(position, ranges, hazards, paint_frames):
    # Check a circumscribed disk through the requested rotation. The robot
    # entered this location by driving forward on previously observed floor.
    if np.min(ranges)<.74 or any(math.hypot(h['x_m'],h['y_m'])<.66+h['radius_m'] for h in hazards):
        return False
    x,y=position
    recent=[cloud for ax,ay,_,cloud in paint_frames if (ax-x)**2+(ay-y)**2<20 and len(cloud)]
    if not recent:
        return False
    return all(np.min((cloud[:,0]-x)**2+(cloud[:,1]-y)**2)>.66**2 for cloud in recent)
