"""Fit a turn directly to the observed outside stripe when its mate is out of view."""
import math
import numpy as np

def fit_outer(points,model,support):
    if model is None or len(support)!=2 or len(points)<12:return None
    h,d,k,onset,width=model
    if abs(k)<.13 or abs(h)>.85 or abs(d)>.85:return None
    side=-1 if k>0 else 1
    strength,weak=(support if side==1 else support[::-1])
    if strength<3.0 or weak>strength*.35:return None
    # Match the current visible edge against the lane estimate. The fit is
    # computed from measured pixels only, independent of the estimator prior.
    pts=points[(points[:,0]>.95)&(points[:,0]<5.6)]
    if len(pts)<12:return None
    s=np.linspace(.0,6.2,33)
    phi=k*np.maximum(s-onset,0.)
    u=np.minimum(s,onset)+np.maximum(s-onset,0.)*np.sinc(phi/np.pi)
    v=d+.5*k*np.maximum(s-onset,0.)**2*np.sinc(.5*phi/np.pi)**2
    yaw=h+phi
    edge=np.column_stack((np.cos(h)*u-np.sin(h)*v-side*width/2*np.sin(yaw),
                          np.sin(h)*u+np.cos(h)*v+side*width/2*np.cos(yaw)))
    dif=pts[:,None,:2]-edge
    size=np.sum(dif*dif,axis=2);ids=np.argmin(size,axis=1)
    tangent=pts[:,2]*np.cos(2*yaw[ids])+pts[:,3]*np.sin(2*yaw[ids])
    good=(size.min(axis=1)<.30**2)&(tangent>.75)
    p=pts[good,:2]
    if len(p)<14 or np.ptp(s[ids[good]])<2.4:return None
    # Orient each measured tangent roughly along the predicted rail.
    a=.5*np.arctan2(pts[good,3],pts[good,2])
    a+=np.where(np.cos(a-yaw[ids[good]])<0,np.pi,0.)
    n=np.column_stack((-np.sin(a),np.cos(a)))
    # Intersection of oriented normals, fitted robustly through both pixel
    # displacement and tangent. One scalar signed radius for all observations.
    def circle(p,n):
        p0=p.mean(axis=0);n0=n.mean(axis=0)
        r=-np.sum((p-p0)*(n-n0))/max(1.e-6,np.sum((n-n0)**2))
        return p0+r*n0,r
    center,r=circle(p,n)
    radial=np.linalg.norm(p-center,axis=1)
    keep=(abs(radial-abs(r))<.21)&(np.sum((center-p)*n,axis=1)*np.sign(r)>.90*radial)
    if keep.sum()<14:return None
    center,r=circle(p[keep],n[keep])
    residual=np.percentile(abs(np.linalg.norm(p[keep]-center,axis=1)-abs(r)),80)
    if np.sign(r)!=np.sign(k) or not 2.8<abs(r)<8. or residual>.11:return None
    lane_r=abs(r)-width/2
    error=float(np.linalg.norm(center))-lane_r
    if not 1.35<lane_r<6. or abs(error)>.9:return None
    return tuple(center),lane_r,int(np.sign(r)),float(residual),len(p[keep])

class OutsideTurn:
    """Hold a consistent metric arc briefly across a missing outside stripe."""
    def __init__(self):
        self.pending=None
        self.arc=None
        self.last_fit=-math.inf
        self.good_since=None

    def command(self,t,pose,points,model,support,raw,v,w,hazards):
        x,y,h=pose
        if self.arc is not None:
            ax,ay,r,sign,stamp,ox,oy=self.arc
            if t-stamp>8.0 or math.hypot(x-ox,y-oy)>4.4:
                self.arc=None
        if t-self.last_fit>=.14:
            self.last_fit=t
            fit=fit_outer(points,model,support)
            if fit is not None and fit[1]<3.5 and fit[3]<.085:
                (cx,cy),r,sign,_,_=fit
                ax=x+math.cos(h)*cx-math.sin(h)*cy
                ay=y+math.sin(h)*cx+math.cos(h)*cy
                previous=self.pending
                agrees=previous and sign==previous[3] and 0<t-previous[4]<.6 and math.hypot(ax-previous[0],ay-previous[1])<.60 and abs(r-previous[2])<.55
                since=previous[5] if agrees else t
                self.pending=(ax,ay,r,sign,t,since)
                if agrees and t-since>=.28:
                    if self.arc is None or (self.arc[3]==sign and math.hypot(ax-self.arc[0],ay-self.arc[1])<.85):
                        self.arc=(ax,ay,r,sign,t,x,y)
        if self.arc is None:return v,w,None
        ax,ay,r,sign,stamp,ox,oy=self.arc
        a=math.atan2(y-ay,x-ax)
        tangent=a+sign*math.pi/2
        heading_error=math.atan2(math.sin(tangent-h),math.cos(tangent-h))
        if len(support)==2 and min(support)>1.1 and raw>.55 and model is not None and abs(heading_error-model[0])<.4:
            if self.good_since is None:self.good_since=t
            if t-self.good_since>.28:
                self.arc=None
                return v,w,None
        else:self.good_since=None
        if t-stamp<.30 or v<.18 or raw>.46 or abs(heading_error)>1.05 or abs(math.hypot(x-ax,y-ay)-r)>1.05:
            return v,w,None
        if any(-.45<q['x_m']<2.5 and abs(q['y_m'])<1.18 for q in hazards):
            return v,w,None
        look=1.25
        tx=ax+r*math.cos(a+sign*look/r)-x
        ty=ay+r*math.sin(a+sign*look/r)-y
        forward=tx*math.cos(h)+ty*math.sin(h)
        if forward<.4:return v,w,None
        lateral=-math.sin(h)*tx+math.cos(h)*ty
        k=2*lateral/max(.30,tx*tx+ty*ty)
        speed=min(v,.56)
        steer=speed*(1.28*k+.16*sign/r)+.24*heading_error
        if sign*(steer/speed-w/v)<.22:
            return v,w,None
        return speed,float(np.clip(steer,-.98,.98)),dict(radius=r,age=t-stamp,cross_track=math.hypot(x-ax,y-ay)-r,heading_error=heading_error)
