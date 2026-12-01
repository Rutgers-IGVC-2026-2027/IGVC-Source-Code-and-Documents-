"""Bounded camera observation pivot from registered, measured rail support.

No map, judge, route, target coordinate or unseen extension enters this module.
The caller supplies the existing full-body live pivot_clear callback each tick.
"""
import math
import numpy as np

def wrap(a):return math.atan2(math.sin(a),math.cos(a))

def certificate(sensor,estimate,stamp,pose):
    e=estimate or {};k=e.get('curvature',0.)
    if not (.30<=abs(k)<=.80 and e.get('score',0)>=.58 and e.get('margin',0)>=.24 and e.get('near_count',0)>=3 and e.get('far_count',0)>=4 and e.get('age_s',9)<.21):return None
    frames=[points for t,points in sensor.frames if 0<=stamp-t<=.85]
    if not frames:return None
    points=np.vstack(frames);x,y,h=pose;c,s=math.cos(h),math.sin(h);dx=points[:,0]-x;dy=points[:,1]-y;bx=c*dx+s*dy;by=-s*dx+c*dy
    stations=np.arange(.45,3.10,.22);angle=k*stations;px=np.sin(angle)/k;py=(1-np.cos(angle))/k
    distance=(px[:,None]-bx)**2+(py[:,None]-by)**2
    heading=np.cos(2*(angle[:,None]-(points[:,2]-h)))
    matches=(distance<.38**2)&(heading>.55);hit=np.any(matches,axis=1)
    # Support must occupy both near and outgoing portions; the proposed tangent
    # ends at an actually supported station, never the extrapolated model end.
    if sum(hit[stations<1.6])<3 or sum(hit[stations>=1.6])<3:return None
    extent=float(stations[np.flatnonzero(hit)[-1]])
    if extent<2.35:return None
    return dict(k=float(k),extent_m=extent,heading=wrap(h+k*extent),pose=tuple(pose),stamp=stamp,score=float(e['score']),margin=float(e['margin']))

class DenseView:
    def __init__(self):
        self.pending=None;self.anchor=None;self.active=None;self.last_stamp=None;self.cooldown=None;self.events=[];self.reacquire=None
    def command(self,t,stamp,pose,wheel,raw,model,support,arc,v,w,available,pivot_clear,*,motion_pose=None):
        if pose is None or not all(math.isfinite(float(q)) for q in (t,stamp,*pose,wheel,raw)):
            return (0.,0.,dict(phase='invalid_evidence_hold')) if self.active is not None else (v,w,None)
        camera_pose=pose
        x,y,h=motion_pose if motion_pose is not None else pose
        if not -.04<=t-stamp<=.20:
            return (0.,0.,dict(phase='stale_camera_hold')) if self.active is not None else (v,w,None)
        fresh=self.last_stamp is None or stamp>self.last_stamp
        if self.last_stamp is not None and stamp<self.last_stamp:
            self.pending=self.anchor=None
            if self.active is not None:return 0.,0.,dict(phase='stamp_discontinuity_hold')
        if fresh:self.last_stamp=stamp
        if self.active is not None:
            a=self.active
            if not available:return 0.,0.,dict(phase='eligibility_hold')
            if not pivot_clear():return 0.,0.,dict(phase='clearance_hold')
            err=wrap(a['target']-h)
            if t-a['started']>3.4 or abs(err)<.075:
                # A completed/expired peek is not permission to drive on the old
                # extrapolation. Require distinct current paired camera views.
                paired=(fresh and stamp>a['camera'] and raw>=.60 and model is not None and len(support)==2 and min(support)>=1.0 and abs(model[0])<.60 and abs(model[1])<.60)
                if paired:
                    if self.reacquire is None:self.reacquire=(stamp,1)
                    elif stamp>self.reacquire[0]:self.reacquire=(stamp,self.reacquire[1]+1)
                    if self.reacquire[1]>=2:
                        self.active=self.anchor=self.pending=None;self.cooldown=(x,y,t);self.reacquire=None
                        return 0.,0.,dict(phase='fresh_paired_reacquired')
                elif fresh:self.reacquire=None
                return 0.,0.,dict(phase='awaiting_observed_continuation',remaining=err)
            if abs(wheel)>.12:return 0.,0.,dict(phase='braking',remaining=err)
            return 0.,max(-.60,min(.60,1.65*err)),dict(phase='looking',remaining=err,observed_extent_m=a['extent_m'])
        if not available or arc is None:
            self.pending=self.anchor=None;return v,w,None
        e=arc.estimate or {};cert=certificate(arc.sensor,e,stamp,camera_pose) if fresh else None
        if cert is not None:
            agrees=self.pending is not None and 0<stamp-self.pending['stamp']<=.45 and cert['k']*self.pending['k']>0 and abs(wrap(cert['heading']-self.pending['heading']))<.35
            since=self.pending.get('since',self.pending['stamp']) if agrees else stamp;cert['since']=since;self.pending=cert
            if agrees and stamp-since>=.20:self.anchor=dict(cert)
        elif fresh:self.pending=None
        a=self.anchor
        if a is None:return v,w,None
        travel=math.hypot(x-a['pose'][0],y-a['pose'][1]);age=stamp-a['stamp'];err=wrap(a['heading']-h)
        if age<0 or age>2.1 or travel>min(1.5,a['extent_m']*.60) or abs(err)>1.50 or err*a['k']<=0:
            self.anchor=None;return v,w,None
        if self.cooldown and (t-self.cooldown[2]<7. or math.hypot(x-self.cooldown[0],y-self.cooldown[1])<2.8):return v,w,None
        failing=(cert is None and (e.get('score',0)<.54 or e.get('margin',0)<.16 or e.get('curvature',0)*a['k']<=0))
        # Intervene specifically when the outgoing part disappears while a
        # one-sided fitted corridor reverses the verified observed turn.
        conflict=(model is not None and len(support)==2 and max(support)>3.0 and min(support)<.18*max(support)
                  and abs(model[2])>=.18 and model[2]*a['k']<0
                  and e.get('near_count',0)>=4 and e.get('far_count',99)<=3)
        if not (fresh and failing and conflict and raw<=.50 and .28<=abs(err)<=1.50 and v>.20):return v,w,None
        # Check the same conservative circumscribed-body disk as existing look.
        # If blocked, brake instead of granting an unsafe pivot or forward arc.
        if not pivot_clear():return 0.,0.,dict(phase='opportunity_blocked',age_s=age,observed_extent_m=a['extent_m'])
        target=wrap(h+max(-.70,min(.70,err)))
        self.active=dict(target=target,started=t,camera=stamp,extent_m=a['extent_m']);event=dict(phase='start',t=t,camera_stamp=stamp,source_stamp=a['stamp'],requested_rotation=wrap(target-h),observed_extent_m=a['extent_m'],age_s=age,travel_m=travel);self.events.append(event)
        return 0.,0.,event
