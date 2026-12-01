"""Estimate a driven arc from local camera rail tangents and the assumed lane width."""
import math
from collections import deque

import numpy as np


class OffsetArc:
    # Vehicle-centred steering hypotheses. A sharp turn can be commanded at
    # low speed without translating to an arbitrarily shifted fitted lane.
    curvatures = np.linspace(-1.05, 1.05, 43, dtype=np.float32)
    stations = np.arange(.45, 3.31, .22, dtype=np.float32)

    def __init__(self):
        k = self.curvatures[:, None]
        s = self.stations[None, :]
        theta = k*s
        self.x = s*np.sinc(theta/np.pi)
        self.y = .5*k*s*s*np.sinc(theta/(2*np.pi))**2
        self.theta = theta
        self.frames = deque(maxlen=32)
        self.last = -math.inf
        self.previous = None

    def observe(self, stamp, xyh, paint, width):
        if stamp <= self.last or stamp-self.last < .12:
            return
        self.last = stamp
        if not np.all(np.isfinite(xyh)) or not 3.0 <= width <= 6.1:
            return
        p = np.asarray(paint)
        if p.ndim != 2 or p.shape[1] != 4:
            return
        p = p[(p[:, 0]>.85)&(p[:, 0]<6.3)&(np.abs(p[:,1])<4.4)]
        if len(p) < 6:
            return
        # A rail sample has no arrow. Both normal offsets are constructed;
        # only the offsets with continuous support ahead of the vehicle count.
        x,y,h=xyh
        a=.5*np.arctan2(p[:,3],p[:,2])+h
        cx=x+np.cos(h)*p[:,0]-np.sin(h)*p[:,1]
        cy=y+np.sin(h)*p[:,0]+np.cos(h)*p[:,1]
        nx=-np.sin(a)*width*.5
        ny=np.cos(a)*width*.5
        votes=np.column_stack((np.r_[cx+nx,cx-nx],np.r_[cy+ny,cy-ny],np.tile(a,2)))
        # Accumulate counts by occupied cells, not by the width in pixels of a stripe.
        _,take=np.unique(np.floor(votes[:,:2]/.12).astype(np.int32),axis=0,return_index=True)
        self.frames.append((stamp,votes[take]))

    def estimate(self, stamp, xyh):
        import cv2
        while self.frames and stamp-self.frames[0][0]>3.5:
            self.frames.popleft()
        if not self.frames:
            return None
        x,y,h=xyh
        points=np.vstack([p for _,p in self.frames])
        dx=points[:,0]-x
        dy=points[:,1]-y
        bx=math.cos(h)*dx+math.sin(h)*dy
        by=-math.sin(h)*dx+math.cos(h)*dy
        valid=(bx>-.1)&(bx<4.)&(abs(by)<3.4)
        if np.count_nonzero(valid)<8:
            return None
        gx=np.rint((bx[valid]+.2)/.075).astype(int)
        gy=np.rint((by[valid]+3.6)/.075).astype(int)
        mask=np.ones((99,62),np.uint8)
        mask[gy,gx]=0
        distances,labels=cv2.distanceTransformWithLabels(mask,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        headings=np.zeros(labels.max()+1)
        headings[labels[gy,gx]]=points[valid,2]-h
        ix=np.rint((self.x+.2)/.075).astype(int)
        iy=np.rint((self.y+3.6)/.075).astype(int)
        angular=np.cos(2*(self.theta-headings[labels[iy,ix]]))
        gap=distances[iy,ix]*.075
        quality=np.maximum(0.,1-gap/.50)*np.clip((angular-.1)/.9,0,1)
        weight=np.where(self.stations<2.9,1.,.65)
        score=quality@weight/weight.sum()-.036*np.abs(self.curvatures)
        best=int(score.argmax())
        k=float(self.curvatures[best]); hit=quality[best]>.41
        near=hit[self.stations<1.75].sum()
        far=hit[(self.stations>1.6)&(self.stations<3.2)].sum()
        opposite=float(score[(self.curvatures*k<=0)].max()) if k else float(score[best])
        return dict(curvature=k,score=float(score[best]),near_count=int(near),far_count=int(far),
                    margin=float(score[best]-opposite),age_s=stamp-self.frames[-1][0])


class ObservedRailTurn:
    """Track an observed arc briefly when the onboard camera loses one boundary."""

    def __init__(self):
        self.sensor=OffsetArc()
        self.anchor=None
        self.pending=None
        self.estimate_at=-math.inf
        self.estimate=None

    def command(self,t,pose,points,width,raw,v,w,hazards):
        if pose is None or not np.all(np.isfinite(pose)):
            self.anchor=None
            return v,w,None
        x,y,h=pose
        if t-self.estimate_at>=.12:
            self.sensor.observe(t,pose,points,width)
            self.estimate=self.sensor.estimate(t,pose)
            self.estimate_at=t
            e=self.estimate or {}
            k=e.get('curvature',0.)
            if (e.get('score',0.)>.52 and e.get('near_count',0)>=2 and e.get('far_count',0)>=3
                    and e.get('margin',0.)>.14 and abs(k)>=.24 and e.get('age_s',10.)<.28):
                same=self.pending is not None and 0<t-self.pending[0]<.35 and abs(k-self.pending[1])<.17
                since=self.pending[2] if same else t
                self.pending=t,k,since
                if same and t-since>=.24:
                    self.anchor=(x,y,h,k,t)
            else:
                self.pending=None
        if self.anchor is None:
            return v,w,None
        ax,ay,ah,k,at=self.anchor
        if t<at or t-at>5. or math.hypot(x-ax,y-ay)>2.6 or raw>.5:
            self.anchor=None
            return v,w,None
        if raw>.34 or v<.16:
            return v,w,None
        # Anchor's path is bounded by the measured forward support. Never
        # continue an assumed circle after the end of the observed segment.
        local_x=(x-ax)*math.cos(ah)+(y-ay)*math.sin(ah)
        local_y=-(x-ax)*math.sin(ah)+(y-ay)*math.cos(ah)
        station=math.atan2(k*local_x,1-k*local_y)/k
        look=min(3.05,max(0.,station)+1.35)
        tx=math.sin(k*look)/k-local_x
        ty=(1-math.cos(k*look))/k-local_y
        yaw=h-ah
        ahead=tx*math.cos(yaw)+ty*math.sin(yaw)
        lateral=-tx*math.sin(yaw)+ty*math.cos(yaw)
        if abs(station)>2.6 or ahead<.38 or abs(lateral)>1.65:
            return v,w,None
        pursuit=2*lateral/max(.3,tx*tx+ty*ty)
        if pursuit*k<=0 or abs(pursuit)<.2:
            return v,w,None
        # Preserve the obstacle navigator's choice beside an overlapping drum.
        for obstacle in hazards:
            if -.45<obstacle['x_m']<2.25 and abs(obstacle['y_m'])<.68+obstacle['radius_m']:
                return v,w,None
        speed=min(v,.62)
        target=np.clip(1.35*pursuit,-1.42,1.42)
        steer=float(speed*target)
        return speed,steer,{'k':k,'pursuit':pursuit,'age':t-at,'station':station,'forward':ahead,
                            'support':self.estimate,'nominal_v':v,'nominal_w':w}
