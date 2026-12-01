"""Independent current-camera stripe evidence in the wheel/raw-IMU local frame."""
from collections import deque
import math
import numpy as np
from lane_memory import _RailField,_paths

def wrap(x):return math.atan2(math.sin(x),math.cos(x))
class RegisteredViews:
    def __init__(self):self.frames=deque(maxlen=32);self.last=-math.inf
    def observe(self,stamp,pose,points,ranges,scan_stamp):
        if stamp-self.last<.10 or pose is None or abs(stamp-scan_stamp)>.20:return False
        self.last=stamp;p=np.asarray(points);ranges=np.asarray(ranges)
        if ranges.shape!=(360,) or p.ndim!=2 or p.shape[1]!=4 or not np.all(np.isfinite(pose)):return False
        p=p[(p[:,0]>.8)&(p[:,0]<6.3)&(abs(p[:,1])<4.5)]
        if not len(p):return False
        rays=np.rint(np.rad2deg(np.arctan2(p[:,1],p[:,0]))+180).astype(int)%360
        depth=np.minimum.reduce([ranges[(rays+d)%360] for d in [-1,0,1]])
        p=p[np.hypot(p[:,0],p[:,1])<depth+.08]
        if not len(p):return False
        _,ids=np.unique(np.floor(p[:,:2]/.10).astype(int),axis=0,return_index=True);p=p[ids][:600];x,y,h=pose;c,s=math.cos(h),math.sin(h);c2,s2=math.cos(2*h),math.sin(2*h)
        world=np.column_stack((x+c*p[:,0]-s*p[:,1],y+s*p[:,0]+c*p[:,1],c2*p[:,2]-s2*p[:,3],s2*p[:,2]+c2*p[:,3]));self.frames.append((stamp,h,world));return True
    def support(self,model,pose,target_heading,width,*,now=None):
        report=dict(valid=False,boundary_stamp_counts=[0,0],distinct_supporting_stamps=0,yaw_span_rad=0.)
        if model is None or len(model)!=5 or not all(map(math.isfinite,model)) or pose is None:return report
        h,d,k,onset,w=model;x,y,yaw=pose
        if abs(h)>.60 or abs(d)>.60 or abs(w-width)>.55 or not 3.<=w<=4.6 or abs(wrap(yaw+h-target_heading))>.55:return report
        stations=np.arange(.55,5.61,.25,dtype=np.float32);xx,yy,nx,ny=_paths(np.array([model]),stations);xx,yy,nx,ny=[q[0] for q in [xx,yy,nx,ny]];counts=[0,0];stamps=set();headings=[];near=0
        c,s=math.cos(yaw),math.sin(yaw);c2,s2=math.cos(2*yaw),math.sin(2*yaw)
        for stamp,heading,cloud in self.frames:
            if now is not None and not 0<=now-stamp<=4.:continue
            dx=cloud[:,0]-x;dy=cloud[:,1]-y
            local=np.column_stack((c*dx+s*dy,-s*dx+c*dy,c2*cloud[:,2]+s2*cloud[:,3],-s2*cloud[:,2]+c2*cloud[:,3],np.ones(len(cloud))))
            field=_RailField(local)
            if not field.present:continue
            used=False
            for idx,side in enumerate([-1,1]):
                hit=field.support(xx+side*w*.5*nx,yy+side*w*.5*ny,nx,ny)>.45
                ids=np.flatnonzero(hit)
                if len(ids)>=5 and stations[ids[-1]]-stations[ids[0]]>=.9:
                    counts[idx]+=1;used=True
                    near=max(near,int(sum(hit&(stations<2.6))))
            if used:stamps.add(stamp);headings.append(heading)
        span=max((abs(wrap(a-b)) for a in headings for b in headings),default=0.)
        report.update(boundary_stamp_counts=counts,distinct_supporting_stamps=len(stamps),yaw_span_rad=span,near_supported_stations=near)
        report['valid']=min(counts)>=2 and len(stamps)>=4 and (span>=.22 or min(counts)>=4) and near>=3
        return report
