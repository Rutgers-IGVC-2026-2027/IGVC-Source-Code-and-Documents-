"""Check local swept paths against previously observed paint, lidar and painted discs."""
import math
from collections import deque

import cv2
import numpy as np


class RailGuard:
    resolution = .075
    length = np.arange(0, 2.61, .10, dtype=np.float32)
    curves = np.linspace(-1.5, 1.5, 25, dtype=np.float32)

    def __init__(self):
        self.frames = deque(maxlen=110)
        self.last_frame = -math.inf
        self.previous = 0.
        self.last_pose = None
        self.pivot_goal = None
        self.pivot_at = None
        self.departure = None
        self.exit_curve = 0.

    def remember(self, points, pose, stamp, ranges):
        if stamp - self.last_frame < .19:
            return
        x, y, yaw = pose
        if self.last_pose:
            ax,ay,ah=self.last_pose
            da=math.atan2(math.sin(yaw-ah),math.cos(yaw-ah))
            if math.hypot(x-ax,y-ay)<.13 and abs(da)<.13:return
        self.last_frame=stamp
        self.last_pose=pose
        if not len(points):
            return
        # Project the closest, best resolved parts of the observed stripes.
        # The controller suspends steering corrections at a detected finish stripe.
        points = points[(points[:,0]<5.4) & (points[:,0]>1.0)]
        # A reflective stripe on a barrel projects onto the ground behind
        # its real LiDAR return. Exclude those occluded samples when adding
        # paint to long-lived memory. The return itself stays in the obstacle grid.
        px,py=points[:,:2].T
        ray=np.rint(np.rad2deg(np.arctan2(py,px))+180).astype(int)%360
        obstacle=np.minimum.reduce([ranges[(ray+offset)%360] for offset in (-1,0,1)])
        visible=np.hypot(px,py)<obstacle+.08
        points=points[visible]
        if not len(points): return
        c,s = math.cos(yaw),math.sin(yaw)
        px,py=points[::2,:2].T
        self.frames.append((x,y,stamp,np.column_stack((x+c*px-s*py,y+s*px+c*py))))

    def steer(self, pose, stamp, v, w, hazards, ranges, finish=False, lane_heading=None, lane_model=None):
        rotational_pivot = self.pivot_goal is not None and abs(v) < .04 and abs(w) > 1e-4
        if finish or not self.frames or (v < .04 and not rotational_pivot):
            return v,w,{}
        x,y,yaw=pose
        c,s=math.cos(yaw),math.sin(yaw)
        keep=[cloud for ax,ay,_,cloud in self.frames if (ax-x)**2+(ay-y)**2 < 36 and len(cloud)]
        if not keep:
            return v,w,{}
        points=np.vstack(keep)
        dx,dy=points[:,0]-x,points[:,1]-y
        px=c*dx+s*dy
        py=-s*dx+c*dy
        cell=self.resolution
        # Ego map [-1,4.4] forwards, [-3.6,3.6] laterally.
        keep=(px>-.95)&(px<4.35)&(np.abs(py)<3.55)
        if not np.any(keep):
            return v,w,{}
        def grid(x,y):
            return (np.rint((x+1)/cell).astype(int).clip(0,72),
                    np.rint((y+3.6)/cell).astype(int).clip(0,96))
        surface=np.ones((97,73),np.uint8)
        ix,iy=grid(px[keep],py[keep])
        surface[iy,ix]=0
        # Fuse physical returns so a steering correction away from paint
        # cannot propose driving through a nearby barrel.
        for h in hazards:
            hx,hy=h['x_m'],h['y_m']
            if -.8<hx<4. and abs(hy)<3.3:
                gx,gy=grid(hx,hy)
                cv2.circle(surface,(int(gx),int(gy)),math.ceil(h['radius_m']/cell),0,-1)
        rays=np.flatnonzero((ranges<4.25)&(ranges>.47))
        if len(rays):
            angle=np.deg2rad(rays)-np.pi
            rx,ry=ranges[rays]*np.cos(angle),ranges[rays]*np.sin(angle)
            good=(rx>-.95)&(rx<4.35)&(np.abs(ry)<3.55)
            gx,gy=grid(rx[good],ry[good]);surface[gy,gx]=0
        distance=cv2.distanceTransform(surface,cv2.DIST_L2,5)*cell
        nominal=np.clip(w/max(.10,v),-2.,2.)
        curv=np.append(self.curves,nominal).astype(np.float32)[:,None]
        angle=curv*self.length
        cx=self.length*np.sinc(angle/np.pi)
        cy=.5*curv*self.length**2*np.sinc(.5*angle/np.pi)**2
        co,si=np.cos(angle),np.sin(angle)
        gap=np.full_like(cx,5.)
        for delta,radius in ((-.32,.405),(0.,.41),(.32,.405)):
            gx,gy=grid(cx+delta*co,cy+delta*si)
            gap=np.minimum(gap,distance[gy,gx]-radius)
        # A small registration offset at the present pose should still allow
        # a command that moves away from the camera-observed boundary.
        horizon=1.25+.42*v
        idx=int(np.searchsorted(self.length,horizon))
        nominal_gap=float(gap[-1,2:idx].min())
        if nominal_gap>.13 and self.pivot_goal is None and self.departure is None:
            self.previous=nominal
            return v,w,{'nominal_gap':nominal_gap,'action':'clear'}
        min_gap=gap[:,2:idx].min(axis=1)
        close=gap[:,2:]<.075
        free=np.where(close.any(axis=1),self.length[np.argmax(close,axis=1)+2],self.length[-1])
        score=3.*np.minimum(min_gap,.32)+1.8*np.minimum(free,2.)-.21*np.abs(curv[:,0]-nominal)-.12*np.abs(curv[:,0]-self.previous)
        score+=.55*np.minimum(gap[:,idx],.38)
        best=int(np.argmax(score))
        steer=float(curv[best,0]);self.previous=steer
        safe_speed=min(v,max(0.,math.sqrt(max(0.,1.6*(float(free[best])-.28))+.02)-.15))
        if nominal_gap<.04:
            safe_speed=min(safe_speed,.52)
        def body_gaps(xx, yy, angle):
            gaps=np.full(angle.shape,5.)
            for offset,r in ((-.32,.405),(0.,.41),(.32,.405)):
                gx,gy=grid(xx+offset*np.cos(angle),yy+offset*np.sin(angle))
                gaps=np.minimum(gaps,distance[gy,gx]-r)
            return gaps

        if self.departure is not None and v >= .04:
            bx,by,bt=self.departure
            traveled=math.hypot(x-bx,y-by)
            if traveled<.70 and stamp-bt<5.0:
                kk=self.exit_curve
                a=kk*self.length
                arcx=self.length*np.sinc(a/np.pi)
                arcy=.5*kk*self.length**2*np.sinc(.5*a/np.pi)**2
                departure_gap=body_gaps(arcx,arcy,a)
                if np.min(departure_gap[1:7])>.025:
                    depart_v=min(v,.34)
                    return depart_v,depart_v*kk,{'action':'depart','free':float(departure_gap[1:7].min())}
            self.departure=None

        if safe_speed<.12 or self.pivot_goal is not None:
            if self.pivot_at is not None and stamp-self.pivot_at>5.5:
                self.pivot_goal=None
            if self.pivot_goal is None and v >= .04:
                rotations=np.array([-1.25,-1.,-.76,-.55,-.34,.34,.55,.76,1.,1.25])
                options=np.array([-1.15,-.72,-.35,0.,.35,.72,1.15])
                rotations,options=np.meshgrid(rotations,options,indexing='ij')
                rot=rotations.ravel()[:,None]; kk=options.ravel()[:,None]
                arc=kk*self.length
                ax=self.length*np.sinc(arc/np.pi)
                ay=.5*kk*self.length**2*np.sinc(.5*arc/np.pi)**2
                xx=ax*np.cos(rot)-ay*np.sin(rot)
                yy=ax*np.sin(rot)+ay*np.cos(rot)
                ax_heading=rot+arc
                gaps=body_gaps(xx,yy,ax_heading)
                # Use a trusted near-body lane model to reject escape paths
                # outside its rails, including a gap between dashed markings.
                if lane_model is not None and abs(lane_model[1])<lane_model[4]*.5:
                    h,d,k,onset,width=lane_model
                    along=xx*np.cos(h)+yy*np.sin(h)
                    lateral=-xx*np.sin(h)+yy*np.cos(h)-d
                    center=.5*k*np.maximum(0.,along-onset)**2
                    body=.46*np.abs(np.sin(ax_heading-h))+.37*np.abs(np.cos(ax_heading-h))
                    gaps=np.minimum(gaps,width/2-.04-np.abs(lateral-center)-body+.08)
                collisions=gaps[:,1:]<.055
                open_length=np.where(collisions.any(axis=1),self.length[1:][np.argmax(collisions,axis=1)],self.length[-1])
                test_angles=rot*np.linspace(0,1,13)
                pivot_gaps=body_gaps(0.,0.,test_angles)
                safe_pivot=pivot_gaps.min(axis=1)>=np.minimum(.025,pivot_gaps[:,0])-.02
                heading=lane_heading if lane_heading is not None and math.isfinite(lane_heading) else 0.
                favor=2.8*np.minimum(open_length,2.1)+1.6*np.minimum(gaps[:,2:12].min(axis=1),.30)
                favor+=.55*(xx[:,12]*math.cos(heading)+yy[:,12]*math.sin(heading))
                favor-=.18*np.abs(rot[:,0])+.18*np.abs(kk[:,0])+.38*np.abs(rot[:,0]+kk[:,0]*.8-heading)
                favor=np.where(safe_pivot & (open_length>=.65),favor,-np.inf)
                idx=int(np.argmax(favor))
                if np.isfinite(favor[idx]):
                    self.pivot_goal=yaw+float(rot[idx,0]); self.pivot_at=stamp
                    self.exit_curve=float(kk[idx,0])
            if self.pivot_goal is not None:
                rel=math.atan2(math.sin(self.pivot_goal-yaw),math.cos(self.pivot_goal-yaw))
                angles=np.linspace(0.,rel,16)
                gaps=body_gaps(0.,0.,angles)
                if abs(rel)<.09:
                    self.pivot_goal=None
                    self.departure=(x,y,stamp)
                    return 0.,0.,{'action':'pivot_complete'}
                if gaps.min()>=min(.025,gaps[0])-.025:
                    checked_rate=float(np.clip(1.6*rel,-.75,.75))
                    return 0.,checked_rate,{'nominal_gap':nominal_gap,'action':'pivot','error':rel,'checked_rate':checked_rate}
                self.pivot_goal=None
            if safe_speed<.12:
                return 0.,0.,{'nominal_gap':nominal_gap,'action':'stop','free':float(free[best])}
        return safe_speed, float(np.clip(steer*safe_speed,-1.3,1.3)),{'nominal_gap':nominal_gap,'action':'steer','k':steer,'free':float(free[best])}
