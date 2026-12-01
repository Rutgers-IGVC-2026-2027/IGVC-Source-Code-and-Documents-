"""Estimate the visible forward ground cross-section from the live multibeam lidar."""
import math
import numpy as np

class GroundProfile:
    def __init__(self,x,z,roughness):
        self.x=x
        self.z=z
        self.roughness=roughness

    @classmethod
    def observe(cls,x,y,z):
        # The calibrated sensor sits 0.60 m above a level floor. Look down
        # the center corridor. Suppress vertical surfaces by measuring the
        # lower cluster of lidar returns separately at each forward distance.
        valid=(x>.65)&(x<10.)&(np.abs(y)<1.05)&(z>-.99)&(z<-.14)&np.isfinite(x+y+z)
        if np.sum(valid)<65:return None
        xs=x[valid]; ys=y[valid]; zs=z[valid]+.60
        order=np.argsort(xs);xs=xs[order];ys=ys[order];zs=zs[order]
        knots=[];heights=[];scatter=[]
        for c in np.arange(1.,9.51,.50):
            a,b=np.searchsorted(xs,[c-.31,c+.31])
            if b-a<8:continue
            l=ys[a:b]
            if not np.any(l<-.13) or not np.any(l>.13):continue
            vals=zs[a:b]
            lo,mid,hi=np.percentile(vals,(12,35,65))
            if hi-lo>.15:continue
            knots.append(float(np.median(xs[a:b])));heights.append(float(mid));scatter.append(float(hi-lo))
        if len(knots)<6 or knots[0]>1.7 or knots[-1]<4.5:return None
        knots=np.asarray(knots);heights=np.asarray(heights)
        if np.max(np.diff(knots[knots<5.]))>1.55 or np.any(abs(np.diff(heights)/np.diff(knots))>.48):
            return None
        return cls(knots,heights,float(np.median(scatter)))

    def at_exposure(self,scan_pose,camera_pose,attitudes):
        """Express lidar ground knots in the camera exposure's body frame."""
        if scan_pose is None or camera_pose is None or attitudes is None:
            return None
        def rotation(yaw,pitch,roll):
            cy,sy=math.cos(yaw),math.sin(yaw)
            cp,sp=math.cos(pitch),math.sin(pitch)
            cr,sr=math.cos(roll),math.sin(roll)
            return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                             [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],
                             [-sp,cp*sr,cp*cr]])
        (ps,rs),(pc,rc)=attitudes
        delta=np.asarray(camera_pose[:2])-scan_pose[:2]
        dyaw=math.atan2(math.sin(camera_pose[2]-scan_pose[2]),math.cos(camera_pose[2]-scan_pose[2]))
        midyaw=scan_pose[2]+.5*dyaw
        forward=delta[0]*math.cos(midyaw)+delta[1]*math.sin(midyaw)
        dz=-forward*math.tan(.5*(ps+pc))
        # GroundProfile.z uses a floor reference .30 m below the body origin.
        knots=np.column_stack((self.x,np.zeros_like(self.x),self.z-.30))
        world=knots@rotation(scan_pose[2],ps,rs).T
        points=(world-np.r_[delta,dz])@rotation(camera_pose[2],pc,rc)
        # The source profile samples a 2.10 m wide strip. Its one-dimensional
        # cross-section only supports the camera centerline inside that strip.
        valid=(abs(points[:,1])<1.05)&(points[:,0]>.0)
        if valid.sum()<6 or np.any(np.diff(points[valid,0])<=0.):
            return None
        return GroundProfile(points[valid,0],points[valid,2]+.30,self.roughness)

    def z_at(self,x):
        return np.interp(x,self.x,self.z)

    def need(self,pitch):
        # Preserve the tested level-plane projection when observations agree.
        near=self.x<6.
        if not near.any():return False
        mismatch=self.z[near]-np.sin(pitch)*self.x[near]
        return np.max(abs(mismatch))>.055 or abs(pitch)>.04

    def projection(self,gx,gy,width,height,camera_height,down,fov):
        focal=width/(2*math.tan(fov/2))
        vertical=camera_height-self.z_at(gx)
        c,s=math.cos(down),math.sin(down)
        depth=gx*c+vertical*s
        depth=np.where(gx>.65,depth,1.)
        return (((width-1)/2-focal*gy/depth).astype(np.float32),((height-1)/2+focal*(vertical*c-gx*s)/depth).astype(np.float32))

    def ground_points(self,u,v,width,height,camera_height,down,fov):
        focal=width/(2*math.tan(fov/2))
        du=(u.astype(np.float64)-(width-1)/2)/focal
        dv=(v.astype(np.float64)-(height-1)/2)/focal
        c,s=math.cos(down),math.sin(down)
        forward=c-s*dv; slope=(s+c*dv)/forward
        # Solve the ray/terrain intersection as a monotone per-row lookup.
        # When a crest hides distant ground, the first intersection wins.
        samples=np.arange(.5,14.001,.035)
        slopes=(camera_height-self.z_at(samples))/samples
        idx=np.flatnonzero(np.r_[True,np.diff(np.minimum.accumulate(slopes))<0])
        x=np.interp(slope,slopes[idx][::-1],samples[idx][::-1],left=np.inf,right=.49)
        with np.errstate(invalid="ignore",divide="ignore"):
            return x,-du*x/forward
