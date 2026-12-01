"""Match an old nonmetric grade view to a now verified finite stripe by its camera line."""
import math
from collections import OrderedDict
import numpy as np

class StripeHistory:
    def __init__(self):
        self.history=OrderedDict()
        self.last=None
        self.z=0.
        self.epoch=0
        self.clear_association()

    def clear_association(self):
        self.confirmation = None
        self.cached = {}


    def observe(self,t,pose,pitch,roll,measured):
        if pose is None or not all(math.isfinite(a) for a in (t,*pose,pitch,roll)):return
        if self.last is not None:
            old,prev,old_pitch=self.last
            if t<=old:return
            delta=np.asarray(pose[:2])-prev[:2]
            forward=delta[0]*math.cos(prev[2])+delta[1]*math.sin(prev[2])
            if t-old>.4 or np.linalg.norm(delta)>.45:
                self.epoch+=1;self.z=0.;self.clear_association()
            else:self.z-=forward*math.tan((pitch+old_pitch)*.5)
        self.last=(t,tuple(pose),pitch)
        self.history[t]=(tuple(pose),self.z,pitch,roll,measured,self.epoch)
        while self.history and t-next(iter(self.history))>20.:self.history.popitem(last=False)

    @staticmethod
    def line_uv(x,y,z,pitch,focal):
        # z is ground point relative to the world-level body origin. Camera is
        # .8m above that origin, fixed to the pitching body of the loaded robot.
        c,s=math.cos(pitch),math.sin(pitch)
        bx=c*x-s*z;bz=s*x+c*z-.8
        c,s=math.cos(.09340555221),math.sin(.09340555221)
        depth=bx*c-bz*s;vertical=-bx*s-bz*c
        return -focal*y/depth,focal*vertical/depth,depth

    def aligned(self,frames,current_pose,gate,pitch,roll,profile,width,*,enabled=True):
        stamp = gate.get('confirmation_stamp') if gate else None
        if not enabled or stamp is None or not math.isfinite(stamp):
            self.clear_association()
            return self._match(frames,current_pose,gate,pitch,roll,profile,width,enabled=enabled)
        identity = (self.epoch, stamp)
        if identity != self.confirmation:
            self.clear_association()
            self.confirmation = identity
        # RailGuard stores immutable world points per source exposure. Bound
        # retention by both its frame deque and our wheel/IMU registration history.
        active = {t:cloud for _,_,t,cloud in frames if t in self.history}
        self.cached = {t:value for t,value in self.cached.items()
                       if active.get(t) is value[0]}
        verified = {}
        observed, meta = self._match(frames,current_pose,gate,pitch,roll,profile,width,
                                     enabled=enabled, indices=verified)
        if meta['removed']:
            for t,(cloud,mask) in verified.items():
                if t in self.cached:
                    mask = mask | self.cached[t][1]
                self.cached[t] = (cloud,mask)
        out = []
        removed = 0
        for x,y,t,cloud in frames:
            entry = self.cached.get(t)
            if entry is not None and entry[0] is cloud:
                out.append((x,y,t,cloud[~entry[1]]))
                removed += int(entry[1].sum())
            else:
                out.append((x,y,t,cloud))
        return out, dict(meta, removed=removed, newly_verified=meta['removed'],
                         retained_without_current_match=max(0,removed-meta['removed']))

    def _match(self,frames,current_pose,gate,pitch,roll,profile,width,*,enabled=True,indices=None):
        if not enabled or gate is None or profile is None or abs(pitch)>.035 or abs(roll)>.018 or profile.roughness>.035:
            return frames,dict(removed=0,matched_frames=0)
        if self.last is None or self.last[0]-next(iter(self.history))<.3:
            return frames,dict(removed=0,matched_frames=0)
        # Only enable on a verified near-level finish where both ends are within
        # the measured ground range, and current grade agrees with the IMU.
        gx,gy,h,w=(gate[k] for k in ('x_m','y_m','heading_rad','width_m'))
        c,s=math.cos(current_pose[2]),math.sin(current_pose[2])
        tang=np.array([-math.sin(h),math.cos(h)])
        ends=np.array([gx,gy])+np.array([[-w/2],[w/2]])*tang
        if np.min(ends[:,0])<profile.x[0] or np.max(ends[:,0])>profile.x[-1]:return frames,dict(removed=0,matched_frames=0)
        ground=profile.z_at(ends[:,0])-.30
        if max(abs(ground+.30))>.045:return frames,dict(removed=0,matched_frames=0)
        world=np.column_stack([current_pose[0]+c*ends[:,0]-s*ends[:,1],current_pose[1]+s*ends[:,0]+c*ends[:,1]])
        # Corroborate the finite gate with two separately captured, metrically
        # grounded, low-roll paint clouds even if older projections also align.
        normal_heading=current_pose[2]+h
        normal=np.array([math.cos(normal_heading),math.sin(normal_heading)])
        tangent=np.array([-normal[1],normal[0]]);center=world.mean(axis=0)
        supported=[]
        for _,_,t,cloud in reversed(frames):
            rec=self.history.get(t)
            if not rec or not rec[4] or rec[5]!=self.epoch or abs(rec[3])>.018:continue
            delta=cloud[:,:2]-center;across=delta@normal;along=delta@tangent
            good=(abs(across)<.15)&(abs(along)<w*.5-.22)
            if np.count_nonzero(good)<16:continue
            occupied=np.histogram(along[good],np.linspace(-w*.5+.22,w*.5-.22,19))[0]
            if np.count_nonzero(occupied)>=12:supported.append(t)
            if len(supported)>=2 and max(supported)-min(supported)>=.12:break
        else:return frames,dict(removed=0,matched_frames=0)
        focal=width/(2*math.tan(1.3714590218125724/2));out=[];matched=0;removed=0;origins=[]
        for ax,ay,t,cloud in frames:
            record=self.history.get(t)
            if record is None:
                out.append((ax,ay,t,cloud));continue
            pose,alt,p,r,measured,epoch=record
            if epoch!=self.epoch or measured or not .065<abs(p)<.14 or abs(r)>.018:
                out.append((ax,ay,t,cloud));continue
            c,s=math.cos(pose[2]),math.sin(pose[2])
            transform=np.array([[c,-s],[s,c]])
            end=(world-pose[:2])@transform;points=(cloud[:,:2]-pose[:2])@transform
            u,v,depth=self.line_uv(end[:,0],end[:,1],self.z-alt+ground,p,focal)
            if min(depth)<1.2 or max(depth)>9.:
                out.append((ax,ay,t,cloud));continue
            x,y=points.T;c,s=math.cos(.09340555221+p),math.sin(.09340555221+p)
            depth=x*c+1.100000024*s
            iu=-focal*y/depth
            iv=focal*(1.100000024*c-x*s)/depth
            du,dv=u[1]-u[0],v[1]-v[0];sq=du*du+dv*dv
            if sq<60**2:
                out.append((ax,ay,t,cloud));continue
            along=((iu-u[0])*du+(iv-v[0])*dv)/sq
            residual=np.abs((iu-u[0])*dv-(iv-v[0])*du)/math.sqrt(sq)
            matches=(residual<=2.6)&(along>=.10)&(along<=.90)&(x>1.2)
            hist=np.histogram(along[matches],np.linspace(.1,.9,9))[0]
            if np.count_nonzero(hist)<6 or matches.sum()<10:
                out.append((ax,ay,t,cloud));continue
            if indices is not None:indices[t]=(cloud,matches)
            origins.append(pose[:2]);removed+=int(matches.sum());matched+=1
            out.append((ax,ay,t,cloud[~matches]))
        separated=any(math.dist(a,b)>=.22 for i,a in enumerate(origins) for b in origins[i+1:])
        if not separated:return frames,dict(removed=0,matched_frames=matched)
        return out,dict(removed=removed,matched_frames=matched)
