"""Pre-arm stationary inspection of a stable camera-clipped transverse end.

No gate latch/finish fields, route/truth inputs or translation commands. Existing
full registered-body pivot clearance and terminal binary holds remain mandatory.
Reacquisition merely enables the existing strong/two-view fresh lane fit rule.
"""
import math
import numpy as np

def wrap(a):return math.atan2(math.sin(a),math.cos(a))


def clipped_partial(c,profile,width,height):
    """Observed one-sided U termination exits the actual camera field of view."""
    if not (2.0<=c.get('x_m',0)<=5.0 and abs(c.get('heading_rad',9))<=.85 and c.get('residual_m',9)<=.07):return False
    incoming=c.get('incoming_m',[]);outgoing=c.get('outgoing_m',[])
    if len(incoming)!=2 or len(outgoing)!=2 or max(outgoing)>.2:return False
    missing=[i for i,v in enumerate(incoming) if v<.4 and incoming[1-i]>=.7]
    if len(missing)!=1:return False
    i=missing[0];h=c['heading_rad'];t=np.array([-math.sin(h),math.cos(h)]);p=np.array([c['x_m'],c['y_m']])+(i*2-1)*c['width_m']*.5*t
    u,v=profile.projection(np.array([p[0]]),np.array([p[1]]),width,height,1.100000024,.09340555221,1.3714590218125724)
    line=c.get('image_line',[])
    if len(line)!=4:return False
    return bool((u[0]<=12 and min(line[0],line[2])<=12) or (u[0]>=width-13 and max(line[0],line[2])>=width-13))


def body_supported(model):
    if model is None or len(model)!=5 or not all(math.isfinite(v) for v in model):return False
    h,d,k,onset,width=model
    return bool(2.0<=width<=6.0 and abs(d)+.46*abs(math.sin(h))+.37*abs(math.cos(h))+.15<width/2)


class TerminalLook:
    def __init__(self):
        self.pending=[];self.last_stamp=None;self.active=False;self.started=None;self.target=None;self.origin=None;self.last_attempt=None;self.sensor_ready=False

    def observe(self,t,stamp,pose,oblique,profile,profile_stamp,pitch,roll,wheel,*,eligible,width=640,height=360,lane_model=None,lane_support=None):
        if not eligible:
            self.pending=[];self.active=False;return dict(state='ineligible',active=False)
        self.sensor_ready=(profile is not None and all(math.isfinite(v) for v in [t,stamp,profile_stamp,pitch,roll,wheel,*pose]) and abs(stamp-profile_stamp)<.18 and abs(pitch)<=.035 and abs(roll)<=.035 and math.isfinite(profile.roughness) and profile.roughness<=.04)
        if not self.sensor_ready:
            self.pending=[];return dict(state='unsupported_inspection_ground',active=self.active)
        if self.active:return dict(state='inspection_pending',active=True)
        if body_supported(lane_model):
            self.pending=[];return dict(state='body_supported_corridor',active=False)
        if lane_model is None or len(lane_model)!=5 or not all(math.isfinite(v) for v in lane_model) or not lane_support or len(lane_support)!=2 or min(lane_support)<1.4:
            self.pending=[];return dict(state='no_strong_current_approach_model',active=False)
        if self.last_stamp==stamp:return dict(state='repeated_frame',active=False)
        self.last_stamp=stamp
        if self.last_attempt and (math.hypot(pose[0]-self.last_attempt[0],pose[1]-self.last_attempt[1])<2.7 or t-self.last_attempt[2]<5.5):
            return dict(state='inspection_cooldown',active=False)
        cs=[c for c in oblique.get('candidates',[]) if clipped_partial(c,profile,width,height) and abs(wrap(c['heading_rad']-lane_model[0]))<=.35]
        if len(cs)!=1:
            self.pending=[];return dict(state='no_unique_clipped_end',active=False,candidates=len(cs))
        c=cs[0];x,y,yaw=pose;ch,sh=math.cos(yaw),math.sin(yaw);world=np.array([x+ch*c['x_m']-sh*c['y_m'],y+sh*c['x_m']+ch*c['y_m']]);normal=wrap(yaw+c['heading_rad']);n=np.array([math.cos(normal),math.sin(normal)])
        self.pending=[p for p in self.pending if 0<=stamp-p['stamp']<=.4]
        if self.pending:
            old=self.pending[-1]
            if abs(wrap(normal-old['normal']))>.12 or abs(float((world-old['world'])@n))>.20:self.pending=[]
        self.pending.append(dict(stamp=stamp,world=world,normal=normal,pose=pose))
        first=self.pending[0];distance=math.hypot(pose[0]-first['pose'][0],pose[1]-first['pose'][1]);stable=len(self.pending)>=3 and stamp-first['stamp']>=.12 and distance>=.10
        if not stable:return dict(state='confirming_clipped_end',active=False,stamps=len(self.pending),travel_m=distance)
        # A partial visible segment provides a direction to inspect, never an
        # inferred full gate center/width. First brake; do not turn while rolling.
        bearing=math.atan2(c['y_m'],c['x_m']);requested=max(-.45,min(.45,bearing));plane_distance=c['x_m']*math.cos(c['heading_rad'])+c['y_m']*math.sin(c['heading_rad'])
        if plane_distance<1.8+wheel*wheel/(2*1.2):return dict(state='insufficient_stopping_margin',active=False)
        self.active=True;self.started=t;self.target=wrap(yaw+requested);self.origin=pose;self.last_attempt=(x,y,t)
        return dict(state='start_clipped_end_inspection',active=True,requested_yaw_rad=requested,partial_observation=c,stamps=len(self.pending))

    def command(self,t,pose,wheel,*,eligible,pivot_clear,corridor_supported=False):
        if not self.active:return None,None,dict(state='inactive',active=False)
        if not eligible:
            self.active=False;return None,None,dict(state='armed_or_phase_exit',active=False)
        if t-self.started>4.0:
            if corridor_supported:
                self.active=False;self.pending=[];return 0.,0.,dict(state='reacquired_after_inspection',active=False)
            return 0.,0.,dict(state='unresolved_terminal_view',active=True)
        if not self.sensor_ready:return 0.,0.,dict(state='inspection_sensor_hold',active=True)
        if abs(wheel)>.10:return 0.,0.,dict(state='braking_before_inspection',active=True)
        if not pivot_clear():return 0.,0.,dict(state='registered_pivot_blocked',active=True)
        error=wrap(self.target-pose[2])
        if abs(error)<.055:
            if corridor_supported:
                self.active=False;self.pending=[];return 0.,0.,dict(state='inspection_view_obtained',active=False)
            return 0.,0.,dict(state='waiting_for_supported_corridor',active=True)
        if abs(wrap(pose[2]-self.origin[2]))>.50:
            self.active=False;return 0.,0.,dict(state='inspection_rotation_bound',active=False)
        return 0.,max(-.25,min(.25,1.5*error)),dict(state='stationary_terminal_look',active=True,remaining_yaw_rad=error)


class TerminalSnapshots:
    """At most12 exact raw BGR event frames, never an every-tick recorder."""
    def __init__(self,limit=12):self.limit=limit;self.seen=set();self.attempts=0
    def save(self,folder,image,stamp_ns,label,attempt,metadata):
        from pathlib import Path
        import hashlib,json
        key=(attempt,label)
        if key in self.seen or self.attempts>=self.limit:return None
        self.seen.add(key);self.attempts+=1
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or image.nbytes>1_000_000:
            return dict(error='unsupported_snapshot_image')
        label=''.join(c for c in label if c.isalnum() or c=='_')
        name=f'{int(stamp_ns)}-{label}.bgr';data=image.tobytes();record=dict(file=name,bytes=len(data),shape=list(image.shape),dtype='uint8',encoding='BGR8',camera_stamp_ns=int(stamp_ns),sha256=hashlib.sha256(data).hexdigest(),metadata=metadata)
        try:
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
            with (folder/name).open('xb') as f:f.write(data)
            with (folder/(name+'.json')).open('x') as f:json.dump(record,f,indent=2)
            return record
        except OSError as e:return dict(error=type(e).__name__,file=name)
