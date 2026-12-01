"""Two bounded observation headings; no translation until independent stripe support."""
import math
from dense_view import DenseView,wrap
from registered_views import RegisteredViews
class SweepView(DenseView):
    def __init__(self):super().__init__();self.sweep=None;self.views=RegisteredViews();self.last_view=-math.inf;self.observation_support=None;self.last_support=-math.inf
    def command(self,t,stamp,pose,wheel,raw,model,support,arc,v,w,available,pivot_clear,*,motion_pose=None,points=None,ranges=None,scan_stamp=None):
        if self.sweep is None:
            vv,ww,meta=super().command(t,stamp,pose,wheel,raw,model,support,arc,v,w,available,pivot_clear,motion_pose=motion_pose)
            if meta is None or meta.get('phase')!='start':return vv,ww,meta
            current=motion_pose if motion_pose is not None else pose;err=wrap(self.anchor['heading']-current[2])
            # Full target is the last actually supported outgoing tangent.
            if not .70<=abs(err)<=1.05:
                self.active=None;return 0.,0.,dict(phase='unsupported_sweep_extent_hold')
            self.sweep=dict(target=self.anchor['heading'],first=wrap(current[2]+math.copysign(.45,err)),stage=0,started=t,origin=current[:2],origin_yaw=current[2],source_camera=stamp,arrived=None,views=0,width=model[4] if model is not None else 3.6,last_stamp=None)
            self.views=RegisteredViews();self.active=None
            meta=dict(meta,phase='sweep_start',full_requested_rotation=err,headings=[self.sweep['first'],self.sweep['target']]);self.events[-1]=meta
            return 0.,0.,meta
        a=self.sweep;current=motion_pose if motion_pose is not None else pose
        if current is None or pose is None or not -.04<=t-stamp<=.20:return 0.,0.,dict(phase='sweep_stale_camera_hold')
        if a['last_stamp'] is not None and stamp<a['last_stamp']-1e-7:return 0.,0.,dict(phase='sweep_stamp_discontinuity_hold')
        if abs(wrap(current[2]-a['origin_yaw']))>1.16:return 0.,0.,dict(phase='sweep_yaw_bound_hold')
        if not available:
            self.sweep=self.anchor=self.pending=None;self.cooldown=(*current[:2],t)
            return 0.,0.,dict(phase='sweep_aborted_eligibility')
        if not pivot_clear():return 0.,0.,dict(phase='sweep_clearance_hold')
        if math.hypot(current[0]-a['origin'][0],current[1]-a['origin'][1])>.45:return 0.,0.,dict(phase='sweep_translation_hold')
        if stamp>a['source_camera'] and points is not None and ranges is not None and scan_stamp is not None:
            self.views.observe(stamp,pose,points,ranges,scan_stamp)
        fresh=a['last_stamp'] is None or stamp>a['last_stamp']
        if fresh:a['last_stamp']=stamp
        if t-self.last_support>=.15 or self.observation_support is None:
            self.observation_support=self.views.support(model,pose,a['target'],a['width'],now=stamp);self.last_support=t
        target=a['first'] if a['stage']==0 else a['target'];err=wrap(target-current[2])
        ready=(a['stage']==1 and abs(err)<.075 and abs(wheel)<=.12 and a['arrived'] is not None and t-a['arrived']>=.20 and a['views']>=2 and self.observation_support['valid'])
        if ready:
            self.sweep=self.anchor=self.pending=None;self.cooldown=(*current[:2],t)
            return 0.,0.,dict(phase='registered_boundaries_reacquired',support=self.observation_support)
        if t-a['started']>6.5:
            # The sequence is finite; hold for independently registered evidence.
            return 0.,0.,dict(phase='sweep_observation_hold',support=self.observation_support)
        if abs(wheel)>.12:return 0.,0.,dict(phase='sweep_braking')
        if abs(err)>.075:return 0.,max(-.60,min(.60,1.65*err)),dict(phase='sweeping',stage=a['stage'],remaining=err,support=self.observation_support)
        if a['arrived'] is None:a['arrived']=t;a['views']=0
        if fresh:a['views']+=1
        if t-a['arrived']<.20 or a['views']<2:return 0.,0.,dict(phase='sweep_observing',stage=a['stage'],support=self.observation_support)
        if a['stage']==0:
            a['stage']=1;a['arrived']=None;a['views']=0
            return 0.,0.,dict(phase='sweep_next_view',support=self.observation_support)
        if self.observation_support['valid']:
            self.sweep=self.anchor=self.pending=None;self.cooldown=(*current[:2],t)
            return 0.,0.,dict(phase='registered_boundaries_reacquired',support=self.observation_support)
        return 0.,0.,dict(phase='sweep_observation_hold',support=self.observation_support)
