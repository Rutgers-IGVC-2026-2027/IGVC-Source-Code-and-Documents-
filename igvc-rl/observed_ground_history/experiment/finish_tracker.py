"""QA live-camera/pose finite finish-gate tracker; no map, seed, or truth input."""
import math
import numpy as np

def wrap(x):return math.atan2(math.sin(x),math.cos(x))


class FinishTracker:
    def __init__(self):
        self.pending=[];self.gate=None;self.last_stamp=None;self.cross=None;self.finished=False;self.invalidated=False;self.events=[]
        self.terminal_motion_stamp=None;self.terminal_time=None;self.terminal_samples=0;self.terminal_evidence={}
    @staticmethod
    def _horizontal(point,profile,pitch,roll):
        # Profile z is relative to a floor reference .30m BELOW base_link.
        # Camera height1.10 and lidar+.60 already share that body reference.
        # Convert the actual 3-D ground point to leveled/yaw-frame coordinates.
        x,y=point;z=float(profile.z_at(x))-.30
        cr,sr=math.cos(roll),math.sin(roll);cp,sp=math.cos(pitch),math.sin(pitch)
        yr=cr*y-sr*z;zr=sr*y+cr*z
        return np.array([cp*x+sp*zr,yr])

    def _observation(self,p,model,pitch,pose,profile=None,roll=0.):
        if p.get('finish_confidence',0)<.65:return None,'no_live_stripe'
        if p.get('finish_projection_contract')!='body_ground_profile_v1':return None,'unverified_projection_contract'
        if profile is None or not hasattr(profile,'z_at'):return None,'missing_ground_profile'
        if abs(roll)>.035 or abs(pitch)>.18:return None,'unsupported_body_attitude'
        if not math.isfinite(profile.roughness) or profile.roughness>.075:return None,'rough_ground_profile'
        d=p.get('finish_distance_m');my=p.get('finish_midpoint_y_m');h=p.get('finish_heading_rad')
        if any(v is None or not math.isfinite(v) for v in (d,my,h)):return None,'invalid_stripe_geometry'
        if model is None or len(model)!=5 or not all(math.isfinite(v) for v in model):return None,'missing_near_body_corridor'
        mh,offset,k,onset,width=model
        body=.46*abs(math.sin(mh))+.37*abs(math.cos(mh))
        if abs(offset)+body+.15>width/2:return None,'robot_outside_observed_corridor'
        if not 1.5<=d<=5.0:return None,'stripe_not_near_verified_ground'
        if p.get('lane_confidence',0)<.45:return None,'unpaired_current_rails'
        if abs(wrap(h-p.get('lane_heading',0)))>.35:return None,'stripe_not_transverse_to_approach'
        lateral_from_gate=d*math.sin(h)-my*math.cos(h)
        footprint_side=.46*abs(math.sin(h))+.37*abs(math.cos(h))
        if abs(lateral_from_gate)+footprint_side+.15>=width/2:return None,'finite_gate_off_approach_axis'
        tangent=np.array([-math.sin(h),math.cos(h)])
        endpoints=[np.array([d,my])+sign*width*.5*tangent for sign in (-1,1)]
        if min(v[0] for v in endpoints)<profile.x[0] or max(v[0] for v in endpoints)>profile.x[-1]:return None,'stripe_outside_ground_coverage'
        point=self._horizontal((d,my),profile,pitch,roll)
        ends=[self._horizontal(v,profile,pitch,roll) for v in endpoints]
        delta=ends[1]-ends[0];horizontal_width=float(np.linalg.norm(delta))
        if not 2.0<horizontal_width<5.:return None,'invalid_horizontal_gate_width'
        relative_normal=math.atan2(-delta[0],delta[1])
        if math.cos(relative_normal)<0:relative_normal=wrap(relative_normal+math.pi)
        x,y,yaw=pose;c,s=math.cos(yaw),math.sin(yaw)
        world=np.array([x+c*point[0]-s*point[1],y+s*point[0]+c*point[1]])
        return dict(point=world,normal=wrap(yaw+relative_normal),width=horizontal_width,range=float(np.linalg.norm(point)),distance=float(point[0]),midpoint_y=float(point[1]),heading=relative_normal),None
    def update(self,t,camera_stamp,pose,p,model,pitch,*,eligible=True,ground_profile=None,body_roll=0.,profile_stamp=None,motion_stamp=None,motion_valid=False):
        if self.finished:return dict(state='finished',finished=True,armed=True,stop=True)
        if not eligible:
            self.pending=[];self.gate=None;self.cross=None;return dict(state='ineligible',finished=False,armed=False,stop=False)
        if self.invalidated:return dict(state='invalidated_stop',finished=False,armed=False,stop=True)
        obs,reason=self._observation(p,model,pitch,pose,ground_profile,body_roll)
        if obs is not None and (profile_stamp is None or abs(float(profile_stamp)-float(camera_stamp))>=.18):
            obs,reason=None,'stale_ground_profile'
        observation_accepted=False
        fresh=camera_stamp!=self.last_stamp;self.last_stamp=camera_stamp
        if fresh and obs is not None:
            if self.gate is None:
                self.pending=[v for v in self.pending if t-v['t']<=.4]
                if self.pending:
                    old=self.pending[-1];n=np.array([math.cos(obs['normal']),math.sin(obs['normal'])]);side=np.array([-n[1],n[0]]);delta=obs['point']-old['point']
                    if abs(wrap(obs['normal']-old['normal']))>.15 or abs(delta@n)>.35 or abs(delta@side)>.45:self.pending=[]
                observation_accepted=True
                self.pending.append(dict(obs,t=t,pose=pose))
                first=self.pending[0]
                if len(self.pending)>=3 and t-first['t']>=.12 and math.hypot(pose[0]-first['pose'][0],pose[1]-first['pose'][1])>=.10:
                    self.gate=dict(point=np.mean([v['point'] for v in self.pending],axis=0),normal=obs['normal'],width=min(v['width'] for v in self.pending),at=t,last_seen=t,origin=np.array(pose[:2]),initial_range=obs['range'])
                    self.events.append(dict(event='confirmed',t=t,point=self.gate['point'].tolist(),normal=obs['normal'],width=self.gate['width']))
            else:
                delta=obs['point']-self.gate['point']
                if np.linalg.norm(delta)<.45 and abs(wrap(obs['normal']-self.gate['normal']))<.15:
                    observation_accepted=True
                    self.gate['last_seen']=t
                    self.gate['point']=.75*self.gate['point']+.25*obs['point']
                    self.gate['normal']+=.15*wrap(obs['normal']-self.gate['normal'])
        if self.gate is None:return dict(state=reason or 'confirming_live_stripe',finished=False,armed=False,stop=False)
        gate=self.gate;delta=np.array(pose[:2])-gate['point'];n=np.array([math.cos(gate['normal']),math.sin(gate['normal'])]);side=np.array([-n[1],n[0]]);progress=float(delta@n);lateral=float(delta@side);err=wrap(pose[2]-gate['normal']);front=.46*abs(math.cos(err))+.37*abs(math.sin(err));halfside=.46*abs(math.sin(err))+.37*abs(math.cos(err));travel=float(np.linalg.norm(np.array(pose[:2])-gate['origin']))
        valid=(abs(err)<=.35 and abs(lateral)+halfside+.15<gate['width']/2 and t-gate['last_seen']<=12 and travel<=gate['initial_range']+1.8)
        if not valid:
            self.events.append(dict(event='invalidated_stop',t=t,progress=progress,lateral=lateral,error=err));self.gate=None;self.pending=[];self.cross=None;self.invalidated=True
            return dict(state='invalidated_stop',finished=False,armed=False,stop=True)
        # Terminal proof uses distinct fresh registered wheel/IMU samples,
        # while all existing finite-plane geometry and invalidation above hold.
        fresh_motion=(motion_valid and motion_stamp is not None
                      and math.isfinite(motion_stamp) and -.04<=t-motion_stamp<=.12
                      and (self.terminal_time is None or t>=self.terminal_time)
                      and (self.terminal_motion_stamp is None or motion_stamp>=self.terminal_motion_stamp))
        duplicate=fresh_motion and motion_stamp==self.terminal_motion_stamp
        gap=None if self.terminal_motion_stamp is None or not fresh_motion else motion_stamp-self.terminal_motion_stamp
        if fresh_motion and not duplicate:self.terminal_motion_stamp=motion_stamp
        if self.terminal_time is None or t>=self.terminal_time:self.terminal_time=t
        if not fresh_motion or (gap is not None and gap>.20):
            self.cross=None;self.terminal_samples=0
        if progress>=front+.20 and fresh_motion:
            if not duplicate:
                if self.cross is None:self.cross=(motion_stamp,np.array(pose[:2]));self.terminal_samples=0
                self.terminal_samples+=1
                span=motion_stamp-self.cross[0]
                self.terminal_evidence=dict(proof='fresh_registered_pose_hold',samples=self.terminal_samples,span_s=span,motion_stamp=motion_stamp)
                if self.terminal_samples>=3 and span>=.12:
                    self.finished=True;self.events.append(dict(event='finished',t=t,progress=progress,lateral=lateral,**self.terminal_evidence))
        else:self.cross=None;self.terminal_samples=0

        return dict(state='finished' if self.finished else 'verified_finish_approach',finished=self.finished,armed=True,stop=self.finished,progress_m=progress,lateral_m=lateral,confirmation_stamp=gate['at'],normal_world=gate['normal'],point_world=gate['point'].tolist(),width_m=gate['width'],observation_accepted=observation_accepted,accepted_distance_m=obs['distance'] if observation_accepted else None,accepted_midpoint_y_m=obs['midpoint_y'] if observation_accepted else None,accepted_heading_rad=obs['heading'] if observation_accepted else None,projection_contract='body_ground_profile_v1',required_progress_m=front+.20,terminal_pose_evidence=dict(self.terminal_evidence))
