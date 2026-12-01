"""Measured two-bar SIMULATOR-FIXTURE cue after four mission goals.

No competition-general marker claim. No course/seed/layout coordinate enters
this module. The unchanged finite tracker still owns arming and completion.
"""
import copy
import math
import cv2
import numpy as np

HEIGHT, DOWN, HFOV = 1.100000024, .09340555221, 1.3714590218125724

def wrap(a):return math.atan2(math.sin(a),math.cos(a))

def canonical_profile(profile):
    """Remove only exact same-x/same-z duplicates; never sort or infer height."""
    if profile is None:return None,dict(state='missing_ground',removed=0)
    x,z=np.asarray(profile.x),np.asarray(profile.z)
    if x.ndim!=1 or z.shape!=x.shape or len(x)<6 or not np.isfinite(x+z).all() or np.any(np.diff(x)<0):return None,dict(state='invalid_ground_knots',removed=0)
    duplicate=np.r_[False,np.diff(x)==0]
    if np.any(duplicate & np.r_[False,np.diff(z)!=0]):return None,dict(state='conflicting_same_x_heights',removed=0)
    if not duplicate.any():return profile,dict(state='unchanged_measured_profile',removed=0)
    keep=~duplicate
    if keep.sum()<6:return None,dict(state='insufficient_unique_ground_knots',removed=0)
    result=copy.copy(profile);result.x=x[keep].copy();result.z=z[keep].copy()
    return result,dict(state='equal_height_duplicate_knots_removed',removed=int(duplicate.sum()))

def horizontal(point,profile,pitch,roll):
    x,y=point;z=float(profile.z_at(x))-.30
    yr=math.cos(roll)*y-math.sin(roll)*z
    zr=math.sin(roll)*y+math.cos(roll)*z
    return np.array([math.cos(pitch)*x+math.sin(pitch)*zr,yr])

def ends(candidate):
    h=candidate['heading_rad'];tangent=np.array([-math.sin(h),math.cos(h)])
    return np.array([np.array([candidate['x_m'],candidate['y_m']])+sign*candidate['width_m']/2*tangent for sign in [-1,1]])

def paint_mask(image,features=None):
    if image is None:return None
    hsv=features.hsv if features is not None else cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    value=hsv[:,:,2];local=features.blur7 if features is not None else cv2.GaussianBlur(value,(0,0),7)
    mask=((value>=135)&(hsv[:,:,1]<=65)&(value.astype(np.int16)-local.astype(np.int16)>=20)).astype(np.uint8)*255
    mask[:int(image.shape[0]*.52)]=0
    return mask

def connector_support(near,far,mask,profile):
    """Directly sample both measured connectors, never extrapolate past bars."""
    if mask is None:return dict(valid=False,sides=[])
    reports=[]
    for a,b in zip(ends(near),ends(far)):
        delta=b-a;length=float(np.linalg.norm(delta));unit=delta/length;normal=np.array([-unit[1],unit[0]])
        distances=np.arange(.20,length-.199,.10)
        if len(distances)<7:return dict(valid=False,sides=reports)
        offsets=np.linspace(-.14,.14,9)
        samples=a+distances[:,None,None]*unit+offsets[None,:,None]*normal
        x,y=samples[:,:,0].ravel(),samples[:,:,1].ravel();u,v=profile.projection(x,y,mask.shape[1],mask.shape[0],HEIGHT,DOWN,HFOV)
        valid=(u>=0)&(u<mask.shape[1]-1)&(v>=mask.shape[0]*.52)&(v<mask.shape[0]-1)
        values=cv2.remap(mask,u.astype(np.float32).reshape(-1,1),v.astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR).ravel()
        hit=np.any((valid&(values>=110)).reshape(len(distances),len(offsets)),axis=1);coverage=float(hit.mean());run=gap=0
        for good in hit:run=0 if good else run+1;gap=max(gap,run)
        observed=float(hit.sum()*.10);gap_m=gap*.10
        reports.append(dict(valid=bool(coverage>=.65 and observed>=min(.9,.65*(length-.4)) and gap_m<=.30),coverage=coverage,observed_m=observed,max_gap_m=gap_m))
    return dict(valid=all(r['valid'] for r in reports),sides=reports)

def bar_ridge(candidate,image,profile,brightness=None):
    """Thin paint has two darker normal flanks; broad gray steps do not."""
    if image is None:return dict(valid=False,coverage=0.)
    h=candidate['heading_rad'];normal=np.array([math.cos(h),math.sin(h)]);tangent=np.array([-normal[1],normal[0]])
    lateral=np.linspace(-candidate['width_m']/2+.20,candidate['width_m']/2-.20,19)
    center=np.array([candidate['x_m'],candidate['y_m']])+lateral[:,None]*tangent
    brightness=cv2.min(cv2.min(image[:,:,0],image[:,:,1]),image[:,:,2]) if brightness is None else brightness;sample=[];valid=np.ones(len(center),bool)
    for distance in [-.035,0.,.035,-.18,.18]:
        points=center+distance*normal;u,v=profile.projection(points[:,0],points[:,1],image.shape[1],image.shape[0],HEIGHT,DOWN,HFOV)
        valid&=(u>=0)&(u<image.shape[1]-1)&(v>=0)&(v<image.shape[0]-1)
        sample.append(cv2.remap(brightness,u.astype(np.float32).reshape(-1,1),v.astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR).ravel().astype(np.float32))
    contrast=np.maximum.reduce(sample[:3])-np.maximum(sample[3],sample[4]);hit=valid&(contrast>=12.)
    coverage=float(hit.mean());left=float(hit[lateral<0].mean());right=float(hit[lateral>0].mean())
    return dict(valid=coverage>=.65 and min(left,right)>=.5,coverage=coverage,side_coverage=[left,right],median_contrast=float(np.median(contrast)))

class DoubleBarFinish:
    def __init__(self):self.pending=[];self.last_stamp=None;self.cached=None
    def reset(self):self.pending=[];self.last_stamp=None;self.cached=None
    def update(self,observations,profile,camera_stamp,profile_stamp,pose,model,support,*,eligible=False,pitch=0.,roll=0.,image=None,features=None):
        profile,normalization=canonical_profile(profile)
        reason=None
        if not eligible:reason='before_four_goals'
        elif pose is None or profile is None:reason=normalization['state'] if profile is None else 'missing_registered_pose'
        elif not all(math.isfinite(v) for v in [camera_stamp,profile_stamp,pitch,roll,*pose]):reason='invalid_sensor_geometry'
        elif abs(profile_stamp-camera_stamp)>=.18:reason='stale_ground'
        elif abs(pitch)>.18 or abs(roll)>.035 or profile.roughness>.075:reason='unsupported_attitude_or_ground'
        elif model is None or len(model)!=5 or not all(math.isfinite(v) for v in model):reason='missing_independent_corridor'
        elif len(support)!=2 or min(support)<1.:reason='unpaired_current_rails'
        elif abs(model[0])>.25 or abs(model[1])>.45 or (abs(model[2])>.12 and model[3]<1.):reason='nonstraight_near_body_corridor'
        elif abs(model[1])+.46*abs(math.sin(model[0]))+.37*abs(math.cos(model[0]))+.15>=model[4]/2:reason='body_outside_current_corridor'
        elif self.last_stamp is not None and camera_stamp<self.last_stamp:reason='time_reversal'
        if reason:
            out=dict(stable=False,state=reason,ground_normalization=normalization)
            # A missing ground sample supplies NO geometry. Keep only the same
            # bounded, previously verified two-bar history already allowed
            # across images without a unique pair. A recovered current pair
            # must independently pass every measurement and registration check.
            continuous_gap=(reason=='missing_ground' and eligible and pose is not None
                and len(pose)==3 and all(math.isfinite(v) for v in [camera_stamp,*pose,pitch,roll])
                and abs(pitch)<=.18 and abs(roll)<=.035
                and self.last_stamp is not None and 0<=camera_stamp-self.last_stamp<=.6)
            if continuous_gap:
                self.pending=[p for p in self.pending if 0<=camera_stamp-p['stamp']<=.6]
                self.last_stamp=camera_stamp;self.cached=out
                out['retained_verified_pair_views']=len(self.pending)
            else:self.reset()
            return out
        if camera_stamp==self.last_stamp:return dict(self.cached,repeated_stamp=True)
        self.last_stamp=camera_stamp
        if features is not None and getattr(features,'image',None) is not image:features=None
        if normalization['removed'] and image is not None:
            # Producer remains parent-owned. Reuse its unchanged geometry code
            # on the mathematically equivalent, strictly increasing profile.
            from oblique_finish import candidates
            observations=candidates(image,profile,features=features)
        allowed={'paint_continues_beyond_gate','outside_near_range','unpaired_incoming_terminations'}
        cs=[c for c in observations if set(c.get('rejected',[]))<=allowed and 2.45<=c['width_m']<=4.65 and c['residual_m']<=.07]
        mask=None;brightness=None;pairs=[]
        for near in cs:
            if not 1.5<=near['x_m']<=5 or abs(near['width_m']-model[4])>.55 or abs(wrap(near['heading_rad']-model[0]))>.25:continue
            for far in cs:
                if far['x_m']<=near['x_m'] or abs(far['width_m']-near['width_m'])>.25 or abs(wrap(far['heading_rad']-near['heading_rad']))>.10:continue
                # Current body is independently bounded by live paired rails;
                # the new H cue requires both actual inter-bar connectors.
                if min(near['outgoing_m'])<.4 or min(far['incoming_m'])<.4:continue
                ne,fe=ends(near),ends(far)
                if min(ne[:,0].min(),fe[:,0].min())<profile.x[0] or max(ne[:,0].max(),fe[:,0].max())>profile.x[-1]:continue
                nlevel=np.array([horizontal(p,profile,pitch,roll) for p in ne]);flevel=np.array([horizontal(p,profile,pitch,roll) for p in fe]);ncenter=nlevel.mean(axis=0);fcenter=flevel.mean(axis=0);ndelta=nlevel[1]-nlevel[0];fdelta=flevel[1]-flevel[0];nw=float(np.linalg.norm(ndelta));fw=float(np.linalg.norm(fdelta));nh=math.atan2(-ndelta[0],ndelta[1]);fh=math.atan2(-fdelta[0],fdelta[1]);normal=np.array([math.cos(nh),math.sin(nh)]);side=np.array([-normal[1],normal[0]]);delta=fcenter-ncenter;spacing=float(delta@normal)
                if not (2.45<=nw<=4.65 and 2.45<=fw<=4.65 and abs(nw-fw)<=.25 and abs(wrap(nh-fh))<=.10 and 1.4<=spacing<=3.2 and .35<=spacing/nw<=.9 and abs(delta@side)<=.20):continue
                if mask is None:
                    mask=paint_mask(image,features);brightness=cv2.min(cv2.min(image[:,:,0],image[:,:,1]),image[:,:,2]) if image is not None else None
                connector=connector_support(near,far,mask,profile);ridges=[bar_ridge(c,image,profile,brightness) for c in [near,far]]
                connector['bar_ridges']=ridges
                if connector['valid'] and all(r['valid'] for r in ridges):pairs.append((near,far,spacing,ncenter,fcenter,nh,connector))
        self.pending=[p for p in self.pending if 0<=camera_stamp-p['stamp']<=.6]
        if len(pairs)!=1:
            if len(pairs)>1:self.pending=[]
            out=dict(stable=False,state='no_unique_measured_two_bar_box',pairs=len(pairs),ground_normalization=normalization)
        else:
            near,far,spacing,point,farpoint,nh,connector=pairs[0];x,y,yaw=pose;c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,-s],[s,c]]);world=np.array([x,y])+rotation@point;farworld=np.array([x,y])+rotation@farpoint;heading=wrap(yaw+nh)
            if self.pending:
                old=self.pending[-1]
                if np.linalg.norm(world-old['world'])>.25 or np.linalg.norm(farworld-old['farworld'])>.25 or abs(wrap(heading-old['heading']))>.10 or abs(spacing-old['spacing'])>.25:self.pending=[]
            self.pending.append(dict(stamp=camera_stamp,world=world,farworld=farworld,heading=heading,spacing=spacing,pose=pose));first=self.pending[0];movement=np.array(pose[:2])-first['pose'][:2];forward=float(movement@np.array([math.cos(heading),math.sin(heading)]));stable=len(self.pending)>=3 and camera_stamp-first['stamp']>=.12 and forward>=.10
            out=dict(qualified=len(self.pending)>=2 and forward>.01,stable=stable,state='stable_measured_two_bar_box' if stable else 'confirming_measured_two_bar_box',observation=dict(near),far_observation=dict(far),spacing_m=spacing,views=len(self.pending),span_s=camera_stamp-first['stamp'],forward_m=forward,connectors=connector,ground_normalization=normalization,selection='first_bar_in_current_direction_after_four_goals')
        self.cached=out;return out
    @staticmethod
    def merge_raw(raw,observation):
        result=dict(raw)
        if observation.get('qualified') and result.get('finish_confidence',0)<.65:
            c=observation['observation'];result.update(finish_confidence=.85,finish_distance_m=c['x_m'],finish_midpoint_y_m=c['y_m'],finish_heading_rad=c['heading_rad'],finish_projection_contract='body_ground_profile_v1')
        return result
