"""Joint already-armed finite-gate / registered paint / physical obstacle control.

Consumes only an existing valid tracker plane, onboard relative geometry, actual
registered paint, current range bins and hazards. It never arms, finishes, changes
tracker bounds or removes physical returns. Only repeatedly observed transverse
paint at the finite verified gate can receive crossable stripe semantics.
"""
import math
import cv2
import numpy as np
from compiled_rollout import RolloutKernel

CELL=.075
DT=.07
BODY=((-.32,.405),(0.,.41),(.32,.405))  # unchanged legacy registered-body envelope

# Exact candidate grid, built once; preserve arange bits and meshgrid ordering.
_FIT_SLOPES,_FIT_CENTERS=np.meshgrid(np.arange(-.08,.081,.02),np.arange(-.30,.301,.025))
_FIT_SLOPES=_FIT_SLOPES.ravel();_FIT_CENTERS=_FIT_CENTERS.ravel()
_FIT_SLOPES.flags.writeable=False;_FIT_CENTERS.flags.writeable=False


def wrap(a):return math.atan2(math.sin(a),math.cos(a))


def relative_gate(pose,status):
    if not status.get('armed') or status.get('stop') or status.get('finished'):
        return None
    try:
        x,y,yaw=pose;gx,gy=status['point_world'];h=status['normal_world'];width=status['width_m']
        if not all(math.isfinite(v) for v in [x,y,yaw,gx,gy,h,width]) or not 2.<width<5.:
            return None
        c,s=math.cos(yaw),math.sin(yaw);dx,dy=gx-x,gy-y
        obs=None
        if status.get('observation_accepted'):
            values=tuple(status.get(k) for k in ('accepted_distance_m','accepted_midpoint_y_m','accepted_heading_rad'))
            if all(v is not None and math.isfinite(v) for v in values):obs=values
        return dict(accepted_body=obs,confirmation_stamp=status.get('confirmation_stamp'),x_m=c*dx+s*dy,y_m=-s*dx+c*dy,heading_rad=wrap(h-yaw),width_m=width)
    except (KeyError,TypeError,ValueError):return None


def ego_frames(frames,pose):
    x,y,yaw=pose;c,s=math.cos(yaw),math.sin(yaw);out=[]
    for ax,ay,stamp,cloud in frames:
        if (ax-x)**2+(ay-y)**2>=36 or not len(cloud):continue
        dx,dy=cloud[:,0]-x,cloud[:,1]-y
        out.append((stamp,np.column_stack([c*dx+s*dy,-s*dx+c*dy])))
    return out


def fitted_stripe_mask(points,p,n,side,half):
    """Associate one finite transverse stripe in an individual registered view.

    Only used after the original multi-view gate corroboration. A bounded
    per-view fit handles registration/projection spread; competing transverse
    lines fail closed. Endpoint rails and off-stripe paint stay occupied.
    """
    delta=points-p;normal=delta@n;lateral=delta@side
    interior=abs(lateral)<half-.22
    pool=interior&(abs(normal)<.40)
    if np.count_nonzero(pool)<16:return np.zeros(len(points),dtype=bool),None
    u=normal[pool];v=lateral[pool]
    slopes,centers=_FIT_SLOPES,_FIT_CENTERS
    residual=abs(u[None,:]-centers[:,None]-slopes[:,None]*v[None,:])
    masks=residual<=.085
    bins=np.clip(((v+half-.22)/(2*half-.44)*18).astype(int),0,17)
    # Group exactly the same integer bins. Each nonempty bin contributes its
    # Boolean OR once; absent bins contributed false in the original scan.
    order=np.argsort(bins,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(bins[order]))+1]
    occupancy=np.logical_or.reduceat(masks[:,order],starts,axis=1).sum(axis=1)
    counts=masks.sum(axis=1)
    valid=(counts>=16)&(occupancy>=12)
    if not valid.any():return np.zeros(len(points),dtype=bool),None
    score=counts-.01*np.sum(np.where(masks,residual,0),axis=1)
    best=int(np.argmax(np.where(valid,score,-np.inf)));chosen=masks[best]
    # Two separately supported parallel markings cannot be disambiguated here.
    separate=np.sum(masks&chosen[None,:],axis=1)<.25*np.minimum(counts,counts[best])
    if np.any(valid&separate):return np.zeros(len(points),dtype=bool),dict(ambiguous=True)
    a,b=np.polyfit(v[chosen],u[chosen],1)
    if abs(a)>.08 or abs(b)>.30:return np.zeros(len(points),dtype=bool),None
    # A thin isolated transverse rail is not a displaced paint stripe. Require
    # observed stripe thickness for any extension outside the original band.
    thickness=float(np.ptp(np.quantile(u[chosen]-a*v[chosen],[.1,.9])))
    if abs(b)>.15 and thickness<.06:return np.zeros(len(points),dtype=bool),None
    match=pool&(abs(normal-b-a*lateral)<=.095)
    return match,dict(offset_m=float(b),slope=float(a),points=int(match.sum()),thickness_m=thickness,ambiguous=False)


def stripe_semantics(clouds,gate,source_masks=None):
    """Preserve finite-plane semantics, then associate bounded historical paint.

    Original point ordering, bin edges, distinct stamps, temporal support and
    endpoint rules remain. The extension requires later gate-plane support and
    a unique thick transverse fit in a recent pre-confirmation view. Physical
    grids are still filled after these paint-only semantics.
    """
    p=np.array([gate['x_m'],gate['y_m']]);h=gate['heading_rad'];n=np.array([math.cos(h),math.sin(h)]);side=np.array([-n[1],n[0]]);half=gate['width_m']/2
    confirmed=[];masks=[]
    edges=np.linspace(-half+.22,half-.22,19)
    for stamp,points in clouds:
        delta=points-p;normal=delta[:,0]*n[0]+delta[:,1]*n[1];lateral=delta[:,0]*side[0]+delta[:,1]*side[1]
        select=(abs(normal)<=.15)&(abs(lateral)<half-.22)
        masks.append(select)
        if np.count_nonzero(select)>=16:
            hist,_=np.histogram(lateral[select],edges)
            if np.count_nonzero(hist)>=12:
                confirmed.append(stamp)
    active=len(set(confirmed))>=2 and max(confirmed,default=0)-min(confirmed,default=0)>=.12
    epoch=gate.get('confirmation_stamp')
    after=[t for t in set(confirmed) if epoch is not None and t>=epoch]
    historical_supported=len(after)>=2 and max(after,default=0)-min(after,default=0)>=.12
    kept=[];removed=0;fits=[]
    for index,((stamp,points),crossable) in enumerate(zip(clouds,masks)):
        if active:
            # Projection spread belongs to the source view on either side of
            # confirmation. Fit only views with unexplained near-plane paint.
            delta=points-p
            pending=(~crossable)&(abs(delta@n)<.40)&(abs(delta@side)<half-.22)
            if source_masks is not None:pending&=~np.asarray(source_masks[index],dtype=bool)
            historical=historical_supported and np.any(pending)
            fitted,fit=fitted_stripe_mask(points,p,n,side,half) if historical else (np.zeros(len(points),dtype=bool),None)
            if fit is not None:fits.append(dict(stamp=stamp,**fit))
            crossable=crossable|fitted
            if source_masks is not None:
                extra=np.asarray(source_masks[index],dtype=bool)
                if extra.shape!=(len(points),):raise ValueError('source pixel mask shape')
                crossable=crossable|extra
            removed+=int(np.count_nonzero(crossable));points=points[~crossable]
        kept.append(points)
    return (np.vstack(kept) if kept else np.empty((0,2))),dict(active=active,views=len(set(confirmed)),removed_paint_points=removed,plane_half_band_m=.15,endpoint_keep_m=.22,per_view_fits=fits,fit_max_offset_m=.30,fit_half_band_m=.095)


def grid_indices(x,y):
    return (np.rint((x+1)/CELL).astype(int).clip(0,72),np.rint((y+3.6)/CELL).astype(int).clip(0,96))


def obstacle_grid(points,hazards,ranges):
    surface=np.ones((97,73),np.uint8)
    if len(points):
        x,y=points.T;keep=(x>-.95)&(x<4.35)&(abs(y)<3.55);ix,iy=grid_indices(x[keep],y[keep]);surface[iy,ix]=0
    for obj in hazards:
        hx,hy=obj['x_m'],obj['y_m']
        if -.8<hx<4. and abs(hy)<3.3:
            gx,gy=grid_indices(hx,hy);cv2.circle(surface,(int(gx),int(gy)),math.ceil(obj['radius_m']/CELL),0,-1)
    rays=np.flatnonzero((ranges<4.25)&(ranges>.47))
    if len(rays):
        angle=np.deg2rad(rays)-np.pi;rx,ry=ranges[rays]*np.cos(angle),ranges[rays]*np.sin(angle);good=(rx>-.95)&(rx<4.35)&(abs(ry)<3.55);gx,gy=grid_indices(rx[good],ry[good]);surface[gy,gx]=0
    return cv2.distanceTransform(surface,cv2.DIST_L2,5)*CELL


def body_gap(distance,x,y,heading):
    gap=np.full(np.shape(x),5.)
    for delta,radius in BODY:
        gx,gy=grid_indices(x+delta*np.cos(heading),y+delta*np.sin(heading));gap=np.minimum(gap,distance[gy,gx]-radius)
    return gap


class FinishCorridor:
    def __init__(self):
        self.last_stamp=None
        from finite_approach import SensingAdvance
        self.sensing_advance=SensingAdvance()
        self.rollouts=RolloutKernel()

    def command(self,stamp,pose,v,w,hazards,ranges,gate,*,frames,motion_v,motion_w,source_masks=None):
        basic=dict(action='joint_finish_stop',stop_reason=None)
        self.sensing_advance.observe(stamp,pose,motion_v)
        if v<=.0:
            return 0.,0.,dict(basic,stop_reason='upstream_binary_stop')
        values=[stamp,v,w,motion_v,motion_w,*pose,*[gate.get(k,math.nan) for k in ('x_m','y_m','heading_rad','width_m')]] if gate else []
        if not values or not all(math.isfinite(float(a)) for a in values) or np.shape(ranges)!=(360,):
            return 0.,0.,dict(basic,stop_reason='invalid_live_geometry_or_motion')
        if np.isnan(ranges).any() or np.any(ranges<=0):
            return 0.,0.,dict(basic,stop_reason='invalid_live_ranges')
        h=gate['heading_rad'];width=gate['width_m'];p=np.array([gate['x_m'],gate['y_m']]);n=np.array([math.cos(h),math.sin(h)]);side=np.array([-n[1],n[0]])
        if not 2.<width<5. or abs(h)>.35:
            return 0.,0.,dict(basic,stop_reason='outside_existing_finite_gate')
        # Preserve close raw-return stop; original navigator's zero is never raised.
        rays=np.arange(360)*math.pi/180-math.pi
        near=(ranges<.72)&(ranges>.05)&(np.cos(rays)>.0)&(abs(ranges*np.sin(rays))<.5)
        if np.any(near):return 0.,0.,dict(basic,stop_reason='close_front_return')
        clouds=ego_frames(frames,pose)
        if not clouds:return 0.,0.,dict(basic,stop_reason='missing_registered_paint')
        labels=None if source_masks is None else [source_masks[i] for i,(ax,ay,_,cloud) in enumerate(frames) if (ax-pose[0])**2+(ay-pose[1])**2<36 and len(cloud)]
        paint,semantic=stripe_semantics(clouds,gate,labels);distance=obstacle_grid(paint,hazards,ranges)
        # Lateral crossing targets and speeds are all checked jointly. Never
        # increase the incoming speed or the existing armed-finish .5m/s cap.
        speeds=np.array(sorted(set(min(v,.5,s) for s in (.5,.34,.20)),reverse=True))
        offsets=np.array([0.,-.2,.2,-.4,.4,-.6,.6,-.8,.8])
        speed,offset,preset=np.meshgrid(speeds,offsets,np.array([0.,-.29,.29]),indexing='ij')
        speed=speed.ravel();offset=offset.ravel();preset=preset.ravel();count=len(speed)
        dt=.07 if self.last_stamp is None else min(.12,max(.01,stamp-self.last_stamp));self.last_stamp=stamp
        x,y,theta,first=self.rollouts.run(80,dt,DT,p[0],p[1],h,motion_v,motion_w,speed,offset,preset)
        err=np.arctan2(np.sin(theta-h),np.cos(theta-h));lateral=(x-p[0])*side[0]+(y-p[1])*side[1];progress=(x-p[0])*n[0]+(y-p[1])*n[1]
        footprint=np.maximum(.46*abs(np.sin(err))+.37*abs(np.cos(err)),.32*abs(np.sin(err))+.41)
        finite=(np.max(abs(err),axis=1)<=.33)&np.all(abs(lateral)+footprint+.15<width/2,axis=1)
        gap=body_gap(distance,x,y,theta)
        # Same .13 preferred clearance and .075 collision clearance as guard.
        # Check current registered body plus the whole predicted sweep.
        prefix=np.hypot(x,y)<=1.25+.42*speed[:,None]
        preferred=np.min(np.where(prefix,gap,5.),axis=1)
        minimum=np.min(gap,axis=1)
        feasible=finite&(preferred>=.13)&(minimum>=.075)
        # Command changes obey the same2rad/s² yaw acceleration used in rollouts.
        command_w=np.clip(first,motion_w-2.*dt,motion_w+2.*dt)
        score=2.0*(progress[:,-1]-progress[:,0])-.9*abs(lateral[:,-1])-.45*abs(err[:,-1])+.7*np.minimum(minimum,.35)-.15*abs(offset)-.05*abs(command_w-w)
        score=np.where(feasible,score,-np.inf);best=int(np.argmax(score))
        meta=dict(semantic_stripe=semantic,paths=count,feasible_paths=int(np.count_nonzero(feasible)),current_heading_error_rad=-h,existing_heading_limit_rad=.35,predicted_limit_rad=.33)
        def guarded_original(vv,ww,info):
            if self.sensing_advance.release_on_useful_observation(stamp,pose,gate):
                return vv,ww,dict(meta,**info,sensing_advance=self.sensing_advance.status(stamp))
            # A full trajectory to a safe stop past the confirmed stripe
            # supersedes the short maneuver used to obtain another view.
            episode=self.sensing_advance
            if not episode.blocked and episode.epoch==gate.get('confirmation_stamp'):
                if info['action']=='finite_finish_braking_path':
                    return vv,ww,dict(meta,**info,sensing_advance=episode.status(stamp))
                from arrival_stop import command as stop_path
                complete=stop_path(gate,v,motion_v,motion_w,dt,distance,body_gap)
                if complete is not None:
                    fv,fw,proof=complete
                    return fv,fw,dict(meta,**proof,sensing_advance=episode.status(stamp))
            short=self.sensing_advance.command(stamp,pose,gate,v,motion_v,motion_w,dt,distance,body_gap)
            if short is not None:
                sv,sw,sm=short
                return sv,sw,dict(meta,**sm,sensing_advance=self.sensing_advance.status(stamp))
            return 0.,0.,dict(meta,action='joint_finish_stop',stop_reason='sensing_budget_requires_useful_reobservation',sensing_advance=self.sensing_advance.status(stamp))
        if not np.isfinite(score[best]):
            from arrival_stop import command as stop_path
            arrival=stop_path(gate,v,motion_v,motion_w,dt,distance,body_gap)
            if arrival is not None:
                vv,ww,info=arrival
                return guarded_original(vv,ww,info)
            approach=self.sensing_advance.command(stamp,pose,gate,v,motion_v,motion_w,dt,distance,body_gap)
            meta['sensing_advance']=self.sensing_advance.status(stamp)
            if approach is not None:
                vv,ww,info=approach
                return vv,ww,dict(meta,**info)
            return 0.,0.,dict(meta,action='joint_finish_stop',stop_reason='no_jointly_safe_gate_path',best_clearance_m=float(np.max(minimum)))
        return guarded_original(float(speed[best]),float(command_w[best]),dict(action='joint_finish_path',target_lateral_m=float(offset[best]),initial_heading_offset_rad=float(preset[best]),minimum_gap_m=float(minimum[best]),preferred_gap_m=float(preferred[best]),maximum_heading_error_rad=float(np.max(abs(err[best]))),nominal_v=v,nominal_w=w,command_v=float(speed[best]),command_w=float(command_w[best]),rollout_x_m=x[best,::5].tolist(),rollout_y_m=y[best,::5].tolist()))
