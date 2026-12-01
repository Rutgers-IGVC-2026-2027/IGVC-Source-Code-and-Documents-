"""Staged only: short forward-and-brake continuation within an ALREADY valid gate.

Reuses existing registered obstacle/paint grid and body_gap untouched. Never
crosses the gate in this phase, raises an upstream zero, or revives invalidation.
A future command must independently pass all upstream and original guard checks.
"""
import math
import numpy as np

def bound(x,lo,hi):return max(lo,min(hi,x))

def command(gate,limit,motion_v,motion_w,dt,distance,body_gap,*,advance_budget=.60,rest_budget=.75):
    gx,gy,h,width=(gate[k]for k in ('x_m','y_m','heading_rad','width_m'))
    if not all(math.isfinite(v)for v in (gx,gy,h,width,limit,motion_v,motion_w,dt)):return None
    c,s=math.cos(h),math.sin(h);initial=-gx*c-gy*s
    if not -4.<=initial<-.94 or not 2.<width<5. or abs(h)>.35 or not -.025<=motion_v<=.8 or abs(motion_w)>.8:return None
    for speed in dict.fromkeys(min(limit,cap)for cap in (.20,.12)):
        if speed<.12:continue
        for cap in (.60,.40,.25):
            advance=min(cap,advance_budget)
            target=min(initial+advance,-.80)
            if target-initial<.04:continue
            x=y=yaw=0.;v=motion_v;w=motion_w;positions=[(x,y,yaw)];brake_at=None;clock=0.;first_w=None
            for tick in range(210):
                step=dt if tick==0 else .07
                station=(x-gx)*c+(y-gy)*s;lateral=-(x-gx)*s+(y-gy)*c
                if station>=target and brake_at is None:brake_at=clock
                braking=brake_at is not None and clock-brake_at>=.14
                target_v=0. if braking else speed
                target_w=0. if braking else bound(2.2*(h+bound(math.atan2(-lateral,max(1.,1.-station)),-.20,.20)-yaw),-.5,.5)
                nw=bound(target_w,w-2.*step,w+2.*step);nv=bound(target_v,v-1.2*step,v+.8*step)
                if tick==0:first_w=nw
                midturn=.25*(w+nw)*step;travel=.5*(v+nv)*step
                x+=travel*math.cos(yaw+midturn);y+=travel*math.sin(yaw+midturn);yaw+=2.*midturn;v,w=nv,nw;clock+=step;positions.append((x,y,yaw))
                if braking and v==0. and w==0.:break
            else:continue
            x,y,theta=np.asarray(positions).T;progress=(x-gx)*c+(y-gy)*s;lateral=-(x-gx)*s+(y-gy)*c;err=theta-h
            footprint=np.maximum(.46*abs(np.sin(err))+.37*abs(np.cos(err)),.32*abs(np.sin(err))+.41)
            path_length=float(np.sum(np.hypot(np.diff(x),np.diff(y))))
            if path_length>rest_budget:continue
            if np.max(abs(err))>.33 or np.any(abs(lateral)+footprint+.15>=width/2) or progress[-1]>-.65:continue
            gap=body_gap(distance,x,y,theta);near=np.hypot(x,y)<=1.25+.42*speed
            if np.min(gap)<.075 or np.min(gap[near])<.13:continue
            return speed,first_w,dict(action='validated_gate_short_approach',target_progress_m=float(target),predicted_rest_progress_m=float(progress[-1]),advance_to_rest_m=float(progress[-1]-initial),predicted_rest_s=clock,minimum_gap_m=float(np.min(gap)),preferred_gap_m=float(np.min(gap[near])),maximum_heading_error_rad=float(np.max(abs(err))),rollout_x_m=x[::5].tolist(),rollout_y_m=y[::5].tolist(),retained_all_grid_constraints=True)
    return None


class SensingAdvance:
    """One finite sensing allowance per guard instance; never refill from views.

    Original full-gate paths may take control at any time. This fallback cannot
    refresh itself with repeated stripe observations or restart an invalid gate.
    """
    def __init__(self):
        self.epoch=None;self.started=None;self.used=0.;self.last=None;self.blocked=False;self.reason="unused";self.origin=None;self.initial_range=None;self.released=False

    def observe(self,stamp,pose,motion_v):
        if self.started is None:return
        if pose is None or len(pose)!=3 or not all(math.isfinite(z)for z in (stamp,*pose,motion_v)):
            self.blocked=True;self.reason="invalid_registered_motion";return
        if self.last is not None:
            at,xy,last_v=self.last;dt=stamp-at
            if dt<0:self.blocked=True;self.reason="regressed_registered_stamp";return
            if dt==0:return
            traveled=math.dist(xy,pose[:2]);wheel=.5*(abs(last_v)+abs(motion_v))*dt
            # Bound uncertainty from a callback gap using the same loaded
            # acceleration limit, without pretending a missing callback is zero.
            extra=.6*dt*dt if dt>.25 else 0.
            self.used+=max(traveled,wheel+extra)
        self.last=(stamp,tuple(pose[:2]),motion_v)

    def command(self,stamp,pose,gate,limit,motion_v,motion_w,dt,distance,body_gap):
        epoch=gate.get('confirmation_stamp')
        if epoch is None:self.reason="unconfirmed_gate";return None
        if self.started is not None:
            if epoch!=self.epoch:self.reason="different_gate_cannot_refill";return None
            if self.blocked:return None
            if stamp-self.started>4.5:self.reason="time_allowance_exhausted";return None
            if self.used>=.60:self.reason="motion_allowance_exhausted";return None
        result=command(gate,limit,motion_v,motion_w,dt,distance,body_gap,
                       advance_budget=.60-self.used,rest_budget=max(0.,.75-self.used))
        if result is None:self.reason="no_short_stopping_path_safe";return None
        # Only a selected sensing maneuver creates a reobservation obligation.
        # A rejected proposal returned zero and used none of this allowance.
        if self.started is None:
            self.epoch=epoch
            self.started=stamp
            self.last=(stamp,tuple(pose[:2]),motion_v)
            self.origin=tuple(pose[:2])
            self.initial_range=math.hypot(gate["x_m"],gate["y_m"])
        self.reason="bounded_sensing_approach"
        v,w,meta=result
        return v,w,dict(meta,sensing_allowance_m=.60,sensing_predicted_rest_allowance_m=.75,
                        sensing_used_m=self.used,sensing_age_s=stamp-self.started,
                        sensing_time_limit_s=4.5,allowance_refilled_by_observation=False)


    def status(self,stamp):
        return dict(reason=self.reason,epoch=self.epoch,used_m=self.used,
                    planned_allowance_m=.60,predicted_rest_allowance_m=.75,
                    age_s=None if self.started is None else stamp-self.started,
                    time_allowance_s=4.5,refill_from_observations=False,blocked=self.blocked,original_planner_released=self.released)


    def release_on_useful_observation(self,stamp,pose,gate):
        if self.started is None:return True
        if self.released:return True
        if self.blocked or gate.get('confirmation_stamp')!=self.epoch:return False
        obs=gate.get('accepted_body')
        if obs is None or len(obs)!=3 or not all(math.isfinite(z)for z in obs):return False
        # accepted_body exists only on a fresh observation accepted by the
        # original tracker. Require actual viewpoint change, closing, and
        # agreement with the already-registered finite plane; not mere repeats.
        progress=math.dist(self.origin,pose[:2])
        closing=self.initial_range-math.hypot(obs[0],obs[1])
        discrepancy=math.hypot(obs[0]-gate['x_m'],obs[1]-gate['y_m'])
        error=math.atan2(math.sin(obs[2]-gate['heading_rad']),math.cos(obs[2]-gate['heading_rad']))
        if stamp-self.started>=.12 and progress>=.25 and closing>=.20 and discrepancy<.45 and abs(error)<.15:
            self.released=True;self.reason='useful_new_gate_observation_releases_original_planner'
        return self.released
