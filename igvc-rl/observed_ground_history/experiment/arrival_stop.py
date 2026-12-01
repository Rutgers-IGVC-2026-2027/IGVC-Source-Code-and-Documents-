"""Candidate that crosses a confirmed finite gate and brakes before retained downstream paint."""
import math
import numpy as np

def bound(value, lo, hi):
    return max(lo,min(hi,value))

def command(gate,limit,motion_v,motion_w,dt,distance,body_gap):
    # The tracker owns completion. A target beyond its full-body plus 0.10 m
    # continuation requirement bounds the terminal segment and its braking tail.
    gx,gy,h,width=(gate[k] for k in ('x_m','y_m','heading_rad','width_m'))
    c,s=math.cos(h),math.sin(h)
    initial=-gx*c-gy*s
    if not -2.2<=initial<=.94 or not -.025<=motion_v<=.8 or abs(motion_w)>.8:return None
    # The 0.12 s terminal pose proof is a stationary hold, not a distance to
    # travel. Try braking as soon as full-body clearance is achievable; the
    # rollout below still includes 0.14 s command reaction and wheel braking.
    current_front=.46*abs(c)+.37*abs(s)
    required=current_front+.20
    for trigger in dict.fromkeys((required+.02,required+.06,required+.10,.86)):
        for speed in dict.fromkeys(min(limit,cap) for cap in (.50,.34,.20)):
            if speed<.12:continue
            x=y=yaw=0.;v=motion_v;w=motion_w
            first_w=first_v=None;positions=[(x,y,yaw)]
            brake_at=None;clock=0.
            for tick in range(210):
                step=dt if tick==0 else .07
                station=(x-gx)*c+(y-gy)*s
                lateral=-(x-gx)*s+(y-gy)*c
                if station>=trigger and brake_at is None:brake_at=clock
                braking=brake_at is not None and clock-brake_at>=.14
                target_v=0. if braking else speed
                target_w=0. if braking else bound(2.2*(h+bound(math.atan2(-lateral,max(1.,1.-station)),-.20,.20)-yaw),-.5,.5)
                next_w=bound(target_w,w-2.*step,w+2.*step)
                # Loaded Gazebo bounds. During reaction retain pre-brake demand.
                next_v=bound(target_v,v-1.2*step,v+.8*step)
                if tick==0:first_v,first_w=(0. if brake_at is not None else speed),next_w
                midturn=.25*(w+next_w)*step;travel=.5*(v+next_v)*step
                x+=travel*math.cos(yaw+midturn);y+=travel*math.sin(yaw+midturn);yaw+=2.*midturn
                v,w=next_v,next_w;clock+=step;positions.append((x,y,yaw))
                if braking and v==0. and w==0.:break
            else:continue
            x,y,theta=np.asarray(positions).T
            progress=(x-gx)*c+(y-gy)*s;lateral=-(x-gx)*s+(y-gy)*c
            err=theta-h
            footprint=np.maximum(.46*abs(np.sin(err))+.37*abs(np.cos(err)),.32*abs(np.sin(err))+.41)
            terminal_front=.46*abs(math.cos(err[-1]))+.37*abs(math.sin(err[-1]))
            # Preserve a finite estimator-noise reserve over the tracker proof.
            required_rest=terminal_front+.20+.08
            if progress[-1]<required_rest:continue
            if np.max(abs(err))>.33 or np.any(abs(lateral)+footprint+.15>=width/2):continue
            gap=body_gap(distance,x,y,theta)
            near=np.hypot(x,y)<=1.25+.42*speed
            if np.min(gap)<.075 or np.min(gap[near])<.13:continue
            return first_v,first_w,dict(action='finite_finish_braking_path',target_brake_progress_m=float(trigger),
                required_tracker_progress_m=float(terminal_front+.20),required_rest_progress_m=float(required_rest),
                predicted_rest_progress_m=float(progress[-1]),predicted_rest_s=clock,minimum_gap_m=float(np.min(gap)),
                preferred_gap_m=float(np.min(gap[near])),maximum_heading_error_rad=float(np.max(abs(err))),
                command_v=first_v,command_w=first_w,rollout_x_m=x[::5].tolist(),rollout_y_m=y[::5].tolist())
    return None
