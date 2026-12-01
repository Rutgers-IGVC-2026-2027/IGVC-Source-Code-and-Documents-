"""Interrupt a repetitive scan only while the current camera supports both rails."""
import math
from reentry_legacy import ReentryDecision, ReentrySelector as Baseline

class ReentrySelector(Baseline):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.view=None
        self.last_unique=None
        self.confirmed_travel=0.0
        # Current single-rail paint may continue through a bend before the
        # second rail enters the camera. Keep its side and tangent tied to
        # successive onboard poses; never add an inferred rail to paint memory.
        self.partial=None
        self.partial_travel=0.0
        self.partial_misses=0
        self.incoming=[]

    def _remember_incoming(self,t,x,y,goal_index):
        if goal_index!=3 or not all(map(math.isfinite,(t,x,y))):
            return
        if not self.incoming or math.hypot(x-self.incoming[-1][0],y-self.incoming[-1][1])>=.20:
            self.incoming.append((x,y))
            self.incoming=self.incoming[-45:]

    def _retrace(self,x,y,world_heading):
        # An outgoing turn can be 110–135 degrees from the incoming GPS ray.
        # Reject an actual return only when its near-future footprint overlays
        # a *measured* segment of the path just traversed through NML.
        if len(self.incoming)<5:
            return False
        qx=x+1.2*math.cos(world_heading)
        qy=y+1.2*math.sin(world_heading)
        return any(math.hypot(qx-px,qy-py)<.48 and math.hypot(x-px,y-py)>.72
                   for px,py in self.incoming)

    def _candidate_geometry(self,x,y,yaw,p):
        confidence=p.get('lane_confidence',0.)
        h=p.get('lane_heading')
        if h is None or not math.isfinite(h) or confidence<.58 or abs(h)>1.15:
            return False,math.nan,math.nan
        world=math.remainder(yaw+h,2*math.pi)
        model=p.get('lane_model')
        if model is not None:
            if len(model)!=5 or not all(map(math.isfinite,model)):
                return False,world,math.nan
            width=model[4]
            if not 2.7<=width<=4.5 or abs(model[1])>width/2-.25:
                return False,world,math.nan
        else:
            target=p.get('corridor_target_y_m',math.nan)
            if not math.isfinite(target) or abs(target)>1.15:
                return False,world,math.nan
        if self._retrace(x,y,world):
            return False,world,math.nan
        return True,world,self._lateral_from_exit(x,y)

    def _single_rail(self,t,x,y,yaw,remembered,memory,camera_stamp,wheel_speed):
        if camera_stamp is None or not -.04<=t-camera_stamp<=.22:
            return False
        support=(memory or {}).get('live_support') or []
        model=(remembered or {}).get('lane_model')
        if len(support)!=2 or model is None or len(model)!=5:
            return False
        if not all(map(math.isfinite,(*support,*model))):
            return False
        side=0 if support[0]>support[1] else 1
        if support[side]<2.0 or support[1-side]>.7:
            return False
        h,offset,curvature,onset,width=model
        if not (2.7<=width<=4.5 and abs(offset)<width/2-.25
                and abs(h)<1.1 and abs(curvature)<.5 and 0<=onset<=3.1
                and remembered.get('lane_confidence',0)>=.43):
            return False
        world=math.remainder(yaw+h,2*math.pi)
        old=self.partial
        if old is None:
            # The last two judge goals give only an incoming prior. Once a
            # visible rail is tracked through motion, its tangent may turn.
            if ((self._exit_pose is not None and
                 math.hypot(x-self._exit_pose[0],y-self._exit_pose[1])>4.5)
                    or self._retrace(x,y,world)):
                return False
            self.partial=(camera_stamp,x,y,world,side,camera_stamp,x,y)
            self.partial_travel=0.0
            return True
        last_stamp,lx,ly,last_world,last_side,start_stamp,sx,sy=old
        if camera_stamp<last_stamp or camera_stamp-last_stamp>.32 or side!=last_side:
            self.partial=None
            self.partial_travel=0.0
            self.partial_misses=0
            return False
        if camera_stamp==last_stamp:
            return True  # A reused image cannot extend the observed path.
        step=math.hypot(x-lx,y-ly)
        dt=camera_stamp-last_stamp
        if step>.20 or abs(offset)>width/2-.25:
            self.partial=None
            self.partial_travel=0.0
            self.partial_misses=0
            return False
        if abs(math.remainder(world-last_world,2*math.pi))>.36+1.2*step:
            # A single camera fit can jump on broken paint. Do not build
            # motion evidence from it, but keep the last registered tangent
            # available for the next distinct view.
            self.partial_misses+=1
            if self.partial_misses>=3:
                self.partial=None
                self.partial_travel=0.0
                self.partial_misses=0
            return False
        self.partial_misses=0
        forward=(x-lx)*math.cos(last_world)+(y-ly)*math.sin(last_world)
        if forward<-.025:
            self.partial=None
            self.partial_travel=0.0
            self.partial_misses=0
            return False
        # Pose drift during a stationary camera scan cannot count as the
        # physical parallax needed for a one-sided handoff.
        if (math.isfinite(wheel_speed) and wheel_speed>.05
                and step<=max(.09,wheel_speed*dt+.07)):
            self.partial_travel+=max(0.,forward)
        self.partial=(camera_stamp,x,y,world,side,start_stamp,sx,sy)
        return True

    def update(self,t,x,y,yaw,raw_perception,remembered_perception,memory_diagnostics,*,
               goal_index,camera_stamp=None,exit_pose=None,finish_armed=False,wheel_speed=0.):
        self._remember_incoming(t,x,y,goal_index)
        answer=super().update(t,x,y,yaw,raw_perception,remembered_perception,memory_diagnostics,
                              goal_index=goal_index,camera_stamp=camera_stamp,exit_pose=exit_pose,finish_armed=finish_armed)
        if goal_index!=4 or answer.handoff_complete:
            self.partial=None
            self.partial_travel=0.0
            self.partial_misses=0
        if goal_index!=4 or answer.handoff_complete or self._scan_since is None:
            self.view=None
            # A single current rail can support rolling re-entry even before
            # the blind distance expires. The normal collision and paint
            # guards still run for the rails_provisional decision.
            if answer.reason not in ('seeking_fresh_rails','align_exit_heading'):
                return answer
        if answer.reason not in ('rails_provisional','scan_for_paired_rails','seeking_fresh_rails','align_exit_heading'):
            return answer
        if answer.reason in ('scan_for_paired_rails','seeking_fresh_rails','align_exit_heading'):
            if self._single_rail(t,x,y,yaw,remembered_perception,memory_diagnostics,camera_stamp,wheel_speed):
                if self.partial_travel>=1.0 and camera_stamp-self.partial[5]>=1.5:
                    self.handoff_complete=True
                    return ReentryDecision(dict(remembered_perception),True,None,None,'reentry_handed_off',True)
                incoming_error=abs(math.remainder(self.partial[3]-self.heading,2*math.pi))
                cap=.16 if incoming_error>.85 and self.partial_travel<.35 else .32
                return ReentryDecision(dict(remembered_perception),True,cap,None,'rails_provisional')
            return answer
        if camera_stamp is None or not -.04<=t-camera_stamp<=.22 or not math.isfinite(wheel_speed):
            return answer
        support=(memory_diagnostics or {}).get('live_support') or []
        model=(remembered_perception or {}).get('lane_model')
        if len(support)!=2 or not model or not all(map(math.isfinite,(*model,*support))):
            return answer
        valid,h,lateral=self._candidate_geometry(x,y,yaw,remembered_perception)
        if not valid or min(support)<1.4 or not 3.0<=model[4]<=5.9 or abs(model[1])>model[4]*.36:
            return answer
        if self.view:
            t0,h0,lat0=self.view
            if (camera_stamp-t0>1.5 or abs(math.remainder(h-h0,2*math.pi))>.32 or abs(lateral-lat0)>.46
                  or self.last_unique is None or camera_stamp-self.last_unique>.26):
                self.view=None
        if self.view is None:
            self.view=(camera_stamp,h,lateral)
            self.last_unique=camera_stamp
            self.confirmed_travel=0.
        dt=camera_stamp-self.last_unique
        if dt<0:return answer
        self.last_unique=camera_stamp
        self.confirmed_travel+=min(.45,max(0.,wheel_speed))*dt
        # Every forward command requires a currently legal paired image; repeated
        # control ticks can reuse it briefly but cannot certify a new observation.
        if camera_stamp-self.view[0]>=.42 and self.confirmed_travel>=.18:
            self.handoff_complete=True
            return ReentryDecision(dict(remembered_perception),True,None,None,'reentry_handed_off',True)
        # A live two-sided view has been found. Replace the periodic search yaw
        # with a slow corridor-following command through normal collision checks.
        return ReentryDecision(dict(remembered_perception),True,.24,None,'rails_provisional')
