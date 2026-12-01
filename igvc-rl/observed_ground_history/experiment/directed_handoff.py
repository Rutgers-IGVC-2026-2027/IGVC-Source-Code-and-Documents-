"""Conservative sensor-only local recovery handoff. Staged; never generates motion.

Retain a bounded directed wheel/IMU path that passed the registered paint guard.
Freeze it on first guard pivot. Do not translate back down the same observed path.
Previously observed directed curved continuation can authorize a real hairpin.
"""
from collections import deque
import math

def wrap(a):return math.atan2(math.sin(a),math.cos(a))

class DirectedHandoff:
    def __init__(self):
        self.history=deque(maxlen=240)
        self.preview=None
        self.frozen=None
        self.started=None
        self.turn=0.
        self.last_yaw=None
        self.mode=None
        self.last_stamp=None
        self.pivot_requested=0.
        self.last_budget_t=None
        self.published=deque(maxlen=80)
        self.stall_latched=False
        self.stall_evidence={}

    def record_published(self,t,v,w,pose):
        """Observe final command AFTER every downstream veto, never a proposal.

        Issued command time is only a stall opportunity, not motor work. Actual
        yaw comes from registered wheel/raw-IMU motion. Rejected commands add0.
        """
        if pose is None or not all(math.isfinite(z)for z in(t,v,w,*pose)):return
        if self.published and t<=self.published[-1][0]:return
        self.published.append((t,pose[2],v,w))
        while len(self.published)>1 and t-self.published[0][0]>1.6:self.published.popleft()
        issued=angle=moved=0.
        for a,b in zip(self.published,list(self.published)[1:]):
            dt=min(.20,b[0]-a[0])
            if abs(a[2])<=.04 and abs(a[3])>=.10:
                issued+=dt;angle+=abs(a[3])*dt;moved+=abs(wrap(b[1]-a[1]))
        if not self.stall_latched:
            self.stall_evidence=dict(issued_pivot_s=issued,issued_angle_rad=angle,actual_yaw_rad=moved)
        if self.frozen is not None and issued>=1.2 and angle>=.25 and moved<.025:
            self.stall_latched=True

    @staticmethod
    def segment_match(path,pose):
        x,y,h=pose;best=None
        for a,b in zip(path,path[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1];ll=dx*dx+dy*dy
            if ll<.0025:continue
            f=max(0.,min(1.,((x-a[0])*dx+(y-a[1])*dy)/ll))
            gap=math.hypot(x-a[0]-f*dx,y-a[1]-f*dy)
            candidate=(gap,abs(wrap(h-math.atan2(dy,dx))))
            if best is None or candidate[0]<best[0]:best=candidate
        return best

    def update(self,t,pose,v,w,meta,*,camera_pose=None,model=None,extent=None,
               raw_confidence=0.,wheel=0.,fresh=True,finish_guidance=False):
        def unchanged(reason,**fields):return v,w,dict(state=reason,active=self.frozen is not None,**fields)
        mode=meta.get('mode')
        finish=(finish_guidance or meta.get('finish_armed') or meta.get('finished') or meta.get('finish_stop')
                or (meta.get('finish_tracker')or{}).get('armed')
                or (meta.get('finish_tracker')or{}).get('finished'))
        if finish:
            self.frozen=None;self.history.clear();self.preview=None
            return unchanged('finish_guidance_has_priority')
        if mode not in ('lane_in','lane_out'):
            self.frozen=None;self.history.clear();self.preview=None;self.mode=mode
            return unchanged('outside_lane_phase')
        if mode!=self.mode:
            self.frozen=None;self.history.clear();self.preview=None;self.mode=mode
        if pose is None or len(pose)!=3 or not all(math.isfinite(z)for z in (t,*pose,v,w,wheel)):
            if self.frozen is not None:return 0.,0.,dict(state='unknown_registered_motion_hold',active=True)
            return unchanged('unavailable_registered_motion')
        if not fresh:
            if self.frozen is not None:return 0.,0.,dict(state='stale_recovery_evidence_hold',active=True)
            return unchanged('fresh_evidence_required_before_recording')
        x,y,h=pose
        if self.last_stamp is not None and t<self.last_stamp:
            self.frozen=None;self.preview=None;self.history.clear()
            return 0.,0.,dict(state='regressed_motion_hold',active=True)
        self.last_stamp=t
        action=(meta.get('rail_guard')or{}).get('action')
        incoming=None
        if len(self.history)>=2:
            a,b=self.history[-2][1],self.history[-1][1]
            incoming=math.atan2(b[1]-a[1],b[0]-a[0])
        # Extent must be metric paired support, never dimensionless vote counts.
        if (self.frozen is None and camera_pose is not None and model is not None
            and extent is not None and math.isfinite(extent) and extent>=1.4
            and raw_confidence>=.54 and len(model)==5
            and incoming is not None and abs(wrap(camera_pose[2]+model[0]-incoming))<.65
            and all(math.isfinite(z)for z in (*camera_pose,*model))):
            hh,d,k,onset,width=model
            if abs(d)+math.hypot(.46,.37)+.055<width/2:
                path=[]
                for i in range(1+int(min(6.45,extent)/.1)):
                    s=i*.1;straight=min(s,onset);cs=s-straight
                    xx=straight+(math.sin(k*cs)/k if abs(k)>1e-8 else cs)
                    yy=(1-math.cos(k*cs))/k if abs(k)>1e-8 else 0.
                    # LaneMemory._path_geometry defines offset in the fitted
                    # tangent's normal, so rotate it with both heading and arc.
                    a=camera_pose[2]+hh;c,ss=math.cos(a),math.sin(a)
                    path.append((camera_pose[0]+c*xx-ss*(yy+d),
                                 camera_pose[1]+ss*xx+c*(yy+d)))
                self.preview=(t,path)
        if self.frozen is None and action=='pivot' and len(self.history)>=3:
            traveled=sum(math.dist(a[1],b[1])for a,b in zip(self.history,list(self.history)[1:]))
            if traveled>=.8:
                self.frozen=dict(path=[p for _,p in self.history],preview=self.preview if self.preview and t-self.preview[0]<=1.0 else None,origin=(x,y))
                self.started=t;self.turn=0.;self.last_yaw=h
                self.pivot_requested=0.;self.last_budget_t=t
                self.published.clear();self.stall_latched=False;self.stall_evidence={}
        if self.frozen is None:
            if wheel>.15 and action in ('clear','steer') and meta.get('lane_confidence',0)>=.58:
                if not self.history or math.dist(self.history[-1][1],(x,y))>=.08:self.history.append((t,(x,y)))
                while self.history and t-self.history[0][0]>12.:self.history.popleft()
                while len(self.history)>2 and sum(math.dist(a[1],b[1])for a,b in zip(self.history,list(self.history)[1:]))>6.:self.history.popleft()
            return unchanged('recording_directed_travel')
        self.turn+=abs(wrap(h-self.last_yaw));self.last_yaw=h
        dt=0. if self.last_budget_t is None else max(0.,min(.12,t-self.last_budget_t))
        self.last_budget_t=t
        # Do not integrate a proposed pivot as motor work. The final published
        # command is observed separately after all later vetoes.
        old=self.segment_match(self.frozen['path'],pose)
        preview=self.frozen['preview'];forward=self.segment_match(preview[1],pose) if preview else None
        # Only directed geometry frozen BEFORE pivot may validate an opposite
        # heading. A new view of the old path facing backwards is insufficient.
        curved_ok=bool(forward and forward[0]<=.40 and forward[1]<=.50)
        opposite=bool(old and old[0]<=.65 and old[1]>=2.05)
        fresh_forward=bool(old and old[1]<.65 and camera_pose is not None and model is not None
            and extent is not None and extent>=1.4 and raw_confidence>=.72
            and abs(wrap(camera_pose[2]+model[0]-h))<.35)
        if fresh_forward:
            self.frozen=None;self.history.clear();self.preview=None
            return unchanged('fresh_directed_forward_handoff')
        if curved_ok:
            if math.dist((x,y),self.frozen['origin'])>1.5:
                self.frozen=None;self.history.clear();self.preview=None
            return unchanged('validated_directed_continuation',match=forward)
        if opposite and v>.04:
            return 0.,0.,dict(state='opposite_path_departure_hold',active=True,match=old,turn_rad=self.turn,held_requested_v=v,held_requested_w=w)
        # Forward maneuver time must not consume the later pivot allowance.
        # Bound measured angular travel. A separately observed final-command
        # attempt can detect a stalled actuator without charging rejected work.
        if v<=.04 and abs(w)>.02 and self.turn>1.7:
            guard=meta.get('rail_guard') or {}
            error=guard.get('error')
            checked_rate=guard.get('checked_rate')
            # Cumulative motor work includes turns in both directions. A finite
            # clearance-checked pivot can remain strictly forward-facing even
            # after that budget. The sum bounds every heading on its sweep.
            forward_pivot=(v==0. and action=='pivot' and old is not None and old[0]<=.65
                and error is not None and math.isfinite(error) and w*error>0.
                and checked_rate is not None and math.isclose(w,checked_rate,abs_tol=1e-8)
                and old[1]+abs(error)<math.pi/2)
            if not forward_pivot:
                return 0.,0.,dict(state='bounded_acquisition_hold',active=True,match=old,turn_rad=self.turn,
                                  held_requested_v=v,held_requested_w=w)
            if not self.stall_latched:
                return unchanged('checked_forward_facing_pivot',match=old,turn_rad=self.turn,
                                 maximum_heading_error_rad=old[1]+abs(error))
        if v<=.04 and abs(w)>.02 and self.stall_latched:
            return 0.,0.,dict(state='published_pivot_stall_hold',active=True,match=old,turn_rad=self.turn,
                              stall=dict(self.stall_evidence),held_requested_v=v,held_requested_w=w)
        if old and old[0]>.9 and math.dist((x,y),self.frozen['origin'])>=1.5 and wheel>.15 and action in ('clear','steer') and meta.get('lane_confidence',0)>=.58:
            self.frozen=None;self.history.clear();self.preview=None
            return unchanged('fresh_separate_corridor_handoff')
        return unchanged('bounded_existing_local_maneuver',match=old,turn_rad=self.turn)
