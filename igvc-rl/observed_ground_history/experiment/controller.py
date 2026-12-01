"""Live controller entry point. Its only course-specific input file is the judge's GPS list."""
import argparse, csv, json, math, signal, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data as qos
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image, PointCloud2, Imu, NavSatFix
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from ground_profile import GroundProfile
from decision_trace import DecisionTrace
from grade_axis import GradeAxis
from active_look import CornerLook
from terminal_look import TerminalLook, TerminalSnapshots, body_supported
from shadow_policy import Shadow
from perception import perceive, perceive_finish
from image_features import ImageFeatures
from oblique_finish import ObliqueFinish
from double_bar_finish import DoubleBarFinish
from strong_two import StrongTwoBarFinish
from navigation import Navigator
from directed_handoff import DirectedHandoff
from rail_guard import RailGuard
from finish_inputs import FinishInputs
from finish_corridor import relative_gate
from motion_ingress import MotionIngress
from observed_curve import ObservedCurve,pivot_free
from outer_rail import OutsideTurn
from continuity import MarkedTurnContinuity
from rail_offset import ObservedRailTurn
from sweep_view import SweepView
from reentry import ReentrySelector, ReentryDecision
from mission_pairs import canonical_pairs, canonical_origin, load_pairs
from mission_assignment import PairAssignment
from painted_hazards import PaintedHazards
from position_filter import OnboardPosition
from onboard_heading import Heading
from occlusion_lane_memory import OcclusionLaneMemory
cv2.setNumThreads(1)

def stamp(s):
    return s.sec + s.nanosec*1e-9

def enu(lat,lon,origin):
    a=6378137.0
    e2=6.69437999014e-3
    ref=math.radians(origin[0])
    k=1-e2*math.sin(ref)**2
    return (math.radians(lon-origin[1])*a*math.cos(ref)/math.sqrt(k),
            math.radians(lat-origin[0])*a*(1-e2)/k**1.5)

class Live(Node):
    def __init__(self,mission,writer,armed,planner_adapter=None):
        super().__init__('rutgers_live_controller')
        self.planner_adapter=planner_adapter
        self.raw_cloud=None
        if planner_adapter is not None: planner_adapter.attach(self)
        self.heading=Heading()
        self.memory=OcclusionLaneMemory()
        self.lane_worker=ThreadPoolExecutor(max_workers=2,thread_name_prefix="rolling_lane")
        pairs=canonical_pairs(mission)
        self.origin=canonical_origin(pairs)
        enu_pairs={label:[enu(v['latitude_deg'],v['longitude_deg'],self.origin) for v in pair] for label,pair in pairs.items()}
        self.assignment=PairAssignment(enu_pairs)
        self.nav=Navigator(None)
        self.reentry=None
        self.paint=PaintedHazards()
        self.directed_handoff=DirectedHandoff()
        self.rail_guard=RailGuard()
        self.rail_guard.finish_capture=FinishInputs(Path(writer.name).parent)
        self.motion_ingress=MotionIngress()
        self.observed_curve=ObservedCurve()
        self.outside_turn=OutsideTurn()
        self.turn_continuity=MarkedTurnContinuity()
        self.rail_turn=ObservedRailTurn()
        self.dense_view=SweepView()
        self.position=OnboardPosition()
        self.corner_look=CornerLook()
        self.terminal_look=TerminalLook()
        self.terminal_snapshots=TerminalSnapshots()
        self.grade_axis=GradeAxis()
        self.body_roll=0.
        self.road=None
        self.oblique_finish=ObliqueFinish()
        self.double_bar_finish=StrongTwoBarFinish()
        self.decision_trace=DecisionTrace()
        self.shadow=Shadow(Path(__file__).with_name('actor_weights.npz'))
        self.imu_yaw_rate=0.
        self.writer=writer
        self.armed=armed
        self.started=False
        self.candidate_epoch=None
        self.last_graph_check=-10.
        self.s={}
        self.wall={}
        self.clock=None
        self.done=False
        self.pub=self.create_publisher(Twist,'/cmd_vel',1)
        for name,kind,topic,callback in [('camera',Image,'/camera/image',self.camera),('scan',PointCloud2,'/lidar/points',self.scan),('gps',NavSatFix,'/onboard/gps',self.gps),('imu',Imu,'/igvc/imu',self.imu),('wheel',Odometry,'/odom',self.wheel)]:
            def receive(m,key=name,cb=callback):
                value=cb(m)
                if value is not None:
                    self.s[key]=(stamp(m.header.stamp),value)
                    self.wall[key]=time.monotonic()
            self.create_subscription(kind,topic,receive,qos)
        self.create_subscription(Clock,'/clock',lambda m:setattr(self,'clock',stamp(m.clock)),qos)
        self.create_timer(1/15,self.control)

    def camera(self,m):
        if m.encoding.lower() not in ('rgb8','bgr8'): raise ValueError(m.encoding)
        rgb=np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3)
        return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR) if m.encoding.lower()=='rgb8' else rgb.copy()

    def scan(self,m):
        offsets={f.name:f.offset for f in m.fields}
        dtype=np.dtype({'names':['x','y','z'],'formats':['>f4' if m.is_bigendian else '<f4']*3,'offsets':[offsets[k] for k in ['x','y','z']],'itemsize':m.point_step})
        p=np.ndarray((m.height,m.width),dtype,buffer=m.data,strides=(m.row_step,m.point_step))
        x,y,z=(p[k].ravel() for k in ['x','y','z'])
        live=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)
        if self.planner_adapter is not None:
            self.raw_cloud=np.column_stack((x[live],y[live],z[live]))
        # Keep the near-horizontal band of the actual 32-beam cloud. Reject floor and robot returns.
        ranges=np.full(360,np.inf)
        with np.errstate(invalid='ignore'):
            xy=np.hypot(x,y)
            valid=live&(xy>.47)&(xy<20)&(z>-.18)&(z<.24)
        angles=np.arctan2(y[valid],x[valid])
        idx=np.rint((angles+np.pi)*180/np.pi).astype(int)%360
        np.minimum.at(ranges,idx,xy[valid])
        self.road=GroundProfile.observe(x[live],y[live],z[live])
        return ranges

    def gps(self,m):
        if not all(math.isfinite(v) for v in (m.latitude,m.longitude)): return None
        return enu(m.latitude,m.longitude,self.origin)

    def imu(self,m):
        self.imu_yaw_rate=float(m.angular_velocity.z)
        q=m.orientation
        self.body_roll=math.atan2(2*(q.w*q.x+q.y*q.z),1-2*(q.x*q.x+q.y*q.y))
        return (math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),
                math.asin(max(-1,min(1,2*(q.w*q.y-q.z*q.x)))))

    def wheel(self,m): return m.twist.twist.linear.x

    def control(self):
        tick=time.monotonic()
        if self.armed and not self.started and tick-self.last_graph_check>0.5:
            self.last_graph_check=tick
            pubs=[v.node_name for v in self.get_publishers_info_by_topic('/cmd_vel')]
            subs=[v.node_name for v in self.get_subscriptions_info_by_topic('/cmd_vel')]
            graph=dict(publishers=pubs,subscribers=subs,inputs=[(n,k) for n,k in self.get_subscriber_names_and_types_by_node(self.get_name(),self.get_namespace())])
            graph['motion_inputs']=[]
            if 'rutgers_onboard_motion' in self.get_node_names():
                graph['motion_inputs']=list(self.get_subscriber_names_and_types_by_node('rutgers_onboard_motion',self.get_namespace()))
            motion_topics={row[0] for row in graph['motion_inputs']}
            if pubs==['rutgers_live_controller'] and sum('bridge' in n for n in subs)==1 and motion_topics=={'/igvc/imu','/odom'}:
                path=self.armed.parent/'graph.json'; tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(graph));tmp.replace(path)
        startup_ready=self.motion_ingress.buffer.establish_startup_epoch(self.rail_guard,self.clock,tick)
        if startup_ready:self.motion_ingress.buffer.apply(self.rail_guard)
        v=w=0.
        meta={}
        state='waiting'
        ages={k:round(tick-t,4) for k,t in self.wall.items()}
        simages={k:round(self.clock-s[0],4) for k,s in self.s.items()} if self.clock is not None else {}
        if startup_ready and len(self.s)==5 and len(simages)==5 and max(ages.values())<.4 and max(simages.values())<.4:
            x,y=self.s['gps'][1]
            yaw,pitch=self.s['imu'][1]
            yaw=self.heading.update(self.clock,x,y,yaw,self.s['wheel'][1],self.s['gps'][0])
            raw_xy=(x,y)
            x,y=self.position.update(self.clock,x,y,yaw,self.s['wheel'][1],self.s['gps'][0])
            ranges=self.s['scan'][1]
            image=self.s['camera'][1]
            frame_stamp=self.s['camera'][0]
            scan_stamp=self.s['scan'][0]
            raw_ground=self.road if self.road is not None and abs(scan_stamp-frame_stamp)<.18 else None
            aligned_ground=None
            if raw_ground is not None:
                aligned_ground=raw_ground.at_exposure(
                    self.rail_guard.pose_at(scan_stamp),self.rail_guard.pose_at(frame_stamp),
                    self.motion_ingress.buffer.attitudes_at(scan_stamp,frame_stamp))
            # Current avoidance can still use a recent original measurement.
            # Only exposure-registered terrain supports permanent far paint.
            current_ground=aligned_ground if aligned_ground is not None else raw_ground
            profile=current_ground if current_ground is not None and current_ground.need(pitch) else None
            ground=profile if profile is not None else pitch
            wheel=self.s['wheel'][1]
            self.memory.reacquiring=(self.nav.mode=="waypoints" or
                (self.nav._exit_reached_at is not None and self.clock-self.nav._exit_reached_at<8.0) or self.terminal_look.active)
            lane_task=self.lane_worker.submit(self.memory.update,image,x,y,yaw,ground,frame_stamp,{},wheel_speed_mps=wheel,scan_ranges=ranges,scan_stamp=self.s['scan'][0])
            image_features=ImageFeatures(image)
            finish_profile=aligned_ground
            finish_eligible=self.nav.goal_index>=4 and self.nav.mode=='lane_out'
            if finish_eligible and finish_profile is not None:
                # Materialize shared read-only image features before the parallel readers.
                _=image_features.hsv,image_features.blur7
            finish_task=self.lane_worker.submit(self.oblique_finish.update,
                image,finish_profile,frame_stamp,self.s['scan'][0],(x,y,yaw),
                pitch=pitch,roll=self.body_roll,eligible=finish_eligible,features=image_features)
            vp=perceive(image,ranges,-math.pi,math.pi/180,pitch=ground,features=image_features)
            raw=dict(vp)
            after_vision=time.monotonic()
            lane_task.result()
            vp=self.memory.update(image,x,y,yaw,ground,frame_stamp,vp,wheel_speed_mps=wheel,scan_ranges=ranges,scan_stamp=self.s['scan'][0])
            after_memory=time.monotonic()
            mission_evidence=dict(vp,raw_lane_confidence=raw.get('lane_confidence',0.),
                live_lane_support=self.memory.diagnostics.get('live_support'))
            self.nav._visit_fix = (self.s['gps'][0], raw_xy)
            if self.nav.goal_index == 0 and not self.nav.entrance_active:
                self.assignment.update(self.clock,(x,y,yaw),mission_evidence,camera_stamp=frame_stamp,
                gps_stamp=self.s['gps'][0],wheel_speed=wheel, gps_xy=raw_xy,
                wheel_stamp=self.s['wheel'][0],imu_stamp=self.s['imu'][0])
            if self.nav.goal_index == 0 and self.assignment.ordered is not None:
                self.nav.set_approach(self.assignment.ordered, self.assignment.fix_stamp)
                self.nav.observe_approach(self.clock,(x,y,yaw),vp.get('lane_model'),
                    self.memory.diagnostics.get('paired_extent_m'),
                    lambda target:self.rail_guard.open_segment_to(target,frame_stamp,ranges,
                        vp.get('hazards',[]),self.memory.last_paint))
                if self.nav.entrance_active:
                    self.assignment.status['state'] = 'pursuing_confirmed_approach'
            elif self.nav.goal_index > 0:
                self.assignment.status['state'] = 'entrance_visited'
            if self.reentry is None and self.nav.mission is not None and self.nav.goal_index>=3:
                self.reentry=ReentrySelector(self.nav.mission)
            if self.reentry is None:
                selection=ReentryDecision(dict(vp),False,None,None,'before_exit')
            else:
                selection=self.reentry.update(self.clock,x,y,yaw,raw,vp,self.memory.diagnostics,
                           goal_index=self.nav.goal_index,camera_stamp=frame_stamp,
                           exit_pose=self.nav._exit_reached_pose,wheel_speed=wheel,finish_armed=self.nav._finish_stripe_world is not None)
            vp=selection.perception
            if selection.reason=="seeking_fresh_rails":
                offset=self.reentry._lateral_from_exit(x,y)
                guide=self.reentry.heading-math.atan2(offset,2.3)
                vp["exit_heading_error"]=math.atan2(math.sin(guide-yaw),math.cos(guide-yaw))
            vp["hazards"]=self.paint.update(frame_stamp,x,y,yaw,vp.get("hazards",[]))
            # GroundProfile outputs BODY-frame intersections. Finish always
            # uses that explicit contract; never rescale by accumulated height.
            finish_raw={}
            if finish_profile is not None and self.nav.goal_index>=4 and self.nav.mode=='lane_out':
                finish_raw=raw if profile is finish_profile else perceive_finish(image,finish_profile,features=image_features)
                finish_raw=dict(finish_raw,finish_projection_contract='body_ground_profile_v1')
            oblique_finish=finish_task.result()
            finish_raw=self.oblique_finish.merge_raw(finish_raw,oblique_finish)
            vp['finish_alignment']=oblique_finish
            terminal_observation=self.terminal_look.observe(self.clock,frame_stamp,
                (x,y,yaw),oblique_finish,finish_profile,self.s['scan'][0],pitch,
                self.body_roll,wheel,
                eligible=self.nav.mode=='lane_out' and self.nav.goal_index>=4 and self.nav._finish_stripe_world is None,
                width=image.shape[1],height=image.shape[0],lane_model=vp.get('lane_model'),
                lane_support=self.memory.diagnostics.get('live_support') or [])
            double_bar_finish=self.double_bar_finish.update(
                oblique_finish.get('candidates',[]),finish_profile,frame_stamp,self.s['scan'][0],
                self.rail_guard.pose_at(frame_stamp),vp.get('lane_model'),
                self.memory.diagnostics.get('live_support') or [],
                eligible=self.nav.goal_index>=4 and self.nav.mode=='lane_out' and not self.nav.finish_tracker.invalidated,
                pitch=pitch,roll=self.body_roll,image=image,features=image_features)
            if double_bar_finish.get('strong_pair'):
                # Hand the tracker the geometry of the specific jointly verified near bar.
                bar=double_bar_finish['observation']
                finish_raw=dict(finish_raw,finish_confidence=.85,finish_distance_m=bar['x_m'],
                    finish_midpoint_y_m=bar['y_m'],finish_heading_rad=bar['heading_rad'],
                    finish_projection_contract='body_ground_profile_v1')
                vp['strong_finish_pair']=double_bar_finish
            else:
                finish_raw=DoubleBarFinish.merge_raw(finish_raw,double_bar_finish)
            vp['finish_raw']=finish_raw
            vp['finish_camera_stamp']=frame_stamp
            vp['finish_pitch']=pitch
            vp['finish_body_roll']=self.body_roll
            vp['finish_profile']=finish_profile
            vp['finish_profile_stamp']=self.s['scan'][0]
            vp['finish_motion_stamp']=self.rail_guard._motion_stamp
            vp['finish_motion_valid']=bool(self.rail_guard._registration_valid and self.rail_guard._input_valid and self.rail_guard._local is not None and self.rail_guard.hold_reason(frame_stamp) is None)
            # Keep present-paint provenance alongside the rolling fit. A
            # one-sided model cannot certify an unobserved near boundary.
            vp['raw_lane_confidence']=raw.get('lane_confidence',0.)
            vp['lane_live_support']=self.memory.diagnostics.get('live_support')
            vp['lane_paired_extent_m']=self.memory.diagnostics.get('paired_extent_m')
            if self.planner_adapter is None:
                v,w,meta=self.nav.step(self.clock,x,y,yaw,vp,ranges,-math.pi,math.pi/180)
                if meta.get('entrance_acquisition') and (self.dense_view.active is not None or self.dense_view.sweep is not None):
                    # A previously started optional camera peek must not retain
                    # command authority over a now certified judge-gate approach.
                    self.dense_view.active=self.dense_view.pending=self.dense_view.anchor=self.dense_view.reacquire=self.dense_view.sweep=None
                    meta['dense_active_view_cancelled_for_entrance']=True
                if (selection.reason in ('before_exit','reentry_handed_off') and not meta.get('finish_armed')
                        and not meta.get('entrance_acquisition') and self.nav.mode != 'waypoints'):
                    v,w,meta['observed_curve']=self.observed_curve.command(
                        self.clock,(x,y,yaw),raw.get('lane_confidence',0.),vp.get('lane_model'),
                        self.memory.diagnostics.get('live_support') or [],v,w,vp.get('hazards',[]))
                    recovery=meta.get('observed_curve') or {}
                    if not recovery:
                        v,w,meta['outer_rail']=self.outside_turn.command(
                            self.clock,(x,y,yaw),self.memory.last_paint,vp.get('lane_model'),
                            self.memory.diagnostics.get('live_support') or [],raw.get('lane_confidence',0.),
                            v,w,vp.get('hazards',[]))
                    if recovery.get('phase')=='reacquire' and (recovery['track_error_m']>.65 or
                            not self.rail_guard.pivot_clear(ranges,vp['hazards'],frame_stamp)):
                        w=0.
                if self.nav.mode!='waypoints' and not meta.get('finish_armed') and selection.reason in ('before_exit','reentry_handed_off'):
                    v,w,meta['grade_axis']=self.grade_axis.update(self.clock,(x,y,yaw),pitch,self.body_roll,
                        v,w,vp.get('lane_model'),vp.get('hazards',[]))
                self.rail_guard.remember(self.memory.last_paint,(x,y,yaw),frame_stamp,ranges,
                    paint_context=dict(profile=finish_profile,profile_stamp=self.s['scan'][0],
                        pitch=pitch,roll=self.body_roll,grade=meta.get('grade_axis'),wheel=wheel,
                        lane_model=vp.get('lane_model'),support=self.memory.diagnostics.get('live_support') or []))
                camera_pose_for_stripe=self.rail_guard.pose_at(frame_stamp)
                marked_turn=(self.nav.mode in ('lane_in','lane_out') and selection.reason in ('before_exit','reentry_handed_off')
                    and not meta.get('finish_armed') and not meta.get('entrance_acquisition') and not vp.get('stop_cue'))
                turn_geometry=self.turn_continuity.update(frame_stamp,camera_pose_for_stripe,self.memory.last_paint,
                    vp.get('lane_model'),raw.get('lane_confidence',0.),marked=marked_turn)
                meta['marked_turn_geometry']={k:v for k,v in turn_geometry.items() if k not in ('left','right','center','gap_connectors')}
                if (marked_turn and meta.get('observed_curve') is None and meta.get('outer_rail') is None
                        and selection.turn_rate_radps is None and abs(pitch)<.04):
                    v,w,meta['marked_turn_guidance']=self.turn_continuity.guide(turn_geometry,v,w,vp.get('hazards',[]))
                    if meta['marked_turn_guidance']['state']=='supported_turn':
                        self.dense_view.active=self.dense_view.pending=self.dense_view.anchor=self.dense_view.reacquire=self.dense_view.sweep=None
                self.rail_guard.stripe_history.observe(frame_stamp,camera_pose_for_stripe,
                    pitch,self.body_roll,finish_profile is not None)
                if (self.nav.mode in ('lane_in','lane_out') and selection.reason in ('before_exit','reentry_handed_off')
                        and not meta.get('finish_armed') and not meta.get('entrance_acquisition')
                        and abs(pitch)<.04 and not vp.get('stop_cue')
                        and (meta.get('marked_turn_guidance') or {}).get('state')!='supported_turn'):
                    fit=vp.get('lane_model')
                    width=fit[4] if fit is not None else 3.6
                    v,w,meta['offset_arc']=self.rail_turn.command(frame_stamp,self.rail_guard.pose_at(frame_stamp),
                        self.memory.last_paint,width,raw.get('lane_confidence',0.),v,w,vp['hazards'])
                if self.nav.mode != 'waypoints' and selection.reason in ('before_exit','reentry_handed_off','rails_provisional'):
                    v,w,meta['rail_guard']=self.rail_guard.steer((x,y,yaw),frame_stamp,v,w,vp["hazards"],ranges,
                        finish=bool((meta.get('finish_armed') and (meta.get('finish_progress_m',-9)>-1.8 or vp.get('lane_confidence',0)<.58))
                                    or (self.nav.mode=="lane_out" and vp.get('finish_confidence',0)>=.65 and (vp.get('finish_distance_m') or 9)<1.8)
                                    or abs(pitch)>.065),
                        lane_heading=vp.get("lane_heading") if vp.get("lane_confidence",0)>.5 else None,
                        lane_model=vp.get("lane_model") if vp.get("lane_confidence",0)>.58 else None,
                        armed_finish=bool(meta.get('finish_armed')),
                        finish_gate=relative_gate((x,y,yaw),self.nav.finish_status),
                        motion_v=wheel,motion_w=self.imu_yaw_rate,
                        finish_camera_geometry=(pitch,self.body_roll,finish_profile,image.shape[1],
                            dict(image=image,features=image_features,cue=double_bar_finish,
                                 accepted=self.nav.finish_status.get('observation_accepted',False),
                                 profile_stamp=self.s['scan'][0],
                                 eligible=self.nav.mode=='lane_out' and self.nav.goal_index>=4)))
                if selection.speed_cap_mps is not None and v>selection.speed_cap_mps:
                    if selection.reason=="rails_provisional":
                        w*=selection.speed_cap_mps/v
                    v=selection.speed_cap_mps
                if selection.turn_rate_radps is not None and not vp.get('stop_cue'):
                    nearest=min(ranges)
                    if nearest>.64:
                        w=selection.turn_rate_radps
                    else:
                        w=0.
                meta['road_profile']=None if profile is None else {'distance_m':profile.x.tolist(),'relative_height_m':profile.z.tolist(),'scatter_m':profile.roughness}
                look_allowed=(selection.reason in ('before_exit','reentry_handed_off') and self.nav.mode in ('lane_in','lane_out')
                              and not meta.get('finish_armed') and not meta.get('entrance_acquisition')
                      and (meta.get('marked_turn_guidance') or {}).get('state')!='supported_turn'
                              and abs(pitch)<.035 and not vp.get('stop_cue')
                              and not any(-.4<q['x_m']<2.1 and abs(q['y_m'])<1.05 for q in vp.get('hazards',[])))
                v,w,meta['active_look']=self.corner_look.update(self.clock,(x,y,yaw),wheel,raw.get('lane_confidence',0),
                    vp.get('lane_model'),self.memory.diagnostics.get('live_support') or [],v,w,look_allowed and not meta.get('offset_arc') and self.dense_view.sweep is None,
                    lambda:self.rail_guard.pivot_clear(ranges,vp.get('hazards',[]),frame_stamp))
                terminal_support=self.memory.diagnostics.get('live_support') or []
                terminal_ready=(body_supported(vp.get('lane_model')) and len(terminal_support)==2
                                and min(terminal_support)>=1.4)
                terminal_v,terminal_w,terminal_control=self.terminal_look.command(
                    self.clock,(x,y,yaw),wheel,
                    eligible=self.nav.mode=='lane_out' and self.nav.goal_index>=4
                             and not meta.get('finish_armed') and not meta.get('finish_stop') and not vp.get('stop_cue'),
                    pivot_clear=lambda:self.rail_guard.pivot_clear(ranges,vp.get('hazards',[]),frame_stamp),
                    corridor_supported=terminal_ready)
                if terminal_v is not None:v,w=terminal_v,terminal_w
                meta['terminal_inspection']={'observation':terminal_observation,'control':terminal_control}
                terminal_label=('armed_finish_observation' if meta.get('finish_armed') else terminal_observation['state'] if terminal_observation['state']=='start_clipped_end_inspection'
                    else terminal_control['state'] if terminal_control['state'] in
                        ('stationary_terminal_look','inspection_view_obtained','reacquired_after_inspection') else None)
                if terminal_label is not None:
                    terminal_snapshot=self.terminal_snapshots.save(Path(self.writer.name).parent/'terminal-snapshots',
                        image,round(frame_stamp*1e9),terminal_label,self.terminal_look.started,
                        {'scan_stamp_ns':round(self.s['scan'][0]*1e9),'pitch':pitch,'roll':self.body_roll,
                         'onboard_pose':[x,y,yaw],'wheel':wheel,
                         'ground_profile':None if finish_profile is None else
                            {'x_m':finish_profile.x.tolist(),'z_m':finish_profile.z.tolist(),'roughness_m':float(finish_profile.roughness)}})
                    if terminal_snapshot is not None:meta['terminal_inspection']['snapshot']=terminal_snapshot
                dense_available=(look_allowed and self.corner_look.target is None and not meta.get('active_look'))
                dense_motion_pose=self.rail_guard.pose_at(self.rail_guard._motion_stamp)
                dense_motion_wheel=self.rail_guard._motion_speed
                if dense_motion_wheel is None:dense_motion_wheel=wheel
                v,w,meta['dense_active_view']=self.dense_view.command(self.clock,frame_stamp,
                    self.rail_guard.pose_at(frame_stamp),dense_motion_wheel,raw.get('lane_confidence',0.),
                    vp.get('lane_model'),self.memory.diagnostics.get('live_support') or [],
                    self.rail_turn,v,w,dense_available,
                    lambda:self.rail_guard.pivot_clear(ranges,vp.get('hazards',[]),frame_stamp),
                    motion_pose=dense_motion_pose,
                    points=self.memory.last_paint,ranges=ranges,scan_stamp=self.s['scan'][0])
                v,w,meta['directed_handoff']=self.directed_handoff.update(self.clock,
                    tuple(self.rail_guard._local) if self.rail_guard._local is not None else None,v,w,meta,
                    camera_pose=self.rail_guard.pose_at(frame_stamp),model=vp.get('lane_model'),
                    extent=self.memory.diagnostics.get('paired_extent_m'),raw_confidence=raw.get('lane_confidence',0.),
                    wheel=wheel,fresh=max(ages.get('camera',99),ages.get('scan',99),ages.get('wheel',99))<.25,
                    finish_guidance=bool(self.nav._finish_stripe_world is not None or self.nav.finish_status.get('armed')))
                if meta.get('entrance_pivot_request') and v<.04 and abs(w)>.02:
                    meta['entrance_pivot_clear']=self.rail_guard.pivot_clear(ranges,vp.get('hazards',[]),frame_stamp)
                    if not meta['entrance_pivot_clear']:
                        v=w=0.
                meta.update(rail_fit=self.memory._cached_lane.get("lane_model") if self.memory._cached_lane else None,fresh_rail_resets=len(self.memory.reset_events),reentry_memory_lane=vp.get("lane_heading"),reentry_reason=selection.reason,handoff_complete=selection.handoff_complete,
                            raw_lane_confidence=raw.get('lane_confidence'),raw_hazards=raw.get('hazards'))
            else:
                self.rail_guard.remember(self.memory.last_paint,(x,y,yaw),frame_stamp,ranges,
                    paint_context=dict(profile=finish_profile,profile_stamp=scan_stamp,pitch=pitch,
                        roll=self.body_roll,grade=None,wheel=wheel,lane_model=vp.get('lane_model'),
                        support=self.memory.diagnostics.get('live_support') or []))
                self.rail_guard.stripe_history.observe(frame_stamp,self.rail_guard.pose_at(frame_stamp),
                    pitch,self.body_roll,finish_profile is not None)
                _,_,meta=self.nav.step(self.clock,x,y,yaw,vp,ranges,-math.pi,math.pi/180,observe_only=True)
                if not meta.get('finish_stop') and not meta.get('finished'):
                    from benchmark_planners import observation_pose
                    scan_pose=observation_pose((x,y,yaw),self.rail_guard._local,self.rail_guard.pose_at(scan_stamp))
                    paint_pose=observation_pose((x,y,yaw),self.rail_guard._local,self.rail_guard.pose_at(frame_stamp))
                    attitudes=self.motion_ingress.buffer.attitudes_at(scan_stamp,frame_stamp)
                    snapshot=dict(t=self.clock,pose=(x,y,yaw),pitch=pitch,roll=self.body_roll,
                        wheel=wheel,ranges=ranges,perception=vp,paint=self.memory.last_paint,
                        cloud=self.raw_cloud,scan_stamp=scan_stamp,frame_stamp=frame_stamp,
                        mission=self.nav.mission,goal_index=self.nav.goal_index,mode=self.nav.mode,
                        entrance_active=self.nav.entrance_active,extent=self.memory.diagnostics.get('paired_extent_m'),
                        last_lane_heading=self.nav._lane_heading_world,source_receipt_wall=min(self.wall.values()),scan_pose=scan_pose,paint_pose=paint_pose,
                        scan_attitude=attitudes[0] if attitudes is not None else (pitch,self.body_roll))
                    if scan_pose is not None and paint_pose is not None:
                        v,w,planner_meta=self.planner_adapter.command(snapshot)
                    else:
                        v,w,planner_meta=0.,0.,dict(planner_wait='observed_motion_history')
                    meta.update(planner_meta)
                    self.nav._last_v,self.nav._last_w=v,w
            meta['ppo_shadow']=self.shadow.observe(image,pitch,frame_stamp,wheel,self.imu_yaw_rate)
            # Terminal/invalidated zero wins after EVERY motion recovery.
            registration_hold=self.rail_guard.hold_reason(frame_stamp)
            meta['paint_registration']=dict(self.rail_guard.registration,hold_reason=registration_hold)
            meta['mission_assignment']=dict(self.assignment.status)
            meta['mission_derived_order']=self.nav.mission
            meta['mission_progress_events']=list(self.nav.mission_events)
            if meta.get('finish_stop') or meta.get('finished') or registration_hold is not None or self.assignment.status.get('stop'):
                v=w=0.
            meta['paint_retention']=dict(self.rail_guard.paint_retention.diag)
            meta['finish_tracker']=dict(self.nav.finish_status)
            meta['oblique_finish']=oblique_finish
            meta['double_bar_finish']=double_bar_finish
            meta['finish_projection']={'contract':'body_ground_profile_v1','profile_available':finish_profile is not None,
                'profile_stamp':self.s['scan'][0],'camera_stamp':frame_stamp,
                'scatter_m':None if finish_profile is None else finish_profile.roughness}
            if not math.isfinite(v) or not math.isfinite(w): raise ValueError('nonfinite control')
            if self.armed and not self.started and self.armed.is_file() and registration_hold is None:
                self.started=True
                self.candidate_epoch=tick
            state='control' if self.started else 'disarmed'
            meta=dict(meta,raw_gps_xy=raw_xy,est_x=x,est_y=y,yaw=yaw,pitch=pitch,wheel=self.s['wheel'][1],
                      heading_aligned=self.heading.bias is not None,memory=self.memory.diagnostics,lane_confidence=vp.get('lane_confidence'),lane_heading=vp.get('lane_heading'),finish_confidence=vp.get('finish_confidence'),finish_distance=vp.get('finish_distance_m'),vision_ms=1000*(after_vision-tick),memory_ms=1000*(after_memory-after_vision),nav_ms=1000*(time.monotonic()-after_memory))
        if self.clock is not None and 'scan' in self.s:
            scan_stamp,scan_ranges=self.s['scan']
            observation=self.decision_trace.sample(round(scan_stamp*1e9),scan_ranges,self.road)
            if observation is not None:meta['decision_lidar']=observation
        meta['motion_ingress']=self.motion_ingress.buffer.status()
        msg=Twist()
        # ASSUMPTION (existing surrogate contract at 9c07efe): keep the baseline speed and yaw clips for every planner.
        msg.linear.x=float(np.clip(v,0,1.2)) if self.started else 0.
        msg.angular.z=float(np.clip(w,-1.5,1.5)) if self.started else 0.
        self.motion_ingress.buffer.startup.note_command(msg.linear.x,msg.angular.z)
        if self.clock is not None:
            self.directed_handoff.record_published(self.clock,msg.linear.x,msg.angular.z,
                tuple(self.rail_guard._local) if self.rail_guard._local is not None else None)
        self.pub.publish(msg)
        meta["publish_wall"]=time.monotonic()
        if meta.get('cmu_path_sensor_receipt_wall') is not None:
            meta['cmu_sensor_to_command_ms']=1000*(meta['publish_wall']-meta['cmu_path_sensor_receipt_wall'])
        if self.planner_adapter is None:
            meta['planner']='sampling_full'
            meta['planner_total_ms']=meta.get('nav_ms')
        self.writer.write(json.dumps(dict(clock=self.clock,wall=tick,state=state,v=msg.linear.x,w=msg.angular.z,requested_v=float(v),requested_w=float(w),age=ages,sim_age=simages,input_stamps_ns={k:round(v[0]*1e9) for k,v in self.s.items()},compute_ms=1000*(time.monotonic()-tick),diag=meta),default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x))+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mission',type=Path)
    parser.add_argument('telemetry',type=Path)
    parser.add_argument('--start-signal',type=Path)
    args=parser.parse_args()
    rclpy.init()
    with args.telemetry.open('x',buffering=1) as f:
        n=Live(load_pairs(args.mission.read_text()),f,args.start_signal)
        try: rclpy.spin(n)
        except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException): pass
        finally:
            if rclpy.ok(): n.pub.publish(Twist())
            n.motion_ingress.close()
            n.lane_worker.shutdown()
            n.destroy_node()
