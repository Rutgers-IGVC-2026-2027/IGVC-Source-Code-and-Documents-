"""Register paint in a wheel/raw-IMU frame; preserve legacy swept safety rules.

Motion is observed independently of camera/control readiness. Camera gaps never
clear/reanchor paint. A genuinely unknown motion interval requires restart;
there is no safe inference about paint in the camera's near-body blind spot.
"""
import math
from collections import deque
from bisect import bisect_left
from rail_guard_legacy import RailGuard as LegacyRailGuard
from finish_corridor import FinishCorridor
from stripe_history import StripeHistory
from registered_gate import RegisteredGate
from paint_retention import PaintRetention
from confirmed_paint import ConfirmedPaint

class RailGuard(LegacyRailGuard):
    def __init__(self):
        super().__init__()
        self.paint_retention=PaintRetention()
        self.confirmed_paint=ConfirmedPaint()
        self._sensor_mode=True
        self._registration_valid=True
        self.finish_corridor=FinishCorridor()
        self.finish_capture=None
        self.stripe_history=StripeHistory()
        self.registered_gate=RegisteredGate()
        self._local=None
        self._motion_stamp=None
        self._motion_yaw=None
        self._motion_speed=None
        self._history=deque(maxlen=400)
        self._last_camera_stamp=None
        self._input_valid=True
        self.registration={'mode':'waiting_motion'}

    def motion(self,stamp,sensor_yaw,wheel_speed,*,wheel_stamp):
        """Call at each raw IMU callback, with latest fresh wheel observation."""
        self._sensor_mode=True
        values=(stamp,sensor_yaw,wheel_speed,wheel_stamp)
        if any(v is None or not math.isfinite(float(v)) for v in values) or abs(wheel_speed)>2.5:
            self._input_valid=False
            self.registration={'mode':'hold','reason':'invalid_motion'}
            return
        stamp=float(stamp);sensor_yaw=float(sensor_yaw);wheel_speed=float(wheel_speed)
        if self._motion_stamp is not None and stamp==self._motion_stamp:
            return  # No time/motion support from duplicate/frozen source stamps.
        if abs(stamp-float(wheel_stamp))>.12:
            self._input_valid=False
            self.registration={'mode':'hold','reason':'stale_wheel'}
            return
        if not self._registration_valid:return
        if self._motion_stamp is None:
            self._local=[0.,0.,sensor_yaw]
        else:
            dt=stamp-self._motion_stamp
            delta=math.atan2(math.sin(sensor_yaw-self._motion_yaw),math.cos(sensor_yaw-self._motion_yaw))
            if dt<0 or dt>.20 or abs(delta)>max(.035,3.*dt):
                self._registration_valid=False
                self.registration={'mode':'hold','reason':'unknown_motion_discontinuity','restart_required':True}
                return
            mid=self._motion_yaw+.5*delta
            distance=.5*(wheel_speed+self._motion_speed)*dt
            self._local[0]+=distance*math.cos(mid)
            self._local[1]+=distance*math.sin(mid)
            self._local[2]=sensor_yaw
        self._motion_stamp=stamp;self._motion_yaw=sensor_yaw;self._motion_speed=wheel_speed
        self._history.append((stamp,*self._local))
        self._input_valid=True
        self.registration={'mode':'wheel_imu','pose':list(self._local),'motion_stamp':stamp}

    def invalidate_ingress(self):
        self._registration_valid=False
        self.registration={'mode':'hold','reason':'unknown_motion_discontinuity','restart_required':True}

    def pose_at(self,stamp):
        if not self._history:return None
        h=list(self._history);times=[p[0] for p in h];i=bisect_left(times,stamp)
        if i<len(h) and abs(h[i][0]-stamp)<1e-7:return tuple(h[i][1:])
        if i==0 or i==len(h):return None
        a,b=h[i-1],h[i];f=(stamp-a[0])/(b[0]-a[0]);delta=math.atan2(math.sin(b[3]-a[3]),math.cos(b[3]-a[3]))
        return (a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2]),a[3]+f*delta)

    def remember(self,points,pose,stamp,ranges,*,sensor_yaw=None,wheel_speed=None,paint_context=None):
        # Compatibility for bounded sparse replays only. Production supplies
        # the independent motion callbacks and uses the original remember ABI.
        if sensor_yaw is not None or wheel_speed is not None:
            self.motion(stamp,sensor_yaw,wheel_speed,wheel_stamp=stamp)
        if not self._sensor_mode:return super().remember(points,pose,stamp,ranges)
        if not self._registration_valid or not self._input_valid:return
        if self._last_camera_stamp is not None and stamp<=self._last_camera_stamp:return
        registered=self.pose_at(stamp)
        if registered is None:return
        self._last_camera_stamp=stamp
        super().remember(points,registered,stamp,ranges)
        self.paint_retention.observe(self.frames,points,registered,stamp,ranges,paint_context)

    def hold_reason(self,stamp):
        if not self._registration_valid:return 'unknown_motion_discontinuity'
        if not self._input_valid:return self.registration.get('reason','invalid_motion')
        if self._local is None:return 'waiting_motion'
        if (self._last_camera_stamp is None or stamp<self._last_camera_stamp-1e-7
            or self._motion_stamp-self._last_camera_stamp>.40 or stamp-self._motion_stamp>.12):
            return 'stale_camera_or_motion'
        return None

    def open_segment_to(self, target, stamp, ranges, hazards, current_paint):
        """Test an observed forward segment through unmarked ground in the body frame."""
        from lane_memory import _HFOV
        import numpy as np
        dx,dy = target
        length = math.hypot(dx,dy)
        if self.hold_reason(stamp) or len(ranges) != 360:
            return False
        if not 0.0 < length <= 4.25 or dx <= 0. or abs(math.atan2(dy,dx)) >= _HFOV/2:
            return None
        local = self.pose_at(stamp)
        if local is None:
            return False
        # Check the whole chassis tube, including between samples.
        ux,uy = dx/length,dy/length
        def intersects(px,py,r):
            proj = np.clip(ux*px + uy*py,0.,length)
            return bool(np.any(np.hypot(px-ux*proj,py-uy*proj) <= r))
        radius = math.hypot(.46,.37)+.055
        if len(current_paint) and intersects(current_paint[:,0],current_paint[:,1],radius):
            return False
        x,y,h = local
        c,s = math.cos(h),math.sin(h)
        for ax,ay,_,cloud in self.frames:
            if (ax-x)**2+(ay-y)**2 > 36 or not len(cloud):
                continue
            wx,wy = cloud[:,0]-x,cloud[:,1]-y
            if intersects(c*wx+s*wy,-s*wx+c*wy,radius):
                return False
        for obj in hazards:
            if intersects(obj['x_m'],obj['y_m'],radius+obj['radius_m']):
                return False
        rays = np.flatnonzero(np.isfinite(ranges) & (ranges>.47) & (ranges<length+radius))
        angle = np.deg2rad(rays)-np.pi
        return not intersects(ranges[rays]*np.cos(angle),ranges[rays]*np.sin(angle),radius)

    def pivot_clear(self,ranges,hazards,stamp):
        policy=getattr(self,'paint_retention',None)
        if policy is None:return self._pivot_clear_ground_memory(ranges,hazards,stamp)
        with policy.view(self):return self._pivot_clear_ground_memory(ranges,hazards,stamp)

    def steer(self,pose,stamp,v,w,hazards,ranges,**kwargs):
        policy=getattr(self,'paint_retention',None)
        if policy is None:return self._steer_ground_memory(pose,stamp,v,w,hazards,ranges,**kwargs)
        with policy.view(self):return self._steer_ground_memory(pose,stamp,v,w,hazards,ranges,**kwargs)

    def _pivot_clear_ground_memory(self,ranges,hazards,stamp):
        if self.hold_reason(stamp) is not None:return False
        from observed_curve import pivot_free
        return pivot_free(tuple(self._local[:2]),ranges,hazards,self.frames)

    def _steer_ground_memory(self,pose,stamp,v,w,hazards,ranges,**kwargs):
        reason=self.hold_reason(stamp)
        if reason is not None:
            self.stripe_history.clear_association()
            self.registered_gate.clear()
            return 0.,0.,dict(self.registration,action='registration_hold',reason=reason)
        pose=tuple(self._local)
        armed=kwargs.pop('armed_finish',False)
        gate=kwargs.pop('finish_gate',None)
        motion_v=kwargs.pop('motion_v',0.)
        motion_w=kwargs.pop('motion_w',0.)
        support=kwargs.pop('finish_camera_geometry',None)
        pixel_payload=support[4] if support and len(support)>4 else None
        source_record=None
        if pixel_payload and pixel_payload.get('eligible'):
            source_record=self.stripe_history.history.get(self._last_camera_stamp)
            if source_record is not None:
                self.confirmed_paint.remember(self._last_camera_stamp,source_record,support[2],
                    pixel_payload['image'],pixel_payload.get('features'),
                    active_stamps=[t for _,_,t,_ in self.frames])
        if not armed:self.confirmed_paint.clear_gate()

        if not armed or gate is None or not support:
            self.stripe_history.clear_association()
            self.registered_gate.clear()
        if armed:
            camera=self._last_camera_stamp
            camera_pose=self.pose_at(camera) if camera is not None else None
            gate=self.registered_gate.resolve(gate,pose,camera,camera_pose)
            frames=self.frames
            adjusted={'removed':0,'matched_frames':0}
            if support:
                pitch,roll,profile,width=support[:4]
                frames,adjusted=self.stripe_history.aligned(self.frames,pose,gate,pitch,roll,profile,width)
            source_masks=None
            pixel_meta=dict(active=False,removed=0,matched_frames=0)
            if pixel_payload and source_record is not None and gate is not None:
                self.confirmed_paint.anchor_view(self._last_camera_stamp,gate,pose,
                    pixel_payload.get('cue') or {},pixel_payload.get('accepted',False),
                    pixel_payload.get('profile_stamp'))
                _,pixel_meta=self.confirmed_paint.refine(frames,gate,source_record[5])
                source_masks=self.confirmed_paint.last_masks
            prior_stamp=self.finish_corridor.last_stamp
            vv,ww,meta=self.finish_corridor.command(self._motion_stamp,pose,v,w,
                hazards,ranges,gate,frames=frames,motion_v=motion_v,motion_w=motion_w,source_masks=source_masks)
            if self.finish_capture is not None:
                self.finish_capture.record(self._motion_stamp,pose,v,w,hazards,ranges,gate,frames,
                                           motion_v,motion_w,(vv,ww,meta),prior_stamp,source_masks=source_masks)
                if self.finish_capture.error:meta['finish_capture_error']=self.finish_capture.error
            meta['source_pixel_association']=pixel_meta
            meta['grade_stripe_association']=adjusted
            meta['registered_gate_disagreement_m']=None if gate is None else gate.get('registered_disagreement_m')
        else:
            vv,ww,meta=super().steer(pose,stamp,v,w,hazards,ranges,**kwargs)
        meta['registration']=dict(self.registration,camera_stamp=self._last_camera_stamp)
        return vv,ww,meta
