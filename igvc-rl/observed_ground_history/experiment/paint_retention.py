"""Grade/ground observability limits for permanent paint, not current safety.

The near/far split is a camera aperture scale, NOT a calibrated error bound:
range where the previously ground-supported model corridor fits the horizontal field of view,
with the camera's lowest ground ray as fallback. No station/map/height input.
"""
import math
from collections import deque
from contextlib import contextmanager
import numpy as np
HEIGHT,DOWN,HFOV,ASPECT=1.100000024,.09340555221,1.3714590218125724,360/640

def near_extent(width,pitch):
 vertical_half=math.atan(math.tan(HFOV/2)*ASPECT)
 bottom=HEIGHT/math.tan(DOWN+max(-.18,min(.18,pitch))+vertical_half)
 aperture=width/(2*math.tan(HFOV/2)) if width is not None else 0.
 return max(bottom,aperture)

def frame(points,pose,stamp,ranges):
 """Exact legacy remember point filtering/occlusion/subsampling, no admission."""
 if not len(points):return None
 points=points[(points[:,0]<5.4)&(points[:,0]>1.)]
 if not len(points):return None
 px,py=points[:,:2].T;ray=np.rint(np.rad2deg(np.arctan2(py,px))+180).astype(int)%360
 obstacle=np.minimum.reduce([ranges[(ray+offset)%360] for offset in (-1,0,1)])
 points=points[np.hypot(px,py)<obstacle+.08]
 if not len(points):return None
 x,y,h=pose;c,s=math.cos(h),math.sin(h);px,py=points[::2,:2].T
 return (x,y,stamp,np.column_stack((x+c*px-s*py,y+s*px+c*py)))

class PaintRetention:
 def __init__(self):
  self.width=None;self.current=None;self.ever_uncertain=False;self.last_stamp=None;self.diag={}
 def observe(self,frames,points,pose,stamp,ranges,context):
  if context is None:return
  if self.last_stamp is not None and stamp<=self.last_stamp:return
  self.last_stamp=stamp
  profile=context.get('profile');pitch=context.get('pitch',0.);roll=context.get('roll',0.);profile_stamp=context.get('profile_stamp');support=context.get('support') or [];model=context.get('lane_model');grade=context.get('grade');wheel=context.get('wheel',0.)
  finite=all(math.isfinite(v) for v in [stamp,pitch,roll,wheel])
  measured=(finite and profile is not None and profile_stamp is not None and math.isfinite(profile_stamp)
   and abs(profile_stamp-stamp)<.18 and abs(pitch)<=.18 and abs(roll)<=.035
   and math.isfinite(profile.roughness) and profile.roughness<=.075
   and len(profile.x)>=6 and hasattr(profile,'z') and np.asarray(profile.z).shape==np.asarray(profile.x).shape
   and np.isfinite(profile.x).all() and np.isfinite(profile.z).all() and np.all(np.diff(profile.x)>=0))
  if measured and model is not None and len(model)==5 and all(math.isfinite(v) for v in model) and 2.<model[4]<5. and len(support)==2 and min(support)>=1.:
   self.width=float(model[4])
  recent_grade=(finite and grade is not None and math.isfinite(grade.get('age_s',float('nan'))) and 0<=grade['age_s']<=2.4 and wheel>.1)
  self.current=frame(points,pose,stamp,ranges)
  limit=near_extent(self.width,pitch) if finite else float('inf');removed=0
  # The latest image remains available for all current collision checks. A
  # monocular return alone cannot establish a persistent location on a slope.
  limit_history = recent_grade or not measured
  if limit_history:
   changed=[]
   for x,y,t,cloud in frames:
    if t!=stamp:changed.append((x,y,t,cloud));continue
    dx,dy=(cloud-np.array(pose[:2])).T;local_x=math.cos(pose[2])*dx+math.sin(pose[2])*dy
    unsupported=np.ones(len(cloud),bool) if not measured else (local_x<profile.x[0])|(local_x>profile.x[-1])
    discard=unsupported if not measured else (local_x>limit)&unsupported;removed+=int(discard.sum());changed.append((x,y,t,cloud[~discard]))
   frames.clear();frames.extend(changed)
  self.ever_uncertain|=bool(limit_history and (not measured or removed))
  if not self.ever_uncertain:self.current=None
  self.diag=dict(state='unsupported_history_withheld' if removed else 'history_unchanged',removed_permanent_points=removed,current_safety_points=0 if self.current is None else len(self.current[3]),measured_ground=bool(measured),recent_grade=bool(recent_grade),near_extent_m=limit,previous_ground_supported_model_width_m=self.width,range_definition='camera_aperture_and_lowest_ground_ray_not_error_bound')
 @contextmanager
 def view(self,guard):
  permanent=guard.frames
  if self.current is None:yield;return
  # Ephemeral current paint reaches all existing armed/unarmed/pivot checks.
  guard.frames=deque([*permanent,self.current])
  try:yield
  finally:guard.frames=permanent
