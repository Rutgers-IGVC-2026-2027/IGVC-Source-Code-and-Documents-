"""Positive source-pixel identity for paint at an ALREADY confirmed finite gate.
No arming, target changes, expiry renewal, physical-return or hazard removal.
"""
import math,zlib
from collections import OrderedDict
import cv2,numpy as np
H,DOWN,FOV=1.100000024,.09340555221,1.3714590218125724

def wrap(a):return math.atan2(math.sin(a),math.cos(a))
def project(world,record,width,height):
 pose,z,pitch,roll=record[:4];yaw=pose[2];dd=world[:,:2]-pose[:2]
 hx=math.cos(yaw)*dd[:,0]+math.sin(yaw)*dd[:,1];hy=-math.sin(yaw)*dd[:,0]+math.cos(yaw)*dd[:,1];hz=world[:,2]-z
 bx=math.cos(pitch)*hx-math.sin(pitch)*hz;rz=math.sin(pitch)*hx+math.cos(pitch)*hz
 by=math.cos(roll)*hy+math.sin(roll)*rz;bz=-math.sin(roll)*hy+math.cos(roll)*rz-.8
 depth=bx*math.cos(DOWN)-bz*math.sin(DOWN);vertical=-bx*math.sin(DOWN)-bz*math.cos(DOWN);focal=width/(2*math.tan(FOV/2))
 return (width-1)/2-focal*by/depth,(height-1)/2+focal*vertical/depth,depth

def sample(values,u,v):
 return cv2.remap(values,np.asarray(u,np.float32).reshape(-1,1),np.asarray(v,np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel()

def source_uv(cloud,record,profile,width,height):
 pose,_,pitch,_=record[:4];delta=cloud-np.array(pose[:2]);c,s=math.cos(pose[2]),math.sin(pose[2]);x=c*delta[:,0]+s*delta[:,1];y=-s*delta[:,0]+c*delta[:,1]
 if profile is not None and profile.need(pitch):return profile.projection(x,y,width,height,H,DOWN,FOV)
 focal=width/(2*math.tan(FOV/2));down=DOWN+np.clip(pitch,-.18,.18);depth=x*math.cos(down)+H*math.sin(down)
 return (width-1)/2-focal*y/depth,(height-1)/2+focal*(H*math.cos(down)-x*math.sin(down))/depth

class ConfirmedPaint:
 def __init__(self):
  self.sources=OrderedDict();self.key=None;self.anchor=None;self.views={};self.floor=None;self.regions={};self.failed={};self.point_masks={};self.version=0;self.diag={}
 def clear_gate(self):
  self.key=None;self.anchor=None;self.views={};self.floor=None;self.regions={};self.failed={};self.point_masks={};self.version+=1
 def remember(self,stamp,record,profile,image,features=None,active_stamps=None):
  if record is None or image is None:return
  key=round(stamp*1e9)
  if key in self.sources:return
  if not all(math.isfinite(v) for v in [stamp,*record[0],record[1],record[2],record[3]]):return
  top=int(image.shape[0]*.52);b,g,r=cv2.split(image[top:]);bright=cv2.min(cv2.min(b,g),r)
  high=features.hsv[top:,:,2] if features is not None and getattr(features,'image',None) is image else cv2.max(cv2.max(b,g),r)
  chroma=cv2.subtract(high,bright);values=np.zeros(image.shape[:2],np.uint8);values[top:]=np.where((bright>=135)&(chroma<=65),bright,0)
  self.sources[key]=dict(stamp=stamp,record=record,profile=profile,shape=values.shape,values=zlib.compress(values.tobytes(),1))
  active=None if active_stamps is None else {round(t*1e9) for t in active_stamps}|{key}
  for old in list(self.sources):
   if stamp-self.sources[old]['stamp']>20. or (active is not None and old not in active):self.sources.pop(old)
  while len(self.sources)>230:self.sources.popitem(last=False)
 def anchor_view(self,stamp,gate,pose,cue,accepted,profile_stamp):
  key=round(stamp*1e9);source=self.sources.get(key)
  if source is None or not gate or not accepted or not cue.get('qualified') or not cue.get('observation'):return False
  record=source['record'];recpose,z,pitch,roll,measured,epoch=record;identity=(gate.get('confirmation_stamp'),epoch)
  if self.key!=identity:self.clear_gate();self.key=identity
  profile=source['profile'];c=cue['observation']
  if profile is None or profile_stamp is None or abs(profile_stamp-stamp)>=.18 or abs(pitch)>.18 or abs(roll)>.035 or profile.roughness>.075:return False
  width=min(gate['width_m'],c['width_m']);h=c['heading_rad'];l=np.array([-width/2,width/2]);bx=c['x_m']-math.sin(h)*l;by=c['y_m']+math.cos(h)*l
  if min(bx)<profile.x[0] or max(bx)>profile.x[-1]:return False
  bz=profile.z_at(bx)-.30;yr=math.cos(roll)*by-math.sin(roll)*bz;zr=math.sin(roll)*by+math.cos(roll)*bz;hx=math.cos(pitch)*bx+math.sin(pitch)*zr;hz=-math.sin(pitch)*bx+math.cos(pitch)*zr
  world=np.column_stack((recpose[0]+math.cos(recpose[2])*hx-math.sin(recpose[2])*yr,recpose[1]+math.sin(recpose[2])*hx+math.cos(recpose[2])*yr,z+hz))
  gh=pose[2]+gate['heading_rad'];normal=np.array([math.cos(gh),math.sin(gh)]);side=np.array([-normal[1],normal[0]]);gc=np.array(pose[:2])+np.array([[math.cos(pose[2]),-math.sin(pose[2])],[math.sin(pose[2]),math.cos(pose[2])]])@np.array([gate['x_m'],gate['y_m']]);delta=world[:,:2].mean(axis=0)-gc
  tangent=world[1,:2]-world[0,:2];heading=math.atan2(-tangent[0],tangent[1])
  if abs(delta@normal)>.30 or abs(delta@side)>.22 or abs(wrap(heading-gh))>.10:return False
  values=np.frombuffer(zlib.decompress(source['values']),np.uint8).reshape(source['shape']);a=np.linspace(.1,.9,21);points=world[0]+a[:,None]*(world[1]-world[0]);u,v,depth=project(points,record,values.shape[1],values.shape[0]);intensity=sample(values,u,v);good=(intensity>=152)&(depth>1.2)&(depth<9.)
  if good.mean()<.65:return False
  if key not in self.views:
   self.views[key]=dict(stamp=stamp,pose=tuple(recpose));self.floor=max(152.,min(self.floor if self.floor is not None else 255.,float(np.quantile(intensity[good],.1)))-0.)
   self.anchor=world if self.anchor is None else .75*self.anchor+.25*world;self.version+=1
   self.point_masks={k:v for k,v in self.point_masks.items() if v[1].any()}
  return True
 def _region(self,key):
  if self.anchor is None or len(self.views)<2:return None
  views=list(self.views.values())
  if max(v['stamp'] for v in views)-min(v['stamp'] for v in views)<.12 or max(math.dist(a['pose'][:2],b['pose'][:2]) for a in views for b in views)<.22:return None
  source=self.sources[key];record=source['record']
  if source['record'][5]!=self.key[1] or abs(record[2])>.18 or abs(record[3])>.035:return None
  values=np.frombuffer(zlib.decompress(source['values']),np.uint8).reshape(source['shape']);height,width=values.shape;ends=self.anchor;center=ends.mean(axis=0);tangent=ends[1,:2]-ends[0,:2];length=float(np.linalg.norm(tangent));side=tangent/length;normal=np.array([side[1],-side[0]])
  lateral=np.linspace(-length/2+.22,length/2-.22,41);offset=np.linspace(-.15,.15,31);points=center+np.r_[side,0.][None,None,:]*lateral[:,None,None]+np.r_[normal,0.][None,None,:]*offset[None,:,None];u,v,depth=project(points.reshape(-1,3),record,width,height);valid=(u>=0)&(u<width)&(v>=height*.52)&(v<height)&(depth>1.2)&(depth<9.);hit=(sample(values,u,v)>=max(152.,self.floor-12.))&valid;hit=hit.reshape(len(lateral),len(offset));present=hit.any(axis=1);visible=valid.reshape(hit.shape).any(axis=1)
  body_lateral=float((np.array(record[0][:2])-center[:2])@side)
  if present.sum()<8 or present.sum()/max(1,visible.sum())<.65 or lateral[present].min()>body_lateral-.52 or lateral[present].max()<body_lateral+.52:return None
  white_offsets=np.broadcast_to(offset,hit.shape)[hit]
  if np.ptp(np.quantile(white_offsets,[.1,.9]))>.20:return None
  # Restrict labels to actual neutral paint in the projected finite interior.
  corners=[]
  for off,lat in [(-.15,lateral[0]),(-.15,lateral[-1]),(.15,lateral[-1]),(.15,lateral[0])]:corners.append(center+np.r_[side,0.]*lat+np.r_[normal,0.]*off)
  pu,pv,_=project(np.asarray(corners),record,width,height);polygon=np.rint(np.column_stack((pu,pv))).astype(np.int32);region=np.zeros(values.shape,np.uint8);cv2.fillPoly(region,[polygon],255);region&=(values>=135).astype(np.uint8)*255;region=cv2.dilate(region,np.ones((3,3),np.uint8))
  rows={}
  for row in np.flatnonzero(region.any(axis=1)):
   columns=np.flatnonzero(region[row]);splits=np.r_[0,np.flatnonzero(np.diff(columns)>1)+1,len(columns)];rows[int(row)]=[(int(columns[a]),int(columns[b-1])) for a,b in zip(splits[:-1],splits[1:])]
  return dict(rows=rows,body_span_m=float(np.ptp(lateral[present])),visible_samples=int(visible.sum()),paint_samples=int(present.sum()),normal_width_m=float(np.ptp(np.quantile(white_offsets,[.1,.9]))))
 def refine(self,frames,gate,epoch):
  self.last_masks=[np.zeros(len(f[3]),bool) for f in frames]
  if gate is None or self.key is None or self.key!=(gate.get('confirmation_stamp'),epoch):
   if gate is None or (self.key is not None and self.key[1]!=epoch):self.clear_gate()
   return frames,dict(active=False,removed=0,matched_frames=0)
  out=[];removed=0;matched=[];active={round(t*1e9) for _,_,t,_ in frames}
  self.point_masks={k:v for k,v in self.point_masks.items() if k in active}
  for frame_index,(ax,ay,t,cloud) in enumerate(frames):
   key=round(t*1e9);source=self.sources.get(key);mask=np.zeros(len(cloud),bool);prior=self.point_masks.get(key)
   if prior is not None and np.array_equal(prior[0],cloud):mask=prior[1]
   elif source is not None:
    # Exact necessary condition for the final mask below. Avoid decoding old
    # images whose immutable cloud has no possible finite-gate interior point.
    center=self.anchor[:,:2].mean(axis=0) if self.anchor is not None else np.zeros(2)
    tangent=self.anchor[1,:2]-self.anchor[0,:2] if self.anchor is not None else np.array([0.,1.])
    length=np.linalg.norm(tangent);side=tangent/length;normal=np.array([side[1],-side[0]]);delta=cloud-center
    possible=(abs(delta@normal)<.40)&(abs(delta@side)<length/2-.22)
    if not possible.any():
     self.point_masks[key]=(cloud,mask);out.append((ax,ay,t,cloud));continue
    if key not in self.regions and self.failed.get(key)!=self.version:
     region=self._region(key)
     if region is None:self.failed[key]=self.version
     else:self.regions[key]=region
    region=self.regions.get(key)
    if region is not None:
     old=self.point_masks.get(key)
     if old is not None and np.array_equal(old[0],cloud):mask=old[1]
     else:
      height,width=source['shape'];u,v=source_uv(cloud,source['record'],source['profile'],width,height);iu=np.rint(u).astype(int);iv=np.rint(v).astype(int)
      for j,(x,y) in enumerate(zip(iu,iv)):
       if any(lo<=x<=hi for lo,hi in region['rows'].get(int(y),())):mask[j]=True
      # Keep endpoint rails and geometrically unrelated paint occupied.
      center=self.anchor[:,:2].mean(axis=0);side=self.anchor[1,:2]-self.anchor[0,:2];length=np.linalg.norm(side);side/=length;normal=np.array([side[1],-side[0]]);delta=cloud-center;mask&=(abs(delta@normal)<.40)&(abs(delta@side)<length/2-.22)
      self.point_masks[key]=(cloud,mask)
   self.last_masks[frame_index]=mask
   if mask.any():matched.append(t);removed+=int(mask.sum())
   out.append((ax,ay,t,cloud[~mask]))
  self.diag=dict(active=True,removed=removed,matched_frames=len(set(matched)),source_stamps=sorted(set(matched)),anchor_views=len(self.views),brightness_floor=self.floor,source_pixel_identity=True)
  return out,self.diag
