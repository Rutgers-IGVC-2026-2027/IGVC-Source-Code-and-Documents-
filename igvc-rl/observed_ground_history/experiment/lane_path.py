"""Candidate paths in the locally observed lane, checked with the robot footprint."""
import math
import numpy as np
from lane_memory import _paths

STATIONS = np.linspace(0,5.25,36)
def propose(model,objects,prior_offset):
    values=np.array(model,dtype=float)
    if values.shape!=(5,) or not np.isfinite(values).all(): return None
    h,d,k,onset,width=values
    if abs(h)>.92 or abs(d)>1.45:return None
    cx,cy,nx,ny=(a[0] for a in _paths(values[None,:],STATIONS))
    half=width/2
    # Lateral offsets from the perceived center. Interpolate smoothly from the
    # current body center and align the body tangent as it enters the curve.
    offsets=np.linspace(-max(.30,half-.54),max(.30,half-.54),23)
    lengths=np.array([1.7,2.6,3.6])
    lateral,blend_len=np.meshgrid(offsets,lengths)
    lateral=lateral.ravel()[:,None];blend_len=blend_len.ravel()[:,None]
    u=np.clip(STATIONS/blend_len,0,1)
    smooth=u*u*(3-2*u)
    yrel=-d+(lateral+d)*smooth - np.tan(h)*STATIONS*(1-u)**2
    px=cx[None,:]+nx[None,:]*yrel
    py=cy[None,:]+ny[None,:]*yrel
    tang=np.unwrap(np.arctan2(np.gradient(py,axis=1),np.gradient(px,axis=1)),axis=1)
    heading=np.arctan2(-nx,ny)
    dev=tang-heading[None,:]
    width_used=.46*np.abs(np.sin(dev))+.37*np.abs(np.cos(dev))
    lane_gap=half-.055-width_used-np.abs(yrel)
    hits=np.zeros(px.shape,dtype=bool)
    obstacle_gap=np.full(px.shape,4.)
    cs,ss=np.cos(tang),np.sin(tang)
    for obs in objects:
        x,y,r=obs.get('x_m',99),obs.get('y_m',99),obs.get('radius_m',.29)
        if x<-.8 or x>7 or abs(y)>5.5:continue
        dx=x-px;dy=y-py
        gap=np.hypot(np.maximum(np.abs(dx*cs+dy*ss)-.46,0),
                     np.maximum(np.abs(-dx*ss+dy*cs)-.37,0))-r
        obstacle_gap=np.minimum(obstacle_gap,gap)
    gap=np.minimum(lane_gap,obstacle_gap)
    # Every rollout begins at the same chassis pose. A one-sided fit can put
    # its *inferred* near rail through that common origin even though a short
    # inward rollout gains space. Report this distinct from a real obstacle
    # at the origin; the caller has observed-side provenance and can defer to
    # its registered paint guard when the near rail was not seen.
    near_origin=STATIONS<=.45+1e-6
    origin_lane_veto_recoverable=bool(
        np.all(lane_gap[:,0]<.08)
        and np.all(obstacle_gap[:,0]>.12)
        and np.any((lane_gap[:,near_origin][:,-1]>.12)
                   & np.all(np.diff(lane_gap[:,near_origin],axis=1)>-.03,axis=1)
                   & np.all(obstacle_gap[:,near_origin]>.12,axis=1)))
    # Prioritize collision-free stopping distance then margin and mid-lane travel.
    danger=gap<.08
    free_until=np.where(danger.any(axis=1),STATIONS[np.argmax(danger,axis=1)],6.)
    margin=np.min(gap[:,1:],axis=1)
    curvature=np.diff(tang,axis=1)/np.maximum(.07,np.hypot(np.diff(px,axis=1),np.diff(py,axis=1)))
    severity=np.percentile(np.abs(curvature),95,axis=1)
    end_offset=lateral[:,0]
    score=2*np.minimum(margin,.42)-.30*np.abs(end_offset)-.23*np.abs(end_offset-prior_offset)-.13*severity
    score-=np.maximum(0,4.15-free_until)*5+np.maximum(0,1.65-free_until)*8
    chosen=int(np.argmax(score))
    look=9
    tx,ty=float(px[chosen,look]),float(py[chosen,look])
    pp=2*ty/max(.3,tx*tx+ty*ty)
    return dict(k=float(np.clip(pp,-1.45,1.45)),offset=float(end_offset[chosen]),
                clearance=float(margin[chosen]),free=float(free_until[chosen]),tx=tx,ty=ty,
                origin_lane_veto_recoverable=origin_lane_veto_recoverable)
