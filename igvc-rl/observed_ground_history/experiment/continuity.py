"""Bounded marked-lane geometry from current paint and wheel/IMU registration.

The caller must provide paint after LiDAR occlusion filtering. This module
never turns inferred paint into observed paint or authorizes an actuator by
itself. It is inactive for GPS waypoints, unlined travel and finish approach.
"""
import math
import numpy as np

from lane_memory import _paths


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def hermite_bridge(p0, p1, h0, h1, *, step=.15, max_gap=2.35):
    """Finite C1 bridge between two *observed* same-rail endpoints.

    Position and tangent match at each endpoint. This does not promise C2
    curvature continuity and cannot create support beyond either endpoint.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = float(np.linalg.norm(p1-p0))
    if not .3 < length <= max_gap or abs(wrap(h1-h0)) > 1.25:
        return np.empty((0, 2))
    t0, t1 = np.array([math.cos(h0), math.sin(h0)]), np.array([math.cos(h1), math.sin(h1)])
    chord = (p1-p0)/length
    if np.dot(t0, chord) < .2 or np.dot(t1, chord) < .2:
        return np.empty((0, 2))
    u = np.linspace(0., 1., max(3, math.ceil(length/step)+1))[1:-1, None]
    bridge = ((2*u**3-3*u**2+1)*p0 + (u**3-2*u**2+u)*length*t0
              + (-2*u**3+3*u**2)*p1 + (u**3-u**2)*length*t1)
    # A connector that swings far outside its measured endpoints is unsafe.
    if np.max(np.linalg.norm(bridge-(p0+u*(p1-p0)),axis=1)) > .35*length:
        return np.empty((0, 2))
    return bridge


def _body_to_world(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = points[:,0], points[:,1]
    return np.column_stack((pose[0]+c*x-s*y,pose[1]+s*x+c*y))


def _world_to_body(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = points[:,0]-pose[0],points[:,1]-pose[1]
    return np.column_stack((c*x+s*y,-s*x+c*y))


def _angles(points):
    return .5*np.arctan2(points[:,3],points[:,2])


def fit_one_rail(points):
    """RANSAC circle from current paint positions and oriented local tangents.

    Returns a *rail* circle in the body frame. Distinct current camera frames
    must agree before a controller may use it as a lane centerline prior.
    """
    points=np.asarray(points,float).reshape(-1,4)
    points=points[(points[:,0]>.7)&(points[:,0]<5.6)]
    if len(points)<18:return None
    p=points[np.argsort(points[:,0])]
    angle=_angles(p)
    tangent=np.column_stack((np.cos(angle),np.sin(angle)))
    normal=np.column_stack((-tangent[:,1],tangent[:,0]))
    ids=np.unique(np.linspace(0,len(p)-1,min(20,len(p)),dtype=int))
    # Candidate pairs, their normal intersections and all paint residuals are
    # evaluated as arrays. This keeps the original pair order and thresholds.
    ii,jj=np.triu_indices(len(ids),1)
    i,j=ids[ii],ids[jj]
    chord=p[j,:2]-p[i,:2]
    keep=np.linalg.norm(chord,axis=1)>=.8
    if not np.any(keep):return None
    i,j,chord=i[keep],j[keep],chord[keep]
    matrix=np.stack((normal[i],-normal[j]),axis=-1)
    keep=np.abs(np.linalg.det(matrix))>=.09
    if not np.any(keep):return None
    i,j,chord,matrix=i[keep],j[keep],chord[keep],matrix[keep]
    radii=np.linalg.solve(matrix,chord[...,None])[...,0]
    ri,rj=radii[:,0],radii[:,1]
    keep=(np.abs(ri)>1.2)&(np.abs(ri)<8.2)&(np.abs(ri-rj)<=.65)
    if not np.any(keep):return None
    i,ri=i[keep],ri[keep]
    center=p[i,:2]+ri[:,None]*normal[i]
    radius=np.abs(ri)
    delta=p[None,:,:2]-center[:,None,:]
    radial=np.linalg.norm(delta,axis=2)
    residual=np.abs(radial-radius[:,None])
    polar=np.arctan2(delta[:,:,1],delta[:,:,0])
    predicted=polar+np.copysign(math.pi/2,ri)[:,None]
    agreement=p[None,:,2]*np.cos(2*predicted)+p[None,:,3]*np.sin(2*predicted)
    good=(residual<.18)&(agreement>.65)
    count=np.sum(good,axis=1)
    if not np.any(count>=16):return None
    xmin=np.min(np.where(good,p[None,:,0],np.inf),axis=1)
    xmax=np.max(np.where(good,p[None,:,0],-np.inf),axis=1)
    # Every accepted segment is shorter than pi. Relative unwrap reproduces
    # np.unwrap(polar[good]) without iterating over candidate circles.
    first=np.argmax(good,axis=1)
    relative=polar-polar[np.arange(len(polar)),first][:,None]
    unwrapped=np.arctan2(np.sin(relative),np.cos(relative))
    amin=np.min(np.where(good,unwrapped,np.inf),axis=1)
    amax=np.max(np.where(good,unwrapped,-np.inf),axis=1)
    eligible=(count>=16)&(xmax-xmin>=1.)&(amax-amin>=.16)
    if not np.any(eligible):return None
    # np.percentile(...,80) with its default linear interpolation, computed
    # over each row's true inlier set. Inf padding is never selected.
    ordered=np.sort(np.where(good,residual,np.inf),axis=1)
    rank=.8*(count-1);lo=np.floor(rank).astype(int);hi=np.ceil(rank).astype(int)
    rows=np.arange(len(count));frac=rank-lo
    p80=ordered[rows,lo]*(1-frac)+ordered[rows,hi]*frac
    winner=np.flatnonzero(eligible&(count==np.max(count[eligible])))
    best=int(winner[np.argmin(p80[winner])])
    center,radius,sign,good=center[best],radius[best],int(math.copysign(1,ri[best])),good[best]
    return dict(center_body=center.tolist(),rail_radius_m=float(radius),sign=sign,
                inliers=int(good.sum()),span_m=float(np.ptp(p[good,0])),
                residual_p80_m=float(np.percentile(np.abs(np.linalg.norm(p[good,:2]-center,axis=1)-radius),80)))


def _match_model(points, model):
    """Classify current pixels only against a strong *paired* lane model."""
    stations=np.arange(.55,6.31,.12,dtype=np.float32)
    x,y,nx,ny=_paths(np.asarray([model],np.float32),stations)
    center=np.column_stack((x[0],y[0]));normal=np.column_stack((nx[0],ny[0]))
    sides=[];distances=[];indices=[]
    for side in (1.,-1.):
        edge=center+side*.5*model[4]*normal
        delta=points[:,None,:2]-edge[None,:,:]
        squared=np.sum(delta*delta,axis=2)
        indices.append(np.argmin(squared,axis=1))
        distances.append(np.sqrt(np.min(squared,axis=1)))
    distances=np.column_stack(distances)
    nearest=np.argmin(distances,axis=1)
    for i in range(2):
        theta=model[0]+model[2]*np.maximum(stations[indices[i]]-model[3],0.)
        tangent=points[:,2]*np.cos(2*theta)+points[:,3]*np.sin(2*theta)
        mask=(nearest==i)&(distances[:,i]<.28)&(tangent>.55)&(points[:,0]>.55)&(points[:,0]<6.3)
        sides.append(points[mask])
    return sides


def _match_registered_arc(points, pose, arc, width):
    """Associate only pixels tangent to an already measured one-rail circle."""
    if len(points)==0:return np.empty((0,4)),np.empty((0,4))
    ax,ay,r,sign=arc[:4]
    world=_body_to_world(points,pose)
    theta=np.arctan2(world[:,1]-ay,world[:,0]-ax)
    radius=np.hypot(world[:,0]-ax,world[:,1]-ay)
    predicted=theta+sign*math.pi/2-pose[2]
    alignment=points[:,2]*np.cos(2*predicted)+points[:,3]*np.sin(2*predicted)
    quality=(alignment>.55)&(points[:,0]>.55)&(points[:,0]<5.6)
    outputs=[]
    for side in (1.,-1.):
        expected=r-sign*side*width/2
        outputs.append(points[quality&(np.abs(radius-expected)<.28)])
    return outputs


def _side_path(points, pose, side, width):
    """Measured rail samples and center offset along local tangent normals."""
    if len(points)<7:return None
    p=points[np.argsort(points[:,0])]
    # Median in spatial cells suppresses repeated pixels on one stripe.
    cells=np.floor(p[:,0]/.18).astype(int)
    rows=[]
    for cell in np.unique(cells):
        q=p[cells==cell]
        if len(q)<2:continue
        x,y=np.median(q[:,:2],axis=0)
        z=np.median(q[:,2:4],axis=0)
        h=.5*math.atan2(z[1],z[0])
        if math.cos(h)<0:h=wrap(h+math.pi)
        rows.append((x,y,h))
    if len(rows)<3 or rows[-1][0]-rows[0][0]<.65:return None
    rows=np.asarray(rows)
    observed=rows[:,:2]
    fill=[];fill_center=[]
    for a,b in zip(rows,rows[1:]):
        if .32 < b[0]-a[0] <= 2.35:
            gap=hermite_bridge(a[:2],b[:2],a[2],b[2])
            if len(gap):
                fill.extend(gap)
                full=np.vstack((a[:2],gap,b[:2]))
                delta=np.gradient(full,axis=0)[1:-1]
                tangent_gap=delta/np.linalg.norm(delta,axis=1)[:,None]
                normal_gap=np.column_stack((-tangent_gap[:,1],tangent_gap[:,0]))
                fill_center.extend(gap-side*.5*width*normal_gap)
    # The connector is tagged separately and cannot extend usable range.
    tangent=np.column_stack((np.cos(rows[:,2]),np.sin(rows[:,2])))
    normal=np.column_stack((-tangent[:,1],tangent[:,0]))
    measured_center=observed-side*.5*width*normal
    center=np.vstack((measured_center,np.asarray(fill_center).reshape(-1,2)))
    inferred=observed-side*width*normal
    return dict(observed_rail=observed, gap_connector=np.asarray(fill).reshape(-1,2),
                inferred_other=inferred, center=center,
                world_rail=_body_to_world(observed,pose),
                extent_m=float(np.max(measured_center[:,0])),heading_rad=float(np.median(rows[:,2])),
                observed_angle=rows[:,2]+pose[2],measured_center=measured_center)


class MarkedTurnContinuity:
    def __init__(self):
        self.last=None
        self.width=None
        self.width_source=None
        self.last_stamp=None
        self.pending_circle=None
        self.arc=None
        self.arc_last_support=None
        self.last_result=None

    def _bootstrap_arc(self,stamp,pose,points,model):
        """Two distinct current camera views of the same finite rail fragment."""
        fit=fit_one_rail(points)
        if fit is None:
            self.pending_circle=None
            return
        center=_body_to_world(np.asarray([fit['center_body']]),pose)[0]
        candidate=(stamp,center,fit['rail_radius_m'],fit['sign'])
        old=self.pending_circle
        if old is not None and stamp-old[0]<.055:
            # Several controller ticks can reuse one camera image. Wait for
            # an independent source timestamp rather than counting ticks.
            return
        agrees=(old is not None and .055<=stamp-old[0]<=.45
                and old[3]==candidate[3]
                and np.linalg.norm(old[1]-center)<.42
                and abs(old[2]-candidate[2])<.42)
        self.pending_circle=candidate
        if not agrees:return
        if self.width is None:
            self.width=float(model[4]) if model is not None and 2.8<=model[4]<=4.4 else 3.6
            self.width_source='single_fit_uncertain' if model is not None else 'nominal_uncertain'
        body_radius=math.hypot(*fit['center_body']);rail_radius=fit['rail_radius_m']
        if body_radius<rail_radius-.45:lane_radius=rail_radius-self.width/2
        elif body_radius>rail_radius+.45:lane_radius=rail_radius+self.width/2
        else:return
        if not 1.35<lane_radius<8.:return
        new_arc=(float(center[0]),float(center[1]),float(lane_radius),fit['sign'])
        if self.arc is None or (self.arc[3]==new_arc[3]
                and math.dist(self.arc[:2],new_arc[:2])<.65
                and abs(self.arc[2]-new_arc[2])<.70):
            self.arc=new_arc;self.arc_last_support=stamp

    def update(self,stamp,pose,points,model,raw_confidence,*,marked=True,registered_arc=None):
        """Return observed/inferred rails and a bounded center path in body m.

        `pose` is the wheel/IMU pose at the camera stamp, `points` are current
        filtered x,y,cos(2theta),sin(2theta) paint samples. Current and carried
        evidence remain visibly distinct in the result.
        """
        empty=dict(t=stamp,left=[],right=[],center=[],left_source='none',
                   right_source='none',confidence=0.,usable_extent_m=0.,
                   turn_supported=bool(self.last and self.last.get('turn_supported')))
        if not marked:
            self.last=self.width=self.width_source=self.last_stamp=None
            self.pending_circle=self.arc=self.arc_last_support=None
            self.last_result=None
            empty['turn_supported']=False
            return empty
        if self.last_stamp is not None and stamp==self.last_stamp:
            return self.last_result if self.last_result is not None else empty
        if (pose is None or not all(math.isfinite(float(v)) for v in (stamp,*pose))
                or self.last_stamp is not None and stamp<self.last_stamp):
            return empty
        self.last_stamp=stamp
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=4 or not np.isfinite(points).all():
            return empty
        if registered_arc is None:
            self._bootstrap_arc(stamp,pose,points,model)
        arc=registered_arc if registered_arc is not None else self.arc
        if arc is not None and self.arc_last_support is not None and stamp-self.arc_last_support>1.0:
            arc=None;self.arc=None
        left=right=np.empty((0,4))
        if model is not None and raw_confidence>=.58 and 2.8<=model[4]<=4.4:
            left,right=_match_model(points,model)
            if len(left)>=7 and len(right)>=7:
                # Paired support must overlap in the current camera; separated
                # neighboring fragments are not a width observation.
                overlap=min(left[:,0].max(),right[:,0].max())-max(left[:,0].min(),right[:,0].min())
                if overlap>=.5:
                    self.width=float(model[4]);self.width_source='current_pair'
        elif arc is not None:
            if self.width is None and model is not None and 2.8<=model[4]<=4.4:
                self.width=float(model[4]);self.width_source='single_fit_uncertain'
            if self.width is not None:
                left,right=_match_registered_arc(points,pose,arc,self.width)
                if len(left)>=7 or len(right)>=7:self.arc_last_support=stamp
        elif self.last is not None and self.width is not None and stamp-self.last['stamp']<=.8:
            # Associate only to already registered measured rails. Other
            # nearby paint belongs to an unknown branch until corroborated.
            current=_body_to_world(points,pose)
            assigned=[]
            for name in ('left','right'):
                old=self.last[name]
                if old is None or not len(old):
                    assigned.append(np.empty((0,4)));continue
                squared=np.sum((current[:,None,:]-old[None,:,:])**2,axis=2) if len(points) else np.empty((0,len(old)))
                nearest=np.argmin(squared,axis=1) if len(points) else np.array([],int)
                gap=np.sqrt(squared[np.arange(len(points)),nearest]) if len(points) else np.array([])
                old_angle=self.last[name+'_angle'][nearest] if len(points) else np.array([])
                new_angle=_angles(points)+pose[2]
                agreement=np.cos(2*(new_angle-old_angle))
                assigned.append(points[(gap<.38)&(agreement>.55)&(points[:,0]>.55)&(points[:,0]<6.3)])
            left,right=assigned
        width=self.width
        candidates={}
        if width is not None:
            for side,name,q in ((1,'left',left),(-1,'right',right)):
                candidates[name]=_side_path(q,pose,side,width)
        good={name:value for name,value in candidates.items() if value is not None}
        if good:
            centers=np.vstack([value['center'] for value in good.values()])
            centers=centers[np.argsort(centers[:,0])]
            # Distinct current sides are observed; an offset mate remains
            # inferred even when it is drawn for a local center estimate.
            actual={name:good[name]['observed_rail'].tolist() if name in good else [] for name in ('left','right')}
            inferred_width=self.width_source!='current_pair'
            confidence=(.8 if len(good)==2 else .34 if inferred_width else .48)
            turn_supported=(arc is not None or model is not None and raw_confidence>=.58
                            and abs(model[2])>=.13 and len(good)==2)
            result=dict(t=stamp,left=actual['left'] or (good['right']['inferred_other'].tolist() if 'right' in good else []),
                right=actual['right'] or (good['left']['inferred_other'].tolist() if 'left' in good else []),
                center=centers.tolist(),left_source='observed' if actual['left'] else 'inferred_single',
                right_source='observed' if actual['right'] else 'inferred_single',
                gap_connectors={name:good[name]['gap_connector'].tolist() for name in good},
                width_source=self.width_source,confidence=confidence,
                observed_arc=None if arc is None else list(arc),
                turn_supported=turn_supported,
                usable_extent_m=min(1.6 if inferred_width else 3.0,
                    max(.0,min(v['extent_m'] for v in good.values())-.46)))
            self.last=dict(stamp=stamp,pose=tuple(pose),left=good.get('left',{}).get('world_rail'),
                           right=good.get('right',{}).get('world_rail'),
                           left_angle=None if 'left' not in good else good['left']['observed_angle'],
                           right_angle=None if 'right' not in good else good['right']['observed_angle'],
                           rendered_left=_body_to_world(np.asarray(result['left']),pose),
                           rendered_right=_body_to_world(np.asarray(result['right']),pose),
                           left_source=result['left_source'],right_source=result['right_source'],
                           confidence=confidence,extent=result['usable_extent_m'],
                           turn_supported=turn_supported,
                           center=_body_to_world(centers,pose))
            self.last_result=result
            return result
        # Brief carry only through wheel/IMU motion, and only to the last
        # actually measured extent. No new paint or opposite boundary appears.
        if self.last is None or stamp-self.last['stamp']>.7 or math.dist(pose[:2],self.last['pose'][:2])>.45:
            self.last_result=empty
            return empty
        age=stamp-self.last['stamp'];travel=math.dist(pose[:2],self.last['pose'][:2])
        decay=max(0.,1.-age/.7)*max(0.,1.-travel/.45)
        center=_world_to_body(self.last['center'],pose)
        center=center[(center[:,0]>.15)&(center[:,0]<3.5)]
        if not len(center):
            self.last_result=empty
            return empty
        result=dict(empty,
            left=_world_to_body(self.last['rendered_left'],pose).tolist(),
            right=_world_to_body(self.last['rendered_right'],pose).tolist(),
            center=center.tolist(),confidence=min(.20,self.last['confidence']*decay),
            usable_extent_m=max(0.,min(self.last['extent'],float(center[:,0].max())-.46))*decay,
            left_source='carried_'+self.last['left_source'],
            right_source='carried_'+self.last['right_source'],width_source=self.width_source)
        self.last_result=result
        return result

    @staticmethod
    def guide(result,v,w,hazards=()):
        """Suggest local turn pursuit; the caller must run the real paint/LiDAR guard.

        An unsupported result is a brake request after an earlier tracked turn,
        never permission to extend the circle or cross a hidden rail.
        """
        if not result.get('turn_supported',False):
            return v,w,dict(state='not_a_turn')
        points=np.asarray(result.get('center',[]),float).reshape(-1,2)
        extent=float(result.get('usable_extent_m',0.))
        confidence=float(result.get('confidence',0.))
        if len(points)<3 or confidence<.28 or extent<.85:
            return v,w,dict(state='unsupported',confidence=confidence,usable_extent_m=extent)
        if v<.15:
            return v,w,dict(state='other_stationary_control_priority')
        if any(-.4<q['x_m']<2.2 and abs(q['y_m'])<1.18 for q in hazards):
            return v,w,dict(state='hazard_has_priority')
        near=points[(points[:,0]>.45)&(points[:,0]<min(2.3,extent+.46))]
        if len(near)<3:
            return v,w,dict(state='unsupported',confidence=confidence,usable_extent_m=extent)
        near=near[np.argsort(near[:,0])]
        target_x=min(1.4,extent)
        idx=int(np.argmin(abs(near[:,0]-target_x)))
        target=near[idx]
        a,b=near[max(0,idx-1)],near[min(len(near)-1,idx+1)]
        heading=math.atan2(b[1]-a[1],b[0]-a[0])
        if abs(heading)>1.15:return v,w,dict(state='uncertain_tangent')
        speed=min(v,.42 if result.get('width_source')!='current_pair' else .56,
                  max(.12,math.sqrt(max(0.,1.2*(extent-.48)))))
        curvature=2*target[1]/max(.40,float(target@target))
        turn=float(np.clip(speed*1.2*curvature+.45*heading,-.85,.85))
        return speed,turn,dict(state='supported_turn',target=target.tolist(),
            heading_rad=heading,curvature=curvature,confidence=confidence,
            usable_extent_m=extent,width_source=result.get('width_source'))
