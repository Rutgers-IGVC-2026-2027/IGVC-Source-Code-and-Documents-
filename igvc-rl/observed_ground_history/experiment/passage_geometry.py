"""Evaluator-only planar passage search. All distances are model metres."""
from functools import lru_cache
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

# HARD LIMIT (competition; 2027 AutoNav II.2, https://www.gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf): keep 5 ft of passage.
PASSAGE = 1.524


@lru_cache(maxsize=1)
def footprint_boxes():
    """Project every pilot collision into the body plane. Fail on unknown geometry."""
    model = ET.parse(Path(__file__).with_name('robot.pilot.sdf')).find('model')
    boxes = []
    for link in model.findall('link'):
        link_pose = np.fromstring(link.findtext('pose','0 0 0 0 0 0'), sep=' ')
        if np.any(link_pose[3:]):
            raise ValueError('unhandled rotated pilot link')
        for collision in link.findall('collision'):
            pose = np.fromstring(collision.findtext('pose','0 0 0 0 0 0'), sep=' ')
            geometry = collision.find('geometry')
            if geometry.find('box') is not None and not np.any(pose[3:]):
                length,width,_ = map(float,geometry.findtext('box/size').split())
            elif geometry.find('cylinder') is not None and np.allclose(pose[3:], [math.pi/2,0,0]):
                length = 2*float(geometry.findtext('cylinder/radius'))
                width = float(geometry.findtext('cylinder/length'))
            else:
                raise ValueError('unhandled pilot collision projection: '+collision.get('name'))
            x,y = link_pose[:2]+pose[:2]
            boxes.append((collision.get('name'), x,y,length,width))
    if not boxes:
        raise ValueError('empty pilot footprint')
    return boxes


def _rail_lines(t, left, right):
    """Clip the nominal rails at the NML openings. Include ramp borders and seam."""
    station = np.array(t['centerline'])[:,0]
    start,end = t['unlined_station_interval_m']
    lines = []
    for rail in (left,right):
        at = lambda s: [np.interp(s,station,col) for col in rail.T]
        lines.extend([np.vstack((rail[station<start],at(start))),
                      np.vstack((at(end),rail[station>end])),rail[[-1,0]]])
        if t['field'].get('finish_marking')=='side_tabs':
            tip = rail[-1]
            inward = np.array(t['centerline'][-1][1:])-tip
            lines.append(np.array([tip, tip+.23*inward/np.linalg.norm(inward)]))
    if t['ramp'].get('waypoint_side'):
        from diagram_field import ramp_corners
        corners = ramp_corners(dict(t['ramp'],width_m=t['ramp']['border_width_m']))
        lines.extend([corners[:2],corners[2:]])
    # Treat dash openings as closed for the longitudinal driving witness.
    return lines


def _sample_lines(lines, step):
    clouds = []
    for line in lines:
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        u = np.linspace(0,s[-1],int(np.ceil(s[-1]/step))+1)
        clouds.append(np.column_stack([np.interp(u,s,col) for col in line.T]))
    return np.vstack(clouds)


class Clearance:
    def __init__(self, t, lines, step):
        self.paint = _sample_lines(lines,step)
        # ASSUMPTION (course.paint_visual): bound rounding, tape end overlap and sample error.
        self.paint_margin = t['tape_width_m']/2+.013+step/2
        self.hazards = np.array([[h['x_m'],h['y_m']] for h in t['hazards']]).reshape(-1,2)
        self.radii = np.array([h['radius_m'] for h in t['hazards']])
        try:
            from scipy.spatial import cKDTree
            self.index = cKDTree(self.paint)
        except ImportError:
            self.index = None

    def center(self, points):
        flat = points.reshape(-1,2)
        if self.index is None:
            # ASSUMPTION (NumPy-only runtime): batch nearest-point queries to bound scratch storage.
            rail = np.concatenate([np.sqrt(((part[:,None]-self.paint)**2).sum(axis=2).min(axis=1))
                                   for part in np.array_split(flat, max(1,math.ceil(len(flat)/48)))])
        else:
            rail = self.index.query(flat)[0]
        result = rail-self.paint_margin
        if self.radii.size:
            for start in range(0,len(flat),512):
                part = flat[start:start+512]
                hazard = np.linalg.norm(part[:,None]-self.hazards,axis=2)-self.radii
                result[start:start+len(part)] = np.minimum(result[start:start+len(part)],hazard.min(axis=1))
        return result.reshape(points.shape[:-1])

    def sweep(self,path):
        """Translate each posed collision along each chord. Cover pivot turns at knots."""
        delta = np.diff(path,axis=0)
        length = np.linalg.norm(delta,axis=1)
        tangent = delta/length[:,None]
        normal = tangent[:,::-1]*[-1,1]
        mid = (path[1:]+path[:-1])/2
        boxes = footprint_boxes()
        reach = max(math.hypot(abs(x)+l/2,abs(y)+w/2) for _,x,y,l,w in boxes)
        # At each knot the circumdisc contains every intermediate pivot orientation.
        pivot = self.center(path)-reach
        # A center witness already bounds the distance to every translated part.
        # Evaluate tighter rectangular sweeps against all hazards and nearby rail samples.
        if self.index is not None:
            # Points beyond this query radius cannot improve the nearest paint clearance.
            nearest = self.index.query(mid)[0]
            neighbors = self.index.query_ball_point(mid,nearest+2*(reach+length/2)+self.paint_margin)
        per_chord = np.full(len(mid),np.inf)
        for i,(origin,u,v) in enumerate(zip(mid,tangent,normal)):
            paint = self.paint[neighbors[i]] if self.index is not None else self.paint
            points = np.vstack((self.hazards,paint))-origin
            longitudinal,lateral = points@u,points@v
            margins = np.r_[self.radii,np.full(len(paint),self.paint_margin)]
            for _,x,y,l,w in boxes:
                dx = np.maximum(abs(longitudinal-x)-(l+length[i])/2,0)
                dy = np.maximum(abs(lateral-y)-w/2,0)
                per_chord[i] = min(per_chord[i],float((np.hypot(dx,dy)-margins).min()))
        return float(min(pivot.min(),per_chord.min())), float(per_chord.min())


def _lattice(t, clearance):
    p = np.array(t['centerline'])
    start,end = t['unlined_station_interval_m']
    targets = t['targets']
    # ASSUMPTION (finite search): refine station spacing per fixture; keep a 0.10 m lateral grid.
    step = t['field'].get('passage_search_station_step_m', .30)
    if not math.isfinite(step) or step <= 0:
        raise ValueError('positive finite passage search spacing required')
    knots = np.unique(np.r_[np.linspace(0,p[-1,0],math.ceil(p[-1,0]/step)+1),
                            start,end,[g['station_m'] for g in targets]])
    offsets = .10*np.arange(-math.ceil(max(np.array(t['lane_width_profile_m'])[:,1])/2/.10),
                              math.ceil(max(np.array(t['lane_width_profile_m'])[:,1])/2/.10)+1)
    xy = np.column_stack([np.interp(knots,p[:,0],col) for col in p[:,1:].T])
    tangent = np.gradient(xy,knots,axis=0)
    normals = tangent[:,::-1]*[-1,1]/np.linalg.norm(tangent,axis=1)[:,None]
    nodes = xy[:,None]+normals[:,None]*offsets[None,:,None]
    gaps = clearance.center(nodes)
    valid = gaps>=PASSAGE/2
    for goal in targets:
        i = np.searchsorted(knots,goal['station_m'])
        valid[i] &= np.linalg.norm(nodes[i]-[goal['x_m'],goal['y_m']],axis=1)<=goal['radius_m']
    center = len(offsets)//2
    cost = np.full(len(offsets),np.inf)
    cost[center] = 0.
    parents = np.full(valid.shape,-1,int)
    for i in range(1,len(knots)):
        # ASSUMPTION (finite search): connect up to three lateral cells per station.
        shifts = [0] if t['field'].get('nml_case')=='straight' and start<=knots[i-1]<knots[i]<=end else range(-3,4)
        best = np.full(len(offsets),np.inf)
        for shift in shifts:
            dst = np.arange(max(0,shift),min(len(cost),len(cost)+shift))
            src = dst-shift
            chord = np.linalg.norm(nodes[i,dst]-nodes[i-1,src],axis=1)
            # Distance is 1-Lipschitz. Endpoint cones bound the whole chord.
            lower = (gaps[i,dst]+gaps[i-1,src]-chord)/2
            allowed = valid[i,dst] & (lower>=PASSAGE/2)
            candidate = cost[src]+chord+.02*abs(offsets[dst])+.10*abs(shift)
            improve = allowed & (candidate<best[dst])
            best[dst[improve]] = candidate[improve]
            parents[i,dst[improve]] = src[improve]
        cost = best
        if not np.isfinite(cost).any():
            raise ValueError(f'passage search unresolved at station {knots[i]:.3f} m')
    idx = center
    if not np.isfinite(cost[idx]):
        raise ValueError('passage search unresolved at finish center')
    route = [idx]
    for row in parents[:0:-1]:
        idx = row[idx]
        route.append(idx)
    indices = np.array(route[::-1])
    return knots,nodes[np.arange(len(knots)),indices],offsets[indices]


def search_passage(t,left,right):
    lines = _rail_lines(t,left,right)
    # ASSUMPTION (Phase 1 verification): screen at 0.05 m and recheck at 0.025 m.
    coarse = Clearance(t,lines,.05)
    stations,path,offsets = _lattice(t,coarse)
    fine = Clearance(t,lines,.025)
    chord = np.linalg.norm(np.diff(path,axis=0),axis=1)
    gaps = fine.center(path)
    tube = np.minimum(np.minimum(gaps[1:],gaps[:-1]), (gaps[1:]+gaps[:-1]-chord)/2)
    body,translation = fine.sweep(path)
    if 2*tube.min()<PASSAGE or body<=0:
        raise ValueError('refined passage or swept pilot clearance unresolved')
    return dict(certified_continuous_passage_m=float(2*tube.min()),
                swept_composite_clearance_lower_bound_m=body, translation_clearance_lower_bound_m=translation,
                footprint_parts=[box[0] for box in footprint_boxes()], waypoint_discs_reached=len(t['targets']),
                witness_station_xy_offset_m=np.column_stack((stations,path,offsets)).tolist(),
                chord_passage_lower_bound_m=(2*tube).tolist(), witness_max_chord_m=float(chord.max()),
                geometry_scope='planar polygonal translation and in-place pivot; circular enclosing prop bounds')


def edge_radii(t):
    from diagram_field import rails
    left,right,_ = rails(t)
    station = np.array(t['centerline'])[:,0]
    a,b = t['unlined_station_interval_m']
    mask = ((station[:-2]>=b)|(station[2:]<=a))
    minima = []
    # Compute circumradii on both actual tape edges of both continuous nominal rails.
    for line in (left,right):
        tangent = np.gradient(line,axis=0)
        n = tangent[:,::-1]*[-1,1]/np.linalg.norm(tangent,axis=1)[:,None]
        for sign in (-1,1):
            edge=line+sign*t['tape_width_m']/2*n
            u,v=np.diff(edge,axis=0)[:-1],np.diff(edge,axis=0)[1:]
            cross=abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])
            l=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)*np.linalg.norm(u+v,axis=1)
            r=np.divide(l,2*cross,out=np.full_like(l,np.inf),where=cross>0)
            minima.append(r[mask].min())
    radius = float(min(minima))
    # HARD LIMIT (competition; 2027 AutoNav II.2, https://www.gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf): report the 5 ft turn radius; the rule omits its reference edge.
    return dict(minimum_inner_paint_edge_radius_m=radius, inner_edge_radius_deviation_from_5ft_m=radius-1.524)
