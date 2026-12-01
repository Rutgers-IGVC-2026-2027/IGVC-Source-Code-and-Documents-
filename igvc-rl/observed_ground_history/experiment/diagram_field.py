"""Evaluator-only diagram-informed perimeter field. Never give truth to controller.

Two winding marked sides, an opposite unmarked GPS corridor and marked ramp
straight. North/south start-finish lines are alternatives, not extra goals.
"""
from __future__ import annotations
import math,random,json
import numpy as np
import course
# ASSUMPTION (2027 AutoNav II.2): set the route target to the approximate 500 ft length.
LENGTH=152.4
from passage_geometry import PASSAGE, search_passage, edge_radii

def smooth(x):x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))
def width_at(t,s):
    p=np.asarray(t['lane_width_profile_m']);return float(np.interp(s,p[:,0],p[:,1]))
def rails(t):
    p=np.asarray(t['centerline']);xy=p[:,1:];v=np.diff(xy,axis=0);tan=np.vstack((v[0],v[:-1]+v[1:],v[-1]));tan/=np.linalg.norm(tan,axis=1)[:,None];normal=np.c_[-tan[:,1],tan[:,0]];half=np.asarray(t['lane_width_profile_m'])[:,1]/2
    return xy-normal*half[:,None],xy+normal*half[:,None],normal

def distance(points,line):
    p=np.atleast_2d(points);a=line[:-1];v=np.diff(line,axis=0);vv=np.sum(v*v,axis=1);out=[]
    for start in range(0,len(p),48):
        d=p[start:start+48,None,:]-a;u=np.clip(np.sum(d*v,axis=2)/vv,0,1);out.extend(np.sqrt(np.min(np.sum((d-u[:,:,None]*v)**2,axis=2),axis=1)))
    return np.asarray(out)

def nearest(t,points):
    p=np.atleast_2d(points);a=np.asarray(t['centerline']);v=np.diff(a[:,1:],axis=0);vv=np.sum(v*v,axis=1);out=[]
    for q in p:
        d=q-a[:-1,1:];u=np.clip(np.sum(d*v,axis=1)/vv,0,1);err=d-u[:,None]*v;j=int(np.argmin(np.sum(err*err,axis=1)));out.append((float(np.linalg.norm(err[j])),float(a[j,0]+u[j]*(a[j+1,0]-a[j,0])),float((v[j,0]*err[j,1]-v[j,1]*err[j,0])/np.sqrt(vv[j]))))
    return np.asarray(out)

def _layout(seed,attempt,profile="legacy", *, obstacle_seed=None, nml_case="straight", dashed=False):
    rng=random.Random(f'diagram-perimeter-compact-v1:{seed}:{attempt}');R=rng.uniform(3.15,3.25);H=rng.uniform(26.50,26.60);gap=2.2;ys=6.2 if seed%2 else -6.2;n=640;nc=48
    course_length = LENGTH
    if profile == "legacy":
        amps = [rng.uniform(1.51, 1.54) for _ in range(2)]
    else:
        rng = random.Random(f"autonav-paint-v2:{profile}:{seed}")
        # ASSUMPTION (Phase 1 broad bends): choose the corner radius independently of the site span.
        R = rng.uniform(4.6, 5.1)
        # ASSUMPTION (Phase 1 NML motif): start with an 18 m unpainted section.
        H = 2*R + 1.4 + rng.uniform(17.5, 19.5)
        # ASSUMPTION (2025/2026 video motifs): vary each broad heading wave.
        amps = [rng.uniform(.32, .54) for _ in range(2)]
    phi = 4*np.pi*(np.arange(n)+.5)/n
    cosmean = [np.cos(a*np.sin(phi)).mean() for a in amps]
    arc=2*nc*R*math.sin(math.pi/(4*nc));available=course_length+gap-2*(H-2*R)-4*arc;X=available/sum(1/c for c in cosmean);lengths=[X/c for c in cosmean];W=X+2*R
    points=[(W,ys)];segments=[]
    def append(q):
        if math.dist(q,points[-1])>1e-10:points.append(tuple(map(float,q)))
    def line(end,kind):
        begin=len(points)-1;a=np.array(points[-1]);v=np.array(end)-a;steps=max(1,math.ceil(np.linalg.norm(v)/.075))
        for i in range(1,steps+1):append(a+v*i/steps)
        segments.append(dict(kind=kind,begin=begin,end=len(points)-1))
    def corner(center,a0):
        begin=len(points)-1
        for angle in np.linspace(a0,a0-math.pi/2,nc+1)[1:]:append(np.array(center)+R*np.array([math.cos(angle),math.sin(angle)]))
        segments.append(dict(kind='turn',begin=begin,end=len(points)-1))
    def winding(amp,length,base_heading,label):
        begin=len(points)-1;theta=base_heading-amp*np.sin(phi);d=np.c_[np.cos(theta),np.sin(theta)]*length/n
        for q in np.array(points[-1])+np.cumsum(d,axis=0):append(q)
        segments.append(dict(kind=label,begin=begin,end=len(points)-1))
    line((W,-H/2+R),'start_straight');corner((W-R,-H/2+R),0)
    winding(amps[0],lengths[0],math.pi,'marked_winding_south');corner((R,-H/2+R),-math.pi/2)
    line((0,H/2-R),'unmarked_straight');corner((R,H/2-R),math.pi)
    winding(amps[1],lengths[1],0,'marked_winding_north');corner((W-R,H/2-R),math.pi/2)
    line((W,ys+gap),'ramp_straight')
    xy=np.asarray(points);reverse=bool(seed%2)
    # Convert source index segments before reversing, then rigidly align the
    # chosen start pose with existing prepare.py's (0,0,east) spawn contract.
    if reverse:
        xy=xy[::-1].copy();m=len(xy)-1
        segments=[dict(s,begin=m-s['end'],end=m-s['begin']) for s in segments[::-1]]
    heading=math.atan2(*(xy[1]-xy[0])[::-1]);c,s=math.cos(heading),math.sin(heading);origin=xy[0].copy()
    def transform(q):
        d=np.asarray(q)-origin;return np.stack((c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1]),axis=-1)
    xy=transform(xy);hand=rng.choice((-1,1));xy[:,1]*=hand
    station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))];assert abs(station[-1]-course_length)<1e-8;station[-1]=course_length
    for i,seg in enumerate(segments,1):seg.update(index=i,s0=float(station[seg.pop('begin')]),s1=float(station[seg.pop('end')]))
    nml=next(seg for seg in segments if seg['kind']=='unmarked_straight');ua,ub=nml['s0']+.70,nml['s1']-.70
    # ASSUMPTION (surrogate course): use a 4 m marked lane and a 5 m NML guide width.
    base = rng.uniform(3.55,3.65) if profile == "legacy" else 4.0
    wide = 5.00
    widths=base+(wide-base)*smooth((station-(ua-1.5))/1.7)*smooth(((ub+1.5)-station)/1.7)
    if profile != 'legacy':
        # ASSUMPTION (NML flank motif): widen only in the unpainted interval.
        widths = base+(wide-base)*smooth((station-ua)/2)*smooth((ub-station)/2)
    ramp_head=(W,3.3) if not reverse else (W,-3.3)
    ramp_xy=transform(ramp_head);ramp_xy[1]*=hand
    path=np.c_[station,xy]
    ramp_s=float(nearest({'centerline':path},[ramp_xy])[0,1])
    # Three interior blockers lie between the four GPS acceptance discs, not
    # on them. Four GPS targets remain the ONLY navigator-supplied global data.
    targets=[]
    for i,f in enumerate((.04,.34,.66,.96),1):
        st=ua+f*(ub-ua);x,y,h=course.point_at(path,st);off=(-1 if i%2 else 1)*rng.uniform(.10,.16)
        targets.append(dict(order=i,station_m=st,x_m=x-off*math.sin(h),y_m=y+off*math.cos(h),radius_m=1.0))
    t=dict(schema='igvc-course-truth-v1',seed=seed,world_name='course',frame=dict(world='ENU',x='east',y='north',z='up',origin_lat_deg=course.ORIGIN_LAT,origin_lon_deg=course.ORIGIN_LON,origin_alt_m=0.),robot_start=dict(x_m=0.,y_m=0.,yaw_rad=0.,ground_z_m=0.),robot_footprint_m=dict(length=.92,width=.74),centerline_length_m=course_length,centerline=path.tolist(),segments=segments,leg_count=9,handedness=hand,unlined_leg=nml['index'],lane_rail_center_width_m=base,lane_width_profile_m=np.c_[station,widths].tolist(),tape_width_m=.1016,unlined_station_interval_m=[ua,ub],minimum_interlane_clear_gap_m=None,targets=targets,hazards=[],ramp=dict(start_x_m=float(ramp_xy[0]),y_m=float(ramp_xy[1]),yaw_rad=0.,up_length_m=2.8,plateau_length_m=1.,down_length_m=2.8,height_m=.28,width_m=base+.3,station_m=ramp_s),finish=dict(station_m=course_length,x_m=float(xy[-1,0]),y_m=float(xy[-1,1]),radius_m=1.),field=dict(version='diagram-perimeter-compact-v1',tree_count=38),diagram_geometry=dict(version=1,development_only=True,canonical_width_m=W,canonical_height_m=H,corner_radius_m=R,heading_amplitudes_rad=amps,winding_cycles_each=2,reverse=reverse,start_finish_side='north' if reverse else 'south',mirror=hand,start_finish_gap_m=gap,topology='two winding marked sides; opposite unmarked GPS and marked ramp straights; almost-full-circuit open seam',canonical_transform=dict(origin=origin.tolist(),heading_rad=heading,mirror=hand),source='2027 rules pp10-11; schematic-informed, not a surveyed replica'))
    if profile != "legacy":
        t['tape_width_m'] = .0762 if profile == 'historical' else .1016  # ASSUMPTION (AutoNav II.2, 2026/2027): select the nominal tape width for the edition.
        t['field'].update(version=f'autonav-{profile}-v2', profile=profile,
                          rules_edition=2026 if profile == 'historical' else 2027,
                          nml_case=nml_case, paint_seed=seed, obstacle_seed=seed if obstacle_seed is None else obstacle_seed,
                          dashed_boundary=dashed, transverse_finish_paint=False)
        basis = {
            'reference': '2027 AutoNav II.2 and organizer schematic; unsurveyed geometry',
            'schematic': '2027 diagram topology, broad bends; unsurveyed footprint',
            'historical': '2026 organizer diagram and 2025/2026 video motifs; unsurveyed geometry',
        }
        t['diagram_geometry']['source'] = basis[profile]
        t['field']['evidence_reference'] = 'https://www.gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf'
        t['field']['finish_marking'] = 'side_tabs' if profile == 'historical' else 'unmarked_gate'
        if profile == 'historical':
            rs = (ua + ub - 6.6) / 2
            rx, ry, direction = course.point_at(path, rs)
            t['ramp'].update(start_x_m=rx, y_m=ry, yaw_rad=direction, station_m=rs, waypoint_side=True, border_width_m=base, color_rgba='0.23 0.54 0.35 1')
            t['diagram_geometry']['topology'] = 'ramp within the unmarked GPS corridor'
    yaw=np.unwrap(np.arctan2(np.diff(xy[:,1]),np.diff(xy[:,0])));curv=np.diff(yaw)/(.5*(np.diff(station)[:-1]+np.diff(station)[1:]));t['diagram_geometry']['minimum_centerline_radius_m']=float(1/np.max(np.abs(curv)))
    def add(st,off,kind,role):
        x,y,h=course.point_at(path,st);radius=.3048 if kind=='pothole' else rng.uniform(.25,.27)
        t['hazards'].append(dict(kind=kind,station_m=float(st),x_m=x-off*math.sin(h),y_m=y+off*math.cos(h),lateral_m=float(off),radius_m=radius,height_m=.85 if kind=='barrel' else 0.,placement_mode=role,open_gap_m=None))
    if profile != "legacy":
        from reference_hazards import populate
        populate(t, random.Random(f"autonav-obstacles-v2:{profile}:{t['field']['obstacle_seed']}:{attempt}"))
    else:
        # Original two-row groups on the recorded development courses.
        for seg in [z for z in segments if z['kind'].startswith('marked_winding')]:
            length=seg['s1']-seg['s0']
            for cluster,f in enumerate((.125,.375,.625,.875)):
                side=(-1 if cluster%2 else 1)*rng.choice((-1,1));center=seg['s0']+f*length
                for delta in (-1.25,0,1.25):
                    st=center+delta;half=width_at(t,st)/2
                    add(st,side*(half-.48),'barrel','marked_inside_cluster')
                    add(st,side*(half+.47),'barrel','marked_outside_cluster')
            for f in (.24,.74):
                st=seg['s0']+f*length;add(st,rng.choice((-1,1))*1.20,'pothole','marked_disc')
            for f in (.05,.30,.55,.95):
                st=seg['s0']+f*length;add(st,rng.choice((-1,1))*(width_at(t,st)/2-.48),'barrel','marked_inside_single')
        # Two distinct perimeter rows framing NML, with a center blocker between
        # each adjacent judge goal. The rows are outside the virtual driving strip.
        for st in np.linspace(ua+.15,ub-.15,12):
            for side in (-1,1):add(st,side*(width_at(t,st)/2+.47),'barrel','unmarked_side_row')
        for a,b in zip(targets,targets[1:]):add((a['station_m']+b['station_m'])/2,0.,'barrel','unmarked_center_blocker')
    # Bound ground from ALL route rails/hazards, not an inherited rectangle.
    left,right,_=rails(t);cloud=np.vstack((left,right));radii=np.array([h['radius_m'] for h in t['hazards']]);hxy=np.array([[h['x_m'],h['y_m']] for h in t['hazards']]);lo=np.minimum(cloud.min(axis=0),np.min(hxy-radii[:,None],axis=0));hi=np.maximum(cloud.max(axis=0),np.max(hxy+radii[:,None],axis=0));t['bounds_m']=dict(x_min=float(lo[0]-1),x_max=float(hi[0]+1),y_min=float(lo[1]-1),y_max=float(hi[1]+1));t['diagram_geometry']['occupied_bounds_m']=[lo.tolist(),hi.tolist()]
    return t

def geometry_check(t):
    left, right, _ = rails(t)
    tape = t['tape_width_m']
    points = np.array([[h['x_m'], h['y_m']] for h in t['hazards']])
    radii = np.array([h['radius_m'] for h in t['hazards']])
    near = nearest(t, points)
    half_width = np.interp(near[:,1], *np.array(t['lane_width_profile_m']).T)/2
    groups = {}
    ua,ub = t['unlined_station_interval_m']
    # ASSUMPTION (course.paint_visual): include the end overlap and XML rounding.
    paint_margin = tape/2+.013
    side_gaps = np.column_stack((distance(points,left),distance(points,right)))-radii[:,None]-paint_margin
    for i,h in enumerate(t['hazards']):
        h['side_gaps_m'] = side_gaps[i].tolist()
        h['open_gap_m'] = None
        if not ua <= h['station_m'] <= ub:
            groups.setdefault(h['station_m'], []).append(i)
    required_gaps = []
    for indices in groups.values():
        lateral = np.array([t['hazards'][i]['lateral_m'] for i in indices])
        lower = min(lateral-radii[indices])
        upper = max(lateral+radii[indices])
        # ASSUMPTION (group geometry): use the projected midpoint to identify a centered row.
        midpoint = (lower+upper)/2
        gaps = side_gaps[indices].min(axis=0)
        required = gaps.min() if abs(midpoint)<1e-8 else gaps[0 if midpoint>0 else 1]
        # HARD LIMIT (competition; 2027 AutoNav II.2, https://www.gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf): keep the required side passage.
        if required < PASSAGE:
            raise ValueError(f'marked obstacle group lacks required rail passage at {t["hazards"][indices[0]]["station_m"]:.3f} m')
        required_gaps.append(float(required))
        for i in indices:
            t['hazards'][i]['open_gap_m'] = float(required)
    for h, (_, station, offset), half in zip(t['hazards'], near, half_width):
        margin = half - abs(offset)
        h['course_region'] = ('inside' if margin > h['radius_m']+tape/2 else
                              'outside' if margin < -h['radius_m']-tape/2 else 'straddling')
    certificate = search_passage(t, left, right)
    certificate['minimum_marked_group_required_side_gap_m'] = min(required_gaps, default=None)
    pair = np.linalg.norm(points[:, None]-points, axis=2)-radii[:, None]-radii
    np.fill_diagonal(pair, np.inf)
    certificate['minimum_pairwise_obstacle_gap_m'] = float(pair.min())
    for region in ('inside', 'outside', 'straddling'):
        certificate['barrels_'+region] = sum(h['kind']=='barrel' and h['course_region']==region for h in t['hazards'])
    certificate['barrels_total'] = sum(h['kind']=='barrel' for h in t['hazards'])
    certificate['potholes'] = sum(h['kind']=='pothole' for h in t['hazards'])
    # ASSUMPTION (course.paint_visual): include the paint end overlap and XML rounding.
    margin = tape/2+.013
    rail_points = canonical_xy(t, np.vstack((left,right)))
    objects = canonical_xy(t, points)
    ramp = canonical_xy(t, ramp_corners(t['ramp']))
    cloud = np.vstack((rail_points-margin, rail_points+margin, objects-radii[:,None],
                       objects+radii[:,None], ramp))
    span = np.ptp(cloud, axis=0)
    # ASSUMPTION (2027 AutoNav II.2): report the nominal site dimensions.
    nominal = np.array([36.576, 30.48])
    t['diagram_geometry'].update(conservative_physical_span_m=span.tolist(),
        nominal_site_span_m=nominal.tolist(), site_span_deviation_m=(span-nominal).tolist(),
        within_nominal_site_envelope=bool(np.all(span<=nominal)), nominal_route_length_m=LENGTH,
        route_length_deviation_m=t['centerline_length_m']-LENGTH, **edge_radii(t))
    return certificate


def make_field(seed, profile='legacy', *, obstacle_seed=None, nml_case='straight', dashed=False):
    profile = {'2027':'reference','historical-2025-2026':'historical'}.get(profile,profile)
    if profile not in ('legacy','reference','schematic','historical'):
        raise ValueError(f'Unknown course profile: {profile}')
    if nml_case not in ('straight','side-change'):
        raise ValueError(f'Unknown NML case: {nml_case}')
    if any(type(v) is not int for v in (seed, seed if obstacle_seed is None else obstacle_seed)):
        raise ValueError('integer seeds required')
    if profile == 'legacy' and (obstacle_seed is not None or nml_case != 'straight'):
        raise ValueError('legacy replay uses the original coupled layout seed and NML motif')
    attempts = []
    # ASSUMPTION (development seed protocol): evaluate the supplied seed once and retain a failed search.
    try:
        t = _layout(seed, 0, profile, obstacle_seed=obstacle_seed, nml_case=nml_case, dashed=dashed)
        t['field']['dashed_boundary'] = dashed
        certificate = geometry_check(t)
    except ValueError as error:
        attempts.append(dict(attempt=0, status='rejected', reason=str(error)))
        raise ValueError(json.dumps(dict(seed=seed, obstacle_seed=seed if obstacle_seed is None else obstacle_seed,
            profile=profile, nml_case=nml_case, attempts=attempts))) from error
    attempts.append(dict(attempt=0, status='accepted'))
    t['generation'] = dict(accepted_attempt=0, attempts=attempts, certificate=certificate)
    from collections import Counter
    t['field']['hazard_counts'] = dict(Counter(h['kind'] for h in t['hazards']))
    return t


def canonical_xy(t,points):
    q=np.asarray(points,float).copy();tr=t['diagram_geometry']['canonical_transform'];q[...,1]*=tr['mirror'];c,s=math.cos(tr['heading_rad']),math.sin(tr['heading_rad'])
    return np.stack((c*q[...,0]-s*q[...,1],s*q[...,0]+c*q[...,1]),axis=-1)+np.asarray(tr['origin'])

def ramp_corners(ramp):
    length = sum(ramp[k] for k in ('up_length_m', 'plateau_length_m', 'down_length_m'))
    direction = np.array([math.cos(ramp['yaw_rad']), math.sin(ramp['yaw_rad'])])
    side = direction[::-1] * [-1, 1] * ramp['width_m']/2
    start = np.array([ramp['start_x_m'], ramp['y_m']])
    end = start+length*direction
    return np.array([start-side, end-side, end+side, start+side])

def boundary_dash(t, station):
    start, end = t['unlined_station_interval_m']
    return (t['field'].get('dashed_boundary', False) and not start-3 <= station <= end+3
            and int(station / 2.2) % 4 == 3)

def overview(t):
    left,right,_=rails(t);allxy=canonical_xy(t,np.vstack((left,right)));lo=allxy.min(axis=0)-3;hi=allxy.max(axis=0)+3;scale=15.;W,H=(hi-lo)*scale
    def point(q):
        a=canonical_xy(t,q);return ((a[0]-lo[0])*scale,(hi[1]-a[1])*scale)
    def poly(line):return ' '.join(f'{x:.2f},{y:.2f}' for x,y in map(point,line))
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H+50:.0f}" viewBox="0 -50 {W} {H+50}"><rect x="0" y="-50" width="{W}" height="{H+50}" fill="#343b40"/>',f'<text x="12" y="-25" fill="white" font-size="16">{t["field"]["version"]} · seed {t["seed"]} · {t["centerline_length_m"]:.1f} m</text>']
    ss=np.array(t['centerline'])[:,0];ua,ub=t['unlined_station_interval_m']
    for side,line in ((-1,left),(1,right)):
        for i in range(len(line)-1):
            mid=(ss[i]+ss[i+1])/2
            on_ramp = t['ramp']['station_m'] <= mid <= t['ramp']['station_m'] + 6.6
            if ua<mid<ub or (side==1 and not on_ramp and boundary_dash(t,mid)):continue
            out.append(f'<polyline points="{poly(line[i:i+2])}" fill="none" stroke="white" stroke-width="1.5"/>')
    if t['field'].get('transverse_finish_paint', True):
        for index in (0, -1):
            out.append(f'<polyline points="{poly([left[index],right[index]])}" fill="none" stroke="white" stroke-width="1.5"/>')
    elif t['field'].get('finish_marking') == 'side_tabs':
        center = np.asarray(t['centerline'][-1][1:])
        for rail in (left,right):
            end = rail[-1]
            inward = center-end
            tip = end + .23*inward/np.linalg.norm(inward)
            out.append(f'<polyline points="{poly([end,tip])}" fill="none" stroke="white" stroke-width="1.5"/>')
    for h in t['hazards']:
        x,y=point([h['x_m'],h['y_m']]);color={'pothole':'white','cone':'#c3fa35','barricade':'#f76447','barrel':'#ff9a31','marker_drum':'#43858b'}[h['kind']];out.append(f'<circle cx="{x}" cy="{y}" r="{h["radius_m"]*scale}" fill="{color}"/>')
    v=ramp_corners(t['ramp'])
    out.append(f'<polygon points="{poly(v)}" fill="#a6a19a" opacity=".85"/>')
    if t['ramp'].get('waypoint_side'):
        border = ramp_corners(dict(t['ramp'], width_m=t['ramp']['border_width_m']))
        for edge in (border[:2], border[2:]):
            out.append(f'<polyline points="{poly(edge)}" fill="none" stroke="white" stroke-width="1.5"/>')
    for g in t['targets']:
        x,y=point([g['x_m'],g['y_m']]);out.append(f'<circle cx="{x}" cy="{y}" r="{scale}" fill="none" stroke="#42cef5"/><text x="{x+7}" y="{y-7}" fill="#42cef5" font-size="13">GPS{g["order"]}</text>')
    for label,q in [('START',[0,0]),('FINISH',np.array(t['centerline'])[-1,1:])]:
        x,y=point(q);out.append(f'<text x="{x+8}" y="{y}" fill="white" font-size="11">{label}</text>')
    return '\n'.join(out+['</svg>'])
