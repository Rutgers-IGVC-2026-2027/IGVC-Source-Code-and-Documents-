#!/usr/bin/env python3
"""Evaluator-only sinusoidal competition field; never supply this module to navigation.

Call sequence (replaces make_course/diversify/populate, not an extra transform):
    truth = make_field(seed)
    mission = course.mission(truth)                  # only navigator input
    sdf = render(truth, seed, output, competition_field.render)
    svg = overview(truth)
The renderer retains the independent field appearance RNG and replaces only its
paint with station-varying widths. The fifth leg is horizontal/eastbound, so the
existing rigid ramp builder is compatible; ramp rails use its constant width.
Judges must use width_at(truth, station) in place of the legacy scalar width.
No blind/evaluation seeds are selected by this module. This is a development
candidate, with numerical geometry checks rather than live-drive qualification.
"""
from __future__ import annotations
import argparse, bisect, copy, json, math, random
from pathlib import Path
import xml.etree.ElementTree as ET
try:
    from . import course
except ImportError:
    import course

LENGTH=152.4
MIN_PASSAGE=1.524

def width_at(truth, station):
    profile=truth.get('lane_width_profile_m')
    if not profile: return truth['lane_rail_center_width_m']
    lo,hi=0,len(profile)-1
    while lo+1<hi:
        mid=(lo+hi)//2
        if profile[mid][0]<=station:lo=mid
        else:hi=mid
    i=lo
    a,b=profile[i],profile[i+1]
    u=max(0.,min(1.,(station-a[0])/(b[0]-a[0])))
    return a[1]+u*(b[1]-a[1])

def _curve(u): return math.sin(2*math.pi*u)-.5*math.sin(4*math.pi*u)

def _leg_points(length, amplitude, n=400):
    return [(length*i/n,amplitude*_curve(i/n)) for i in range(n+1)]

def _poly_length(points):
    return sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(points,points[1:]))

def make_field(seed):
    """Construct one matched truth with exact polyline arclength stationing.

    First four runs contain smooth opposing sinusoidal lobes (zero end slope),
    joined by tangent semicircles; fifth run carries a straight, 10% grade ramp.
    The same x-dependent lobes on adjacent runs preserve corridor separation.
    Spatial lane widths range from roughly 10.7 to 13.4 feet. A centered first
    barrel has >=5 feet free on BOTH sides. Other hazards alternate randomized
    left/right placement, with a full 5 feet available on the opposite side.
    """
    rng=random.Random(f'igvc-curves-v1:{seed}')
    truth=copy.deepcopy(course.make_course(seed))
    hand=rng.choice((-1,1)); radius=rng.uniform(2.96,3.00)
    amplitude=rng.uniform(.50,.68)
    amplitudes=[amplitude]*3+[rng.uniform(.23,.30)]
    base_width=rng.uniform(3.28,3.38); wide=rng.uniform(4.04,4.10)
    tape=rng.uniform(.0762,.096)
    # Solve length from actual sampled geometry, including polygonal turn arcs.
    turn_n=96
    turn_length=2*radius*turn_n*math.sin(math.pi/(2*turn_n))
    def total(length):
        return sum(_poly_length(_leg_points(length,a)) for a in amplitudes)+.94*length+4*turn_length
    lo,hi=18.,28.
    for _ in range(45):
        mid=(lo+hi)/2
        if total(mid)<LENGTH: lo=mid
        else: hi=mid
    leg_x=(lo+hi)/2
    path=[[0.,0.,0.]]; widths=[[0.,base_width]]; segments=[]
    s=0.
    for leg in range(5):
        forward=leg%2==0; y0=hand*2*radius*leg
        if leg<4:
            points=_leg_points(leg_x,amplitudes[leg])
            if not forward: points=points[::-1]
            points=[(x,y0+hand*y) for x,y in points]
            kind='sinusoid'
        else:
            points=[(.94*leg_x*i/240,y0) for i in range(241)]; kind='straight'
        s0=s
        for j,(x,y) in enumerate(points):
            if j:
                s+=math.hypot(x-path[-1][1],y-path[-1][2]);path.append([s,x,y])
            # C1 width transitions; fixed fifth width keeps the ramp rails exact.
            u=j/(len(points)-1)
            w=base_width+(wide-base_width)*math.sin(math.pi*u)**2 if leg<4 else base_width
            if j: widths.append([s,w])
        segments.append(dict(kind=kind,index=leg+1,s0=s0,s1=s,start=list(points[0]),end=list(points[-1]),amplitude_m=amplitudes[leg] if leg<4 else 0.))
        if leg==4: break
        x0,y0=points[-1]; cx=x0;cy=y0+hand*radius;side=1 if forward else -1
        ts=s
        for j in range(1,turn_n+1):
            theta=-math.pi/2+math.pi*j/turn_n
            x=cx+side*radius*math.cos(theta);y=cy+hand*radius*math.sin(theta)
            s+=math.hypot(x-path[-1][1],y-path[-1][2]);path.append([s,x,y]);widths.append([s,base_width])
        segments.append(dict(kind='turn',index=leg+1,s0=ts,s1=s,center=[cx,cy],radius=radius,side=side))
    assert abs(s-LENGTH)<1e-9
    path[-1][0]=LENGTH;widths[-1][0]=LENGTH
    unlined_leg=rng.choice((3,4)); nml=next(p for p in segments if p['index']==unlined_leg and p['kind']=='sinusoid')
    nml_a,nml_b=nml['s0']+2.5,nml['s1']-2.5
    ramp_leg=segments[-1];ramp_s=ramp_leg['s0']+.48*(ramp_leg['s1']-ramp_leg['s0'])
    ramp_x,ramp_y,ramp_yaw=course.point_at(path,ramp_s)
    truth.update(centerline=path,segments=segments,leg_count=5,handedness=hand,
                 lane_rail_center_width_m=base_width,lane_width_profile_m=widths,tape_width_m=tape,
                 bounds_m=dict(x_min=-5.6,x_max=30.976,y_min=-3.2 if hand==1 else -27.28,y_max=27.28 if hand==1 else 3.2),
                 unlined_leg=unlined_leg,unlined_station_interval_m=[nml_a,nml_b],
                 robot_start=dict(x_m=0.,y_m=0.,yaw_rad=0.,ground_z_m=0.))
    truth['ramp']=dict(start_x_m=ramp_x,y_m=ramp_y,yaw_rad=ramp_yaw,up_length_m=2.8,plateau_length_m=1.,down_length_m=2.8,height_m=.28,width_m=base_width+.30,station_m=ramp_s)
    targets=[]
    for i,u in enumerate((.07,.36,.67,.93),1):
        station=nml_a+u*(nml_b-nml_a);x,y,yaw=course.point_at(path,station)
        lateral=(-1 if i%2 else 1)*rng.uniform(.25,.40)
        targets.append(dict(order=i,station_m=station,x_m=x-lateral*math.sin(yaw),y_m=y+lateral*math.cos(yaw),radius_m=1.))
    truth['targets']=targets
    truth['finish']=dict(station_m=LENGTH,x_m=path[-1][1],y_m=path[-1][2],radius_m=1.)
    # Fixed grid of separated slots on marked runs; no rejection/seed selection.
    slots=[]
    for seg in segments:
        if seg['kind']=='turn' or seg['index']==unlined_leg: continue
        for j in range(6):
            station=seg['s0']+2.0+j*(seg['s1']-seg['s0']-4.0)/5
            if seg['index']==5 and ramp_s-2.0<=station<=ramp_s+8.6:continue
            slots.append(station)
    center_s=(segments[0]['s0']+segments[0]['s1'])/2
    slots=[s for s in slots if abs(s-center_s)>3.2]
    rng.shuffle(slots)
    barrel_count=12;pothole_count=4
    if len(slots)<barrel_count+pothole_count-1:raise ValueError(f'Insufficient slots: {len(slots)}')
    chosen=[center_s]+sorted(slots[:barrel_count+pothole_count-1])
    kinds=['barrel']+['barrel']*(barrel_count-1)+['pothole']*pothole_count
    # Shuffle kind labels without changing the guaranteed centered barrel.
    remainder=kinds[1:];rng.shuffle(remainder);kinds=kinds[:1]+remainder
    hazards=[]
    for i,(station,kind) in enumerate(zip(chosen,kinds)):
        x,y,yaw=course.point_at(path,station);r=.3048 if kind=='pothole' else rng.uniform(.25,.28)
        half=width_at(truth,station)/2
        if i==0:offset=0.
        else:
            magnitude=max(.62,MIN_PASSAGE+r+tape/2-half+.08)
            offset=rng.choice((-1,1))*rng.uniform(magnitude,min(.92,half-r-.14))
        gaps=[half-offset-r-tape/2,half+offset-r-tape/2]
        hazards.append(dict(kind=kind,station_m=station,x_m=x-offset*math.sin(yaw),y_m=y+offset*math.cos(yaw),lateral_m=offset,radius_m=r,height_m=.85 if kind=='barrel' else 0.,open_gap_m=max(gaps),side_gaps_m=gaps,placement_mode='center' if i==0 else 'left' if offset>0 else 'right'))
    # One no-man's-land barrel blocks the direct line between the middle GPS
    # goals, while preserving the full goal discs and room for either bypass.
    gx=(targets[1]['x_m']+targets[2]['x_m'])/2
    gy=(targets[1]['y_m']+targets[2]['y_m'])/2
    _,gs,gl=course.nearest_route(path,gx,gy)
    hazards.append(dict(kind='barrel',station_m=gs,x_m=gx,y_m=gy,lateral_m=gl,
                        radius_m=.28,height_m=.85,open_gap_m=None,
                        side_gaps_m=[width_at(truth,gs)/2-gl-.28-tape/2,
                                     width_at(truth,gs)/2+gl-.28-tape/2],
                        placement_mode='unlined_blocker'))
    barrel_count+=1
    truth['hazards']=hazards
    truth['minimum_interlane_clear_gap_m']=None # report numerical check, not an inherited straight-lane claim
    truth['field']=dict(version='sinusoidal-outdoor-v1',hazard_counts=dict(barrel=barrel_count,pothole=pothole_count),tree_count=38)
    truth['curve_geometry']=dict(version='sinusoidal-v1',centerline_stationing='measured polyline arclength',sinusoidal_legs=4,turn_radius_m=radius,amplitudes_m=amplitudes,leg_x_m=leg_x,base_width_m=base_width,wide_width_m=wide,center_obstacle_index=0,development_only=True)
    return truth

def _paint(truth):
    root=ET.Element('model',name='course_paint');ET.SubElement(root,'static').text='true';link=ET.SubElement(root,'link',name='paint')
    ua,ub=truth['unlined_station_interval_m'];i=0
    for s,ax,ay,bx,by,nx,ny in course.visible_paint_segments(truth['centerline'],ua,ub):
        half=width_at(truth,s)/2
        for side in (-1,1):
            if side==1 and not ua-3<=s<=ub+3 and int(s/2.2)%4==3:continue
            i+=1;link.append(ET.fromstring(course.paint_visual(f'paint_{i}',ax+side*half*nx,ay+side*half*ny,bx+side*half*nx,by+side*half*ny,truth['tape_width_m'])))
    _,x,y=truth['centerline'][-1];_,_,yaw=course.point_at(truth['centerline'],LENGTH-.05);nx,ny=-math.sin(yaw),math.cos(yaw);half=width_at(truth,LENGTH)/2
    link.append(ET.fromstring(course.paint_visual('finish_stripe',x-half*nx,y-half*ny,x+half*nx,y+half*ny,.10)))
    return root

def render(truth,seed,output,base_render=None):
    """Render matched varying rails after independent ambient/mesh appearance.

    Pass competition_field.render to preserve that module's asset copying and
    appearance randomization. Without it, a self-contained primitive SDF results.
    """
    raw=base_render(truth,seed,Path(output)) if base_render else course.world_sdf(truth)
    root=ET.fromstring(raw,parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)));world=root.find('world');world.remove(world.find("model[@name='course_paint']"));world.append(_paint(truth))
    return ET.tostring(root,encoding='unicode')

def overview(truth):
    """Judge-only SVG showing true station widths, hazards and ramp footprint."""
    bounds=truth['bounds_m'];scale=20
    def xy(x,y):return ((x-bounds['x_min'])*scale,(bounds['y_max']-y)*scale)
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="732" height="610" viewBox="0 0 732 610">','<rect width="732" height="610" fill="#343936"/>']
    for s,ax,ay,bx,by,nx,ny in course.visible_paint_segments(truth['centerline'],-1,-1):
        x1,y1=xy(ax,ay);x2,y2=xy(bx,by)
        out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="#555c59" stroke-width="{width_at(truth,s)*scale}"/>')
    for visual in _paint(truth).find('link'):
        if visual.tag!='visual':continue
        x,y,z,roll,pitch,yaw=map(float,visual.find('pose').text.split());length,width,_=map(float,visual.find('geometry/box/size').text.split());px,py=xy(x,y)
        out.append(f'<rect x="{-length*scale/2}" y="{-width*scale/2}" width="{length*scale}" height="{max(1.5,width*scale)}" fill="#ffffed" transform="translate({px},{py}) rotate({-math.degrees(yaw)})"/>')
    ramp=truth['ramp'];rx,ry=xy(ramp['start_x_m'],ramp['y_m']);out.append(f'<rect x="{rx}" y="{ry-ramp["width_m"]*scale/2}" width="132" height="{ramp["width_m"]*scale}" fill="#a89e81" opacity=".7"/>')
    for h in truth['hazards']:
        x,y=xy(h['x_m'],h['y_m']);color='#ed7a27' if h['kind']=='barrel' else '#fff'
        out.append(f'<circle cx="{x}" cy="{y}" r="{h["radius_m"]*scale}" fill="{color}"/>')
    for t in truth['targets']:
        x,y=xy(t['x_m'],t['y_m']);out.append(f'<circle cx="{x}" cy="{y}" r="20" fill="none" stroke="#42d5ff"/><text x="{x+4}" y="{y-4}" fill="white">{t["order"]}</text>')
    for label,s in [('START',0.),('FINISH',LENGTH)]:
        x,y,_=course.point_at(truth['centerline'],s);x,y=xy(x,y);out.append(f'<text x="{x+5}" y="{y-10}" fill="white">{label}</text>')
    out.append(f'<text x="15" y="22" fill="white">DEVELOPMENT GEOMETRY · seed {truth["seed"]} · 152.4 m · four S legs</text></svg>')
    return '\n'.join(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    t=make_field(a.seed)
    for name,value in [('truth.json',t),('mission.json',course.mission(t))]:(a.output/name).write_text(json.dumps(value,indent=2)+'\n')
    (a.output/'world.sdf').write_text(render(t,a.seed,a.output));(a.output/'overview.svg').write_text(overview(t))
