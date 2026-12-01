#!/usr/bin/env python3
"""Independent evaluator-only asymmetric inward-spiral course family.

Optional integration (never send this module or truth to the navigator):
    truth = make_family(seed)
    world = render(truth, seed, output, competition_field.render)
    mission_json = course.mission(truth)
This REPLACES the generator/populate chain. The current frozen candidate and
scorer are not modified. The variable-width judge must use width_at, as for the
sinusoidal candidate. All sample selections in this module are development-only.
"""
from __future__ import annotations
import argparse,copy,json,math,random
from pathlib import Path
try:
    from . import course
    from .field_curves import render,width_at
except ImportError:
    import course
    from field_curves import render,width_at

LENGTH=152.4

def _lobe(u):return math.sin(2*math.pi*u)-.5*math.sin(4*math.pi*u)

def _layout(w,h,p,finish_x,radii,amplitudes,ramp_leg,hand):
    vertices=[(0.,0.),(w,0.),(w,h),(0.,h),(0.,p),(w-p,p),(w-p,h-p),(p,h-p),(p,2*p),(finish_x,2*p)]
    directions=[]
    for a,b in zip(vertices,vertices[1:]):
        dist=math.hypot(b[0]-a[0],b[1]-a[1]);directions.append(((b[0]-a[0])/dist,(b[1]-a[1])/dist))
    path=[[0.,0.,0.]];segments=[];s=0.
    def append(x,y):
        nonlocal s
        y*=hand
        d=math.hypot(x-path[-1][1],y-path[-1][2])
        if d<1e-10:return
        s+=d;path.append([s,x,y])
    for i,(a,b,d) in enumerate(zip(vertices,vertices[1:],directions)):
        rin=0. if i==0 else radii[i-1];rout=0. if i==8 else radii[i]
        ax,ay=a[0]+d[0]*rin,a[1]+d[1]*rin;bx,by=b[0]-d[0]*rout,b[1]-d[1]*rout
        length=math.hypot(bx-ax,by-ay)
        if (bx-ax)*d[0]+(by-ay)*d[1]<=0:raise ValueError('Fillets consume straight segment')
        amp=0. if i+1==ramp_leg else min(amplitudes[i],.003*length**2)
        n=max(5,math.ceil(length/.075));s0=s
        for j in range(1,n+1):
            u=j/n;offset=amp*_lobe(u)
            append(ax+u*(bx-ax)-d[1]*offset,ay+u*(by-ay)+d[0]*offset)
        segments.append(dict(kind='straight' if amp==0 else 'sinusoid',index=i+1,s0=s0,s1=s,start=[ax,hand*ay],end=[bx,hand*by],amplitude_m=amp,axis_direction=[d[0],hand*d[1]]))
        if i==8:break
        nd=directions[i+1];r=radii[i];cx=b[0]-d[0]*r+nd[0]*r;cy=b[1]-d[1]*r+nd[1]*r
        angle0=math.atan2(by-cy,bx-cx);s0=s;n=48
        for j in range(1,n+1):
            theta=angle0+math.pi/2*j/n;append(cx+r*math.cos(theta),cy+r*math.sin(theta))
        segments.append(dict(kind='turn',index=i+1,s0=s0,s1=s,center=[cx,hand*cy],radius=r,angle_rad=hand*math.pi/2,side=hand))
    return path,segments

def make_family(seed,family='inward-spiral'):
    """Generate one exact-length, nine-leg, eight-quarter-turn development field.

    Unlike equal-length mirrored hairpins, headings advance through 90-degree
    turns around an inward spiral. Side lengths are intentionally asymmetric,
    fillet radii vary, and most sides contain smooth S lobes. NML alternates
    between the outer northbound/westbound side. A different westbound/eastbound
    horizontal side carries the 6.6m rigid ramp. No reseeding/rejection search.
    """
    if family!='inward-spiral':raise ValueError(f'Unknown course family {family!r}')
    rng=random.Random(f'igvc-family-spiral-v1:{seed}')
    truth=copy.deepcopy(course.make_course(seed));hand=rng.choice((-1,1))
    w=rng.uniform(27.2,28.4);h=rng.uniform(51.55,51.75)-w;p=rng.uniform(5.85,6.10)
    radii=[rng.uniform(1.92,2.24) for _ in range(8)]
    amps=[rng.uniform(.22,.38) for _ in range(9)]
    nml_leg=rng.choice((2,3));ramp_leg=5 if nml_leg==3 else rng.choice((3,5))
    # Only the final inner side changes during the deterministic length solve.
    lo,hi=p+radii[-1]+.90,w-p-3.0
    low=_layout(w,h,p,lo,radii,amps,ramp_leg,hand)[0][-1][0]
    high=_layout(w,h,p,hi,radii,amps,ramp_leg,hand)[0][-1][0]
    if not low<LENGTH<high:raise ValueError(f'Length bracket invalid: {low}, {high}')
    for _ in range(37):
        mid=(lo+hi)/2
        if _layout(w,h,p,mid,radii,amps,ramp_leg,hand)[0][-1][0]<LENGTH:lo=mid
        else:hi=mid
    path,segments=_layout(w,h,p,(lo+hi)/2,radii,amps,ramp_leg,hand)
    if abs(path[-1][0]-LENGTH)>1e-8:raise ValueError('Measured route length mismatch')
    path[-1][0]=LENGTH;segments[-1]['s1']=LENGTH
    legs=[v for v in segments if v['kind']!='turn'];first=legs[0]
    center_s=(first['s0']+first['s1'])/2
    base=rng.uniform(3.28,3.37);wide=rng.uniform(4.04,4.10);tape=rng.uniform(.0762,.096)
    # Compact, smooth widening stays clear of all physical ramp stations.
    second=legs[6];nml=legs[nml_leg-1];wide_centers=[(center_s,3.5),((second['s0']+second['s1'])/2,min(3.5,(second['s1']-second['s0'])/2)),((nml['s0']+nml['s1'])/2,4.5)]
    def width(s):
        return base+(wide-base)*max([.5*(1+math.cos(math.pi*(s-c)/span)) if abs(s-c)<span else 0. for c,span in wide_centers])
    widths=[[a[0],width(a[0])] for a in path]
    nml=legs[nml_leg-1];ua,ub=nml['s0']+1.40,nml['s1']-1.40
    if ub-ua<15.:raise ValueError('No-man’s-land too short')
    rl=legs[ramp_leg-1];rs=rl['s0']+rng.uniform(2.3,3.0);rx,ry,ryaw=course.point_at(path,rs)
    truth.update(centerline=path,segments=segments,leg_count=9,handedness=hand,
                 lane_rail_center_width_m=base,lane_width_profile_m=widths,tape_width_m=tape,
                 bounds_m=dict(x_min=-5.6,x_max=30.976,y_min=-3.2 if hand==1 else -27.28,y_max=27.28 if hand==1 else 3.2),
                 unlined_leg=nml_leg,unlined_station_interval_m=[ua,ub],minimum_interlane_clear_gap_m=None,
                 robot_start=dict(x_m=0.,y_m=0.,yaw_rad=0.,ground_z_m=0.))
    truth['ramp']=dict(start_x_m=rx,y_m=ry,yaw_rad=ryaw,up_length_m=2.8,plateau_length_m=1.,down_length_m=2.8,height_m=.28,width_m=base+.3,station_m=rs,leg_index=ramp_leg)
    targets=[]
    for i,u in enumerate((.07,.36,.67,.93),1):
        s=ua+u*(ub-ua);x,y,yaw=course.point_at(path,s);off=(-1 if i%2 else 1)*rng.uniform(.25,.38)
        targets.append(dict(order=i,station_m=s,x_m=x-off*math.sin(yaw),y_m=y+off*math.cos(yaw),radius_m=1.))
    truth['targets']=targets
    truth['finish']=dict(station_m=LENGTH,x_m=path[-1][1],y_m=path[-1][2],radius_m=1.)
    slots=[]
    for leg in legs:
        if leg['index']==nml_leg or leg['s1']-leg['s0']<4.5:continue
        for j in range(max(1,int((leg['s1']-leg['s0']-3.6)/3.1)+1)):
            s=leg['s0']+1.8+j*3.1
            if s>leg['s1']-1.8 or abs(s-center_s)<3.6:continue
            if rs-2.0<s<rs+8.6:continue
            slots.append(s)
    if len(slots)<15:raise ValueError(f'Only {len(slots)} usable obstacle slots')
    # First center blocker plus fifteen off-center marked hazards and one NML
    # blocker gives the same13barrel/4pothole counts as the sinusoidal candidate.
    chosen=[center_s]+sorted(rng.sample(slots,15));kinds=['barrel']+['barrel']*11+['pothole']*4
    tail=kinds[1:];rng.shuffle(tail);kinds=kinds[:1]+tail;hazards=[]
    for i,(s,kind) in enumerate(zip(chosen,kinds)):
        x,y,yaw=course.point_at(path,s);r=.3048 if kind=='pothole' else rng.uniform(.25,.28);half=width_at(truth,s)/2
        offset=0. if i==0 else rng.choice((-1,1))*rng.uniform(.83,min(1.0,half-r-.13))
        gaps=[half-offset-r-tape/2,half+offset-r-tape/2]
        hazards.append(dict(kind=kind,station_m=s,x_m=x-offset*math.sin(yaw),y_m=y+offset*math.cos(yaw),lateral_m=offset,radius_m=r,height_m=.85 if kind=='barrel' else 0.,open_gap_m=max(gaps),side_gaps_m=gaps,placement_mode='center' if i==0 else 'left' if offset>0 else 'right'))
    gx=(targets[1]['x_m']+targets[2]['x_m'])/2;gy=(targets[1]['y_m']+targets[2]['y_m'])/2;_,gs,gl=course.nearest_route(path,gx,gy)
    hazards.append(dict(kind='barrel',station_m=gs,x_m=gx,y_m=gy,lateral_m=gl,radius_m=.28,height_m=.85,open_gap_m=None,side_gaps_m=[width_at(truth,gs)/2-gl-.28-tape/2,width_at(truth,gs)/2+gl-.28-tape/2],placement_mode='unlined_blocker'))
    truth['hazards']=hazards;truth['field']=dict(version='asymmetric-spiral-v1',hazard_counts=dict(barrel=13,pothole=4),tree_count=38)
    truth['curve_geometry']=dict(version='inward-spiral-v1',family=family,development_only=True,turn_radii_m=radii,outer_width_m=w,outer_height_m=h,spiral_pitch_m=p,finish_x_m=path[-1][1],ramp_leg=ramp_leg,nml_leg=nml_leg,sinusoidal_legs=sum(v['kind']=='sinusoid' for v in legs),lane_width_centers_m=wide_centers,centerline_stationing='measured polyline arclength',topology='eight same-handed quarter turns; inward spiral; nine asymmetric sides')
    return truth

def overview(t):
    """Actual family geometry SVG; not a simulator screenshot."""
    b=t['bounds_m'];scale=20
    def xy(x,y):return (scale*(x-b['x_min']),scale*(b['y_max']-y))
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="732" height="610" viewBox="0 0 732 610">','<rect width="732" height="610" fill="#1d292e"/>']
    ua,ub=t['unlined_station_interval_m'];path=t['centerline']
    for a,bp in zip(path,path[1:]):
        s=(a[0]+bp[0])/2;half=width_at(t,s)/2;dx,dy=bp[1]-a[1],bp[2]-a[2];norm=math.hypot(dx,dy);nx,ny=-dy/norm,dx/norm
        points=[xy(a[1]+side*half*nx,a[2]+side*half*ny) for side in (-1,1)]+[xy(bp[1]+side*half*nx,bp[2]+side*half*ny) for side in (1,-1)]
        out.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in points)+'" fill="'+('#706449' if ua<s<ub else '#48575d')+'"/>')
        if ua<s<ub:continue
        for side in (-1,1):
            if side==1 and int(s/2.2)%4==3:continue
            x1,y1=xy(a[1]+side*half*nx,a[2]+side*half*ny);x2,y2=xy(bp[1]+side*half*nx,bp[2]+side*half*ny)
            out.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="#f9f5d9" stroke-width="1.7"/>')
    r=t['ramp'];c,s=math.cos(r['yaw_rad']),math.sin(r['yaw_rad']);length=6.6
    points=[xy(r['start_x_m']+c*a-s*b,r['y_m']+s*a+c*b) for a,b in [(0,-r['width_m']/2),(length,-r['width_m']/2),(length,r['width_m']/2),(0,r['width_m']/2)]]
    out.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in points)+'" fill="#af9f85" opacity=".8"/>')
    for h in t['hazards']:
        x,y=xy(h['x_m'],h['y_m']);color='#ff963b' if h['kind']=='barrel' else '#fff';out.append(f'<circle cx="{x}" cy="{y}" r="{h["radius_m"]*scale}" fill="{color}"/>')
    for g in t['targets']:
        x,y=xy(g['x_m'],g['y_m']);out.append(f'<circle cx="{x}" cy="{y}" r="20" stroke="#35c9ff" fill="none"/><text x="{x+5}" y="{y-5}" fill="white">{g["order"]}</text>')
    for label,x,y in [('START',0.,0.),('FINISH',path[-1][1],path[-1][2])]:
        x,y=xy(x,y);out.append(f'<text x="{x+5}" y="{y-8}" fill="white">{label}</text>')
    out.append(f'<text x="14" y="24" fill="white">DEVELOPMENT · asymmetric inward spiral · seed {t["seed"]} · 152.4 m</text></svg>')
    return '\n'.join(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False);t=make_family(a.seed)
    for name,value in [('truth.json',t),('mission.json',course.mission(t))]:(a.output/name).write_text(json.dumps(value,indent=2)+'\n')
    (a.output/'world.sdf').write_text(render(t,a.seed,a.output));(a.output/'overview.svg').write_text(overview(t))
