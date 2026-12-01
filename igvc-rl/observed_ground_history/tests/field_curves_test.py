#!/usr/bin/env python3
"""Development geometry checks; no simulator/controller performance claim."""
import argparse,json,math,sys,time,unittest,xml.etree.ElementTree as ET
from pathlib import Path
import field_curves as field
import course

def invariants(t, thorough=False):
    p=t['centerline'];w=t['lane_width_profile_m'];b=t['bounds_m'];tape=t['tape_width_m'];r=t['ramp']
    def require(ok,what):
        if not ok:raise AssertionError(f'seed {t["seed"]}: {what}')
    require(abs(p[-1][0]-152.4)<1e-9,'500-foot length')
    measured=sum(math.hypot(bb[1]-aa[1],bb[2]-aa[2]) for aa,bb in zip(p,p[1:]))
    require(abs(measured-152.4)<1e-8,'physical polyline length')
    require(len(w)==len(p),'complete width stations')
    require(len(t['targets'])==4 and [v['order'] for v in t['targets']]==[1,2,3,4],'four ordered judge goals')
    ua,ub=t['unlined_station_interval_m'];require(ub-ua>=15.,'unlined region length')
    require(all(ua<=x['station_m']<=ub for x in t['targets']),'goals in unlined interval')
    require(t['curve_geometry']['sinusoidal_legs']==4,'four S curves')
    min_radius=1e10;max_width=0.;min_width=1e10
    for i,((s,x,y),(_,width)) in enumerate(zip(p,w)):
        require(3.048<=width-tape and width+tape<=6.096,'10–20ft clear width')
        min_width=min(min_width,width);max_width=max(max_width,width)
        if i==len(p)-1:aa,bb=p[-2:]
        else:aa,bb=p[i:i+2]
        yaw=math.atan2(bb[2]-aa[2],bb[1]-aa[1]);nx,ny=-math.sin(yaw),math.cos(yaw)
        for side in (-1,1):
            xx,yy=x+side*(width+tape)/2*nx,y+side*(width+tape)/2*ny
            require(b['x_min']<=xx<=b['x_max'] and b['y_min']<=yy<=b['y_max'],'paint inside 120x100ft footprint')
        if 0<i<len(p)-1:
            a,c=p[i-1],p[i+1];ab=math.hypot(x-a[1],y-a[2]);bc=math.hypot(c[1]-x,c[2]-y);ac=math.hypot(c[1]-a[1],c[2]-a[2]);cross=abs((x-a[1])*(c[2]-y)-(y-a[2])*(c[1]-x))
            if cross>1e-12:min_radius=min(min_radius,ab*bc*ac/(2*cross))
    require(min_radius>=1.524,'minimum 5ft centerline turning radius')
    require(max_width-min_width>.5,'spatially varying lane width')
    require(abs(r['yaw_rad'])<1e-8,'ramp builder horizontal/eastbound pose')
    require(r['height_m']/r['up_length_m']<=.15 and r['height_m']/r['down_length_m']<=.15,'ramp <=15% grade')
    for s in [r['station_m']+j*.2 for j in range(34)]:
        x,y,yaw=course.point_at(p,s)
        require(abs(y-r['y_m'])<1e-9 and abs(yaw)<1e-8,'ramp covers straight route')
        require(abs(field.width_at(t,s)-(r['width_m']-.3))<1e-9,'ramp rail alignment')
    for h in t['hazards']:
        require(h['open_gap_m'] is None or max(h['side_gaps_m'])>=1.524,'5ft passage at every marked hazard')
        if h['placement_mode']=='center':require(min(h['side_gaps_m'])>=1.524,'5ft BOTH sides of centered obstacle')
        x,y,yaw=course.point_at(p,h['station_m']);off=h['lateral_m']
        require(math.hypot(h['x_m']-(x-off*math.sin(yaw)),h['y_m']-(y+off*math.cos(yaw)))<1e-8,'hazard route alignment')
        require(not ua<=h['station_m']<=ub or h['open_gap_m'] is None,'marked hazards outside unlined interval')
        require(not r['station_m']-1.8<=h['station_m']<=r['station_m']+8.4,'hazards clear ramp')
        for g in t['targets']:require(math.hypot(h['x_m']-g['x_m'],h['y_m']-g['y_m'])>h['radius_m']+g['radius_m'],'target discs unobstructed')
    require(sum(h['kind']=='barrel' for h in t['hazards'])==13,'13 repetitive barrels')
    require(sum(h['kind']=='pothole' for h in t['hazards'])==4,'four potholes')
    # Spatial hashing checks nonlocal corridors without a quadratic all-pairs scan.
    # Endpoints are sampled no farther apart than .15m; require >.16m padding
    # beyond non-overlap so no actual boundary crossing can hide between samples.
    grid={};sep=1e10
    for s in [i*.15 for i in range(math.ceil(152.4/.15))]+[152.4]:
        x,y,_=course.point_at(p,s);half=field.width_at(t,s)/2;cell=(math.floor(x/5),math.floor(y/5))
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for os,ox,oy,oh in grid.get((cell[0]+dx,cell[1]+dy),[]):
                    if abs(os-s)<12.:continue
                    gap=math.hypot(x-ox,y-oy)-half-oh-tape
                    sep=min(sep,gap);require(gap>.16,'nonlocal corridor separation/self intersection')
        grid.setdefault(cell,[]).append((s,x,y,half))
    result=dict(seed=t['seed'],measured_length_m=measured,min_turn_radius_m=min_radius,min_nonlocal_corridor_gap_m=sep,min_lane_width_m=min_width,max_lane_width_m=max_width,center_obstacle_side_gaps_m=t['hazards'][0]['side_gaps_m'])
    if thorough:result.update(witness(t))
    return result

def witness(t):
    """Finite-footprint bypass witness, independent of navigator feasibility.

    Samples actual vehicle rectangle and circle collisions against full geometry.
    This proves a geometrically free path for the given footprint, not perception,
    tracking, timing, contact dynamics, or a learned policy.
    """
    path=t['centerline'];hs=t['hazards'];samples=[]
    for i in range(1525):
        s=min(152.4,i*.1);x,y,yaw=course.point_at(path,s);offset=0.
        for h in hs:
            needed=max(0.,.37+h['radius_m']+.15-abs(h['lateral_m']))
            span=3.0 if h['placement_mode'] in ('center','unlined_blocker') else 2.0
            ds=s-h['station_m']
            if abs(ds)<span:
                sign=-1 if h['lateral_m']>=0 else 1
                offset+=sign*needed*.5*(1+math.cos(math.pi*ds/span))
        samples.append([s,x-offset*math.sin(yaw),y+offset*math.cos(yaw)])
    min_clear=1e10;max_pitch=math.atan(.10);min_radius=1e10
    for a,b,c in zip(samples,samples[1:],samples[2:]):
        ab=math.hypot(b[1]-a[1],b[2]-a[2]);bc=math.hypot(c[1]-b[1],c[2]-b[2]);ac=math.hypot(c[1]-a[1],c[2]-a[2])
        cross=abs((b[1]-a[1])*(c[2]-b[2])-(b[2]-a[2])*(c[1]-b[1]))
        if cross>1e-12:min_radius=min(min_radius,ab*bc*ac/(2*cross))
    if min_radius<1.524:raise AssertionError(f'seed {t["seed"]} witness turn radius {min_radius}')
    for i,(_,x,y) in enumerate(samples[:-1]):
        yaw=math.atan2(samples[i+1][2]-y,samples[i+1][1]-x)
        s=samples[i][0]
        for h in hs:
            gap=course.distance_circle_to_rectangle(h['x_m'],h['y_m'],x,y,yaw)-h['radius_m']
            if gap<-.0001:raise AssertionError(f'seed {t["seed"]} witness collision {h} at {s}')
            min_clear=min(min_clear,gap)
        # Only nearby route segments are relevant; spatial isolation was checked.
        near=[v for v in path if abs(v[0]-s)<2.]
        if len(near)<2:near=path[:2] if s<1 else path[-2:]
        ua,ub=t['unlined_station_interval_m']
        for px,py in course.footprint(x,y,yaw):
            _,cs,side=course.nearest_route(near,px,py)
            if not ua<=cs<=ub and abs(side)>field.width_at(t,cs)/2-t['tape_width_m']/2:
                raise AssertionError(f'seed {t["seed"]} witness footprint crosses rail at {s}')
    return dict(witness_samples=len(samples),witness_min_obstacle_clearance_m=min_clear,ramp_pitch_rad=max_pitch,witness_min_turn_radius_m=min_radius,full_footprint_witness='pass; dynamics not tested')

class FieldTests(unittest.TestCase):
    def test_development_seeds(self):
        for seed in (0,1,2,3,41,123):invariants(field.make_field(seed),True)
    def test_determinism(self):self.assertEqual(field.make_field(41),field.make_field(41))
    def test_renderer_has_no_orphans(self):
        t=field.make_field(41);root=ET.fromstring(field.render(t,41,Path('.')));world=root.find('world');models={m.attrib['name']:m for m in world.findall('model')}
        self.assertEqual(len([x for x in models if x.startswith('barrel_') and '_reflector_' not in x]),13)
        self.assertEqual(len([x for x in models if x.startswith('pothole_')]),4)
        self.assertIsNotNone(models['ramp_up'].find('.//collision'))
        paint=models['course_paint'].find('link');self.assertEqual(len([v for v in paint if v.attrib.get('name')=='finish_stripe']),1)
        self.assertEqual(len(models),len(world.findall('model')))
        self.assertEqual(len(course.mission(t)['targets']),4)
        self.assertIn('<!-- ROBOT -->',field.render(t,41,Path('.')))

if __name__=='__main__':
    if '--sweep' not in sys.argv:unittest.main()
    else:
        ap=argparse.ArgumentParser();ap.add_argument('--sweep',type=int,default=1000);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();start=time.monotonic();results=[]
        for seed in range(args.sweep):results.append(invariants(field.make_field(seed)))
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(dict(seed_range=[0,args.sweep-1],count=args.sweep,elapsed_s=time.monotonic()-start,results=results),indent=2)+'\n');print(f'{args.sweep} seeds passed in {time.monotonic()-start:.2f}s')
