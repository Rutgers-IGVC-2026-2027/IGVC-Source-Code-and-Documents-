#!/usr/bin/env python3
"""Numerical-only asymmetric family checks; no ROS or scored-policy execution."""
import argparse,json,math,sys,time,unittest,xml.etree.ElementTree as ET
from pathlib import Path
import course
import field_families as family
from field_curves_test import witness

def check(t,full=False):
    p=t['centerline'];widths=t['lane_width_profile_m'];bounds=t['bounds_m'];tape=t['tape_width_m'];r=t['ramp'];ua,ub=t['unlined_station_interval_m']
    def need(ok,why):
        if not ok:raise AssertionError(f'development seed {t["seed"]}: {why}')
    actual=sum(math.hypot(b[1]-a[1],b[2]-a[2]) for a,b in zip(p,p[1:]));need(abs(actual-152.4)<1e-8,'physical length500ft')
    need(abs(p[-1][0]-152.4)<1e-9,'station500ft');need(len(widths)==len(p),'station width completeness')
    legs=[s for s in t['segments'] if s['kind']!='turn'];turns=[s for s in t['segments'] if s['kind']=='turn']
    need(len(legs)==9 and len(turns)==8,'distinct spiral topology')
    need(len({tuple(s['axis_direction']) for s in legs})==4,'four cardinal headings')
    lengths=[s['s1']-s['s0'] for s in legs];need(max(lengths)-min(lengths)>15,'asymmetric side lengths')
    need(max(s['radius'] for s in turns)-min(s['radius'] for s in turns)>.10,'varied moderate turn radii')
    sin_length=sum(s['s1']-s['s0'] for s in legs if s['kind']=='sinusoid');need(sin_length/152.4>.5,'primarily sinusoidal station coverage')
    min_radius=1e10
    for i,((s,x,y),(_,w)) in enumerate(zip(p,widths)):
        need(3.048<=w-tape and w+tape<=6.096,'10–20ft lanes')
        a,b=(p[-2],p[-1]) if i==len(p)-1 else (p[i],p[i+1]);dx,dy=b[1]-a[1],b[2]-a[2];norm=math.hypot(dx,dy);nx,ny=-dy/norm,dx/norm
        for side in (-1,1):
            xx,yy=x+side*(w+tape)/2*nx,y+side*(w+tape)/2*ny
            need(bounds['x_min']<=xx<=bounds['x_max'] and bounds['y_min']<=yy<=bounds['y_max'],'paint inside120x100ft')
        if 0<i<len(p)-1:
            a,b=p[i-1],p[i+1];ab=math.hypot(x-a[1],y-a[2]);bc=math.hypot(b[1]-x,b[2]-y);ac=math.hypot(b[1]-a[1],b[2]-a[2]);cross=abs((x-a[1])*(b[2]-y)-(y-a[2])*(b[1]-x))
            if cross>1e-12:min_radius=min(min_radius,ab*bc*ac/(2*cross))
    need(min_radius>=1.524,'min5ft centerline turning radius')
    need(ub-ua>=15,'NML length');need(len(t['targets'])==4 and [g['order'] for g in t['targets']]==[1,2,3,4],'four real ordered goals')
    need(all(ua<g['station_m']<ub for g in t['targets']),'goals inNML')
    need(t['ramp']['leg_index']!=t['unlined_leg'],'ramp/NML separate sides')
    need(abs(math.sin(r['yaw_rad']))<1e-10,'ramp level horizontal axis')
    for j in range(67):
        s=r['station_m']+j*.1;x,y,yaw=course.point_at(p,s);along=s-r['station_m']
        need(math.hypot(x-r['start_x_m']-math.cos(r['yaw_rad'])*along,y-r['y_m'])<1e-7,'6.6m actual ramp straight pose')
        need(abs(family.width_at(t,s)-t['lane_rail_center_width_m'])<1e-10,'ramp rail scalar compatibility')
    need(r['height_m']/r['up_length_m']<=.15,'ramp grade')
    need(sum(h['kind']=='barrel' for h in t['hazards'])==13 and sum(h['kind']=='pothole' for h in t['hazards'])==4,'same repeated hazard counts')
    nml_hazards=[]
    for h in t['hazards']:
        need(max(h['side_gaps_m'])>=1.524,'5ft obstacle passage')
        if h['placement_mode']=='center':need(min(h['side_gaps_m'])>=1.524,'center obstacle two-sided5ft')
        if h['open_gap_m'] is None:nml_hazards.append(h)
        else:
            need(not ua<h['station_m']<ub,'marked hazard not inNML')
            need(not r['station_m']-1.8<h['station_m']<r['station_m']+8.4,'no ramp/obstacle overlap')
        x,y,yaw=course.point_at(p,h['station_m'])
        need(math.hypot(h['x_m']-(x-h['lateral_m']*math.sin(yaw)),h['y_m']-(y+h['lateral_m']*math.cos(yaw)))<1e-6,'hazard station matches geometry')
        for g in t['targets']:need(math.hypot(h['x_m']-g['x_m'],h['y_m']-g['y_m'])>h['radius_m']+g['radius_m']+.1,'unobstructed goal disc')
    need(len(nml_hazards)==1,'one direct-chord blocker');h=nml_hazards[0];a,b=t['targets'][1:3]
    need(math.hypot(h['x_m']-(a['x_m']+b['x_m'])/2,h['y_m']-(a['y_m']+b['y_m'])/2)<1e-8,'GPS chord blocked')
    # Nonlocal boundary distance with conservative .15m sampling padding.
    grid={};min_gap=1e10
    for i in range(1017):
        s=min(152.4,i*.15);x,y,_=course.point_at(p,s);half=family.width_at(t,s)/2;cell=(math.floor(x/5),math.floor(y/5))
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for os,ox,oy,oh in grid.get((cell[0]+dx,cell[1]+dy),[]):
                    if abs(s-os)<11.:continue
                    gap=math.hypot(x-ox,y-oy)-half-oh-tape;min_gap=min(min_gap,gap);need(gap>.16,'nonlocal corridor intersection')
        grid.setdefault(cell,[]).append((s,x,y,half))
    result=dict(seed=t['seed'],family='inward-spiral',actual_length_m=actual,min_turn_radius_m=min_radius,min_nonlocal_boundary_gap_m=min_gap,side_lengths_m=lengths,turn_radii_m=[s['radius'] for s in turns],nml_leg=t['unlined_leg'],ramp_leg=r['leg_index'],ramp_yaw_rad=r['yaw_rad'],sinusoidal_route_fraction=sin_length/152.4,center_barrel_side_gaps_m=t['hazards'][0]['side_gaps_m'])
    if full:result.update(witness(t))
    return result

class FamilyTests(unittest.TestCase):
    def test_representative_geometry_and_full_footprint(self):
        for seed in (0,1,2,3,4,41,123):check(family.make_family(seed),True)
    def test_determinism(self):self.assertEqual(family.make_family(41),family.make_family(41))
    def test_renderer_and_mission(self):
        t=family.make_family(41);sdf=family.render(t,41,Path('.'));root=ET.fromstring(sdf);world=root.find('world');models={m.attrib['name']:m for m in world.findall('model')}
        self.assertEqual(sdf.count('<!-- ROBOT -->'),1)
        self.assertEqual(len(models),len(world.findall('model')))
        self.assertEqual(len([m for m in models if m.startswith('barrel_') and '_reflector_' not in m]),13)
        self.assertEqual(len([m for m in models if m.startswith('pothole_')]),4)
        self.assertEqual(len(course.mission(t)['targets']),4)
        for name in ('up','flat','down'):
            ramp=models['ramp_'+name];self.assertIsNotNone(ramp.find('.//collision'));pose=list(map(float,ramp.find('pose').text.split()));self.assertAlmostEqual(pose[1],t['ramp']['y_m'],places=4)
        self.assertIn('inward spiral',family.overview(t))
    def test_westbound_ramp_physical_pose(self):
        t=family.make_family(4);self.assertEqual(t['ramp']['leg_index'],3)
        world=ET.fromstring(family.render(t,4,Path('.'))).find('world');r=t['ramp']
        self.assertAlmostEqual(abs(r['yaw_rad']),math.pi)
        for name,offset in [('up',1.4),('flat',3.3),('down',5.2)]:
            model=world.find(f"model[@name='ramp_{name}']");pose=list(map(float,model.find('pose').text.split()))
            self.assertAlmostEqual(pose[0],r['start_x_m']+math.cos(r['yaw_rad'])*offset,places=4)
            self.assertAlmostEqual(pose[1],r['y_m'],places=4)
            self.assertAlmostEqual(pose[5],r['yaw_rad'],places=7)
            for side in (-1,1):
                paint=world.find(f"model[@name='ramp_{name}_paint_{side}']");pp=list(map(float,paint.find('pose').text.split()))
                self.assertAlmostEqual(abs(pp[1]-r['y_m']),t['lane_rail_center_width_m']/2,places=4)
        up=world.find("model[@name='ramp_up']");pitch=float(up.find('pose').text.split()[4]);length=float(up.find('.//collision/geometry/box/size').text.split()[0])
        self.assertAlmostEqual(-math.sin(pitch)*length,r['height_m'],places=5)


if __name__=='__main__':
    if '--sweep' not in sys.argv:unittest.main()
    else:
        ap=argparse.ArgumentParser();ap.add_argument('--sweep',type=int,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();start=time.monotonic();results=[]
        for seed in range(a.sweep):results.append(check(family.make_family(seed)))
        result=dict(count=a.sweep,development_seed_range=[0,a.sweep-1],elapsed_s=time.monotonic()-start,results=results);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(f'{a.sweep}/{a.sweep} development seeds passed in{result["elapsed_s"]:.2f}s')
