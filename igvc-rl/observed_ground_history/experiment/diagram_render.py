"""Reuse validated paint/contact/asset alignment with diagram-field geometry."""
import math,random
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import course
from diagram_field import rails,width_at,boundary_dash

def _paint(t):
    root=ET.Element('model',name='course_paint');ET.SubElement(root,'static').text='true';link=ET.SubElement(root,'link',name='paint')
    lo,hi=t['unlined_station_interval_m'];left,right,_=rails(t);p=np.array(t['centerline']);rs=t['ramp']['station_m'];re=rs+6.6;idx=0
    # Interpolate the actual continuous rails at clipped stations. Omit paint
    # under the physical ramp: its tilted paint boxes carry the same rails.
    for j,(a,b) in enumerate(zip(p,p[1:])):
        cuts=sorted([a[0],b[0]]+[s for s in (lo,hi,rs,re) if a[0]<s<b[0]])
        for sa,sb in zip(cuts,cuts[1:]):
            mid=(sa+sb)/2
            if lo<=mid<=hi or rs<=mid<=re:continue
            for side,line in ((-1,left),(1,right)):
                if side==1 and boundary_dash(t,mid):continue
                va=(sa-a[0])/(b[0]-a[0]);vb=(sb-a[0])/(b[0]-a[0]);aa=line[j]*(1-va)+line[j+1]*va;bb=line[j]*(1-vb)+line[j+1]*vb
                idx+=1;link.append(ET.fromstring(course.paint_visual(f'paint_{idx}',*aa,*bb,t['tape_width_m'],z=.012)))
    if t['field'].get('transverse_finish_paint', True):
        link.append(ET.fromstring(course.paint_visual('finish_stripe',*left[-1],*right[-1],.10,z=.012)))
        link.append(ET.fromstring(course.paint_visual('start_stripe',*left[0],*right[0],.10,z=.012)))
    if t['field'].get('profile') == 'historical':
        for name, rail in [('left', left), ('right', right)]:
            end = rail[-1]
            inward = p[-1,1:] - end
            tip = end + .23 * inward / np.linalg.norm(inward)
            link.append(ET.fromstring(course.paint_visual('finish_tab_'+name, *end, *tip, .08)))
    for side,line in ((-1,left),(1,right)):
        link.append(ET.fromstring(course.paint_visual(f'seam_rail_{side}',*line[-1],*line[0],t['tape_width_m'],z=.012)))
    return root


def render(t,seed,output,base_render=None):
    """Keep independent appearance RNG; fix extent, paint and contact alignment."""
    if t['seed']!=seed:raise ValueError('truth seed and appearance seed differ')
    ramp=t['ramp'];rs=ramp['station_m'];length=sum(ramp[k] for k in ('up_length_m','plateau_length_m','down_length_m'))
    for station in np.linspace(rs,rs+length,25):
        x,y,yaw=course.point_at(t['centerline'],station)
        ex=ramp['start_x_m']+math.cos(ramp['yaw_rad'])*(station-rs)
        ey=ramp['y_m']+math.sin(ramp['yaw_rad'])*(station-rs)
        # ASSUMPTION (serialized straight ramp): check the pose using a numerical tolerance.
        if abs(y-ey)>1e-7 or abs(x-ex)>1e-7 or (not ramp.get('waypoint_side') and abs(width_at(t,station)-t['lane_rail_center_width_m'])>1e-7):
            raise ValueError('ramp must lie on a straight constant-width marked section')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    raw=base_render(t,seed,output) if base_render else course.world_sdf(t)
    root=ET.fromstring(raw,parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)));world=root.find('world')
    # Set each stock part in the ramp frame. Keep its pitch, height and collision shape.
    direction = np.array([math.cos(ramp['yaw_rad']),math.sin(ramp['yaw_rad'])])
    normal = direction[::-1]*[-1,1]
    origin = np.array([ramp['start_x_m'],ramp['y_m']])
    station_offset = 0.
    for part,key in [('up','up_length_m'),('flat','plateau_length_m'),('down','down_length_m')]:
        center = origin+(station_offset+ramp[key]/2)*direction
        station_offset += ramp[key]
        for suffix,offset in [('',0),('_paint_-1',-1),('_paint_1',1)]:
            model = world.find(f"model[@name='ramp_{part}{suffix}']")
            if model is None:
                if suffix and ramp.get('unmarked'):
                    continue
                raise ValueError(f'missing ramp part {part}{suffix}')
            x,y = center+normal*offset*ramp.get('border_width_m',t['lane_rail_center_width_m'])/2
            pose = model.find('pose')
            pose.text = ' '.join([str(x),str(y),*pose.text.split()[2:]])
    world.remove(world.find("model[@name='course_paint']"));world.append(_paint(t))
    b=t['bounds_m'];cx=(b['x_min']+b['x_max'])/2;cy=(b['y_min']+b['y_max'])/2;sx=b['x_max']-b['x_min']+6;sy=b['y_max']-b['y_min']+6
    ground=world.find("model[@name='ground']");ground.find('pose').text=f'{cx} {cy} -.05 0 0 0'
    ground.find('.//collision/geometry/box/size').text=f'{sx} {sy} .1'
    for visual in ground.findall('link/visual'):
        visual_box=visual.find('geometry/box/size')
        if visual_box is not None:visual_box.text=f'{sx} {sy} .1'
        plane=visual.find('geometry/plane/size')
        if plane is not None:plane.text=f'{sx} {sy}'
        mesh=visual.find('geometry/mesh')
        if mesh is not None:ET.SubElement(mesh,'scale').text=f'{sx/48} {sy/40} 1'
        # Ground model z=-.05, asphalt visual local z=.05 => true world z=0.
    dome=world.find("model[@name='photo_surrounds']")
    if dome is not None:
        pose=dome.find('pose').text.split();pose[0]=str(cx);pose[1]=str(cy);dome.find('pose').text=' '.join(pose)
    # Move decorative trees outside the entire dynamic field; do not disclose
    # route information in appearance placement or add navigation topics.
    trees=world.find("model[@name='trees']")
    if trees is not None:
        rng=random.Random(f'diagram-ambient:{seed}')
        for i,v in enumerate(trees.findall('.//visual')):
            pose=v.find('pose');a=pose.text.split();pair=i//2
            rr=random.Random(f'diagram-tree:{seed}:{pair}')
            side=pair%4;x=rr.uniform(b['x_min']-8,b['x_max']+8);y=rr.uniform(b['y_min']-8,b['y_max']+8)
            if side<2:x=(b['x_min']-9 if side==0 else b['x_max']+9)
            else:y=(b['y_min']-9 if side==2 else b['y_max']+9)
            a[0:2]=[str(x),str(y)];pose.text=' '.join(a)
    # White potholes are visual-only circles, with their top above asphalt.
    return ET.tostring(root,encoding='unicode')
