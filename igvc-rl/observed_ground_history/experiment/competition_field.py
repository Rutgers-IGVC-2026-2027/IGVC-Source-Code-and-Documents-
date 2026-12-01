"""Judge-only outdoor field appearance and populated competition hazards."""
import math
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import course

ASSETS = ('drum-body.obj','drum-bands.obj','drum-rims.obj','tree-canopy.obj','tree-trunk.obj','weathered-asphalt.jpg')

def populate(truth, seed):
    rng = random.Random(f'field-density-2-{seed}')
    hazards = truth['hazards']
    nml_start,nml_end = truth['unlined_station_interval_m']
    ramp = truth['ramp']
    ramp_end = ramp['station_m'] + sum(ramp[k] for k in ('up_length_m','plateau_length_m','down_length_m'))
    desired = {'barrel':rng.randint(12,15), 'pothole':rng.randint(4,6)}
    needed = [kind for kind,count in desired.items() for _ in range(count-sum(h['kind']==kind for h in hazards))]
    rng.shuffle(needed)
    stations = []
    fixed = [h['station_m'] for h in hazards]
    last = -100.
    for tenth in range(44,1475):
        s = tenth/10
        if s-last < 3.9 or min(abs(s-fixed_s) for fixed_s in fixed) < 3.9: continue
        if nml_start-2.0 <= s <= nml_end+2.0 or ramp['station_m']-1.8 <= s <= ramp_end+1.8: continue
        stations.append(s)
        last = s
    if len(stations)<len(needed): raise ValueError(f'course has {len(stations)} usable hazard slots; needs {len(needed)}')
    for kind,s in zip(needed,rng.sample(stations,len(needed))):
        x,y,yaw = course.point_at(truth['centerline'],s)
        radius = .3048 if kind=='pothole' else rng.uniform(.25,.29)
        half = truth['lane_rail_center_width_m']/2
        minimum = max(.34,1.524+radius+truth['tape_width_m']/2-half+.05)
        offset = rng.choice((-1,1))*rng.uniform(minimum,min(half-radius-.12,1.0))
        hazards.append(dict(kind=kind,x_m=x-offset*math.sin(yaw),y_m=y+offset*math.cos(yaw),
                            station_m=s,lateral_m=offset,radius_m=radius,
                            height_m=.85 if kind=='barrel' else 0.,
                            open_gap_m=half+abs(offset)-radius-truth['tape_width_m']/2))
    truth['field']={'version':'outdoor-6200-v2','hazard_counts':desired,'tree_count':38}
    return truth

def node(parent, tag, value=None, **attrib):
    element = ET.SubElement(parent,tag,attrib)
    if value is not None: element.text = str(value)
    return element

def mesh(link, name, uri, color, scale='1 1 1', pose=None):
    v=node(link,'visual',name=name)
    if pose: node(v,'pose',pose)
    m=node(node(v,'geometry'),'mesh')
    node(m,'uri',uri);node(m,'scale',scale)
    mat=node(v,'material')
    for term in ('ambient','diffuse'): node(mat,term,color)
    node(mat,'specular','.07 .07 .07 1')
    return v

def render(truth, seed, output):
    rng=random.Random(f'field-appearance-2-{seed}')
    here=Path(__file__).resolve().parent
    for asset in ASSETS: shutil.copy2(here/asset,output/asset)
    uri=lambda name:(output/name).resolve().as_uri()
    tree=ET.fromstring(course.world_sdf(truth))
    world=tree.find('world')
    ground=world.find("model[@name='ground']")
    half=truth['handedness']
    # Keep the original rigid contact surface below the visual asphalt.
    vis=ground.find('.//visual')
    vis.find('material/ambient').text='.30 .29 .27 1'
    vis.find('material/diffuse').text='.30 .29 .27 1'
    ground.find('link').remove(vis)
    ground.find('link').append(ET.fromstring('<visual name="asphalt"><pose>0 0 .05 0 0 0</pose><geometry><plane><normal>0 0 1</normal><size>48 40</size></plane></geometry><material><ambient>.49 .47 .43 1</ambient><diffuse>.65 .63 .58 1</diffuse><pbr><metal><albedo_map>'+uri('weathered-asphalt.jpg')+'</albedo_map><metalness>0</metalness><roughness>.94</roughness></metal></pbr></material></visual>'))
    grass=ET.fromstring(course.box_model('grass_surrounds',13,12*half,-.125,220,220,.14,color='.15 .26 .085 1',collision=True));world.append(grass)
    env=node(world,'model',name='trees');node(env,'static','true');link=node(env,'link',name='foliage')
    for i in range(truth['field']['tree_count']):
        side=i%4
        x=rng.uniform(-21,47);y=rng.uniform(-18,43)*half
        if side in (0,1): x=(-1 if side==0 else 1)*rng.uniform(27,36)+13
        else: y=(12+(-1 if side==2 else 1)*rng.uniform(25,35))*half
        size=rng.uniform(.72,1.18); scale=' '.join([f'{size:.4f}']*3)
        pose=f'{x:.3f} {y:.3f} -.06 0 0 {rng.uniform(-3.14,3.14):.4f}'
        mesh(link,f'canopy_{i}',uri('tree-canopy.obj'),f'.075 {rng.uniform(.15,.26):.3f} .045 1',scale,pose)
        mesh(link,f'trunk_{i}',uri('tree-trunk.obj'),'.19 .12 .05 1',scale,pose)
    sun=world.find("light[@name='sun']/direction")
    az=rng.uniform(-math.pi,math.pi);el=rng.uniform(.58,1.05)
    sun.text=f'{math.cos(az)*math.cos(el):.4f} {math.sin(az)*math.cos(el):.4f} {-math.sin(el):.4f}'
    for i,h in enumerate(truth['hazards'],1):
        if h['kind']!='barrel':continue
        model=world.find(f"model[@name='barrel_{i}']")
        link=model.find('link')
        link.remove(link.find('visual'))
        for j in (1,2):world.remove(world.find(f"model[@name='barrel_{i}_reflector_{j}']"))
        scale=f"{h['radius_m']} {h['radius_m']} {h['height_m']}"
        pose=f"0 0 {-h['height_m']/2} 0 0 0"
        for key,color in [('body',rng.choice(['.89 .16 .02 1','.82 .22 .015 1','.94 .29 .025 1'])),('bands','.91 .90 .84 1'),('rims','.025 .023 .022 1')]:
            mesh(link,key,uri(f'drum-{key}.obj'),color,scale,pose)
    world.append(ET.Comment(' ROBOT '))
    return ET.tostring(tree,encoding='unicode')
