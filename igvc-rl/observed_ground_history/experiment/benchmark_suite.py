"""Freeze ten declared course cases and matched full or smoke attempt schedules.

This module creates evaluator-only assets. It never launches planners or ROS.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import course
from diagram_field import _layout, geometry_check, overview, width_at
from diagram_render import render
from generate_course import varied_obstacles, batch_visuals, outdoor_render, apply_light
import planner_benchmark as pb
from prepare import build

FAMILIES = ('open_straight', 'edge_pinch', 'multi_drum_chicane', 'center_blockers', 'unpainted_region')
PLANNERS = ('sampling_full', 'observed_astar', 'astar_mppi', 'cmu_observed')


def declared_cases():
    """Declare every seed before generation. Never replace rejected cases."""
    return [dict(id=f'{family}-{direction}', family=family, seed=200+2*i+direction,
                 obstacle_seed=1200+2*i+direction, direction=direction,
                 nml_case='straight' if direction==0 else 'side-change',
                 dashed=family=='unpainted_region' and direction==1, profile='2027')
            for i,family in enumerate(FAMILIES) for direction in (0,1)]


def motif_truth(spec):
    t=_layout(spec['seed'],0,'reference',obstacle_seed=spec['obstacle_seed'],
              nml_case=spec['nml_case'],dashed=spec['dashed'])
    assert bool(t['diagram_geometry']['reverse'])==bool(spec['direction'])
    family=spec['family']
    t['hazards']=[h for h in t['hazards'] if h['placement_mode'].startswith('unmarked')]
    if family=='open_straight' and spec['nml_case']=='straight':
        t['hazards']=[h for h in t['hazards'] if h['kind']=='marker_drum']
    def add(station,offset,role):
        x,y,yaw=course.point_at(t['centerline'],station)
        # ASSUMPTION (surrogate traffic drum): retain the generator's 0.51 m diameter and 0.85 m height.
        t['hazards'].append(dict(kind='barrel',station_m=station,lateral_m=offset,
            x_m=x-offset*np.sin(yaw),y_m=y+offset*np.cos(yaw),yaw_rad=yaw,
            radius_m=.255,height_m=.85,placement_mode=role))
    for seg in t['segments']:
        if not seg['kind'].startswith('marked_winding'):continue
        # ASSUMPTION (declared motif protocol): place three groups on each marked winding section.
        for i,f in enumerate((.20,.50,.80)):
            s=seg['s0']+f*(seg['s1']-seg['s0']);side=(-1)**i
            if family=='edge_pinch':add(s,side*(width_at(t,s)/2-.10),'marked_edge_pinch')
            elif family=='multi_drum_chicane':
                # ASSUMPTION (three-drum motif): use touching surrogate drums as a composite obstacle.
                for j in range(3):add(s,side*(width_at(t,s)/2-.10-.51*j),'marked_multi_drum_chicane')
            elif family=='center_blockers':add(s,0.,'marked_center_blocker')
    if family=='unpainted_region':
        # ASSUMPTION (NML focus fixture): place one extra offset drum near the NML entrance.
        lo,hi=t['unlined_station_interval_m'];add(lo+.15*(hi-lo),-t['field']['aisle_side']*.55,'unmarked_focus')
    t['field']['benchmark_motif_family']=family
    # ASSUMPTION (centered drum refinement): use 0.10 m station spacing to resolve narrow two-sided passages.
    t['field']['passage_search_station_step_m']=.10 if family=='center_blockers' else .30
    cert=geometry_check(t)
    t['field']['hazard_counts']=dict(Counter(h['kind'] for h in t['hazards']))
    t['generation']=dict(accepted_attempt=0,attempts=[dict(attempt=0,status='accepted')],certificate=cert)
    return t


def write_case(spec,directory,source):
    t=motif_truth(spec);worlds=directory/'worlds';worlds.mkdir(parents=True)
    (directory/'course').mkdir();(directory/'public').mkdir()
    mission=course.mission(t)
    for name,data in [('truth.json',t),('mission.json',mission)]:
        pb.write_json(worlds/name,data);pb.write_json(directory/'course'/name,data)
    pb.public_packet(source,worlds/'mission.json',directory/'public/mission.json')
    xml=apply_light(batch_visuals(render(t,spec['seed'],worlds,outdoor_render),worlds),t)
    if any(h['kind']=='barrel' for h in t['hazards']):
        xml,_=varied_obstacles(xml,spec['seed'],worlds,orange_drums=True)
    (worlds/'world.sdf').write_text(xml)
    (worlds/'overview.svg').write_text(overview(t))
    build(worlds);pb.bind_robot_assets(source/'robot.pilot.sdf',worlds/'active.sdf')
    assets=pb.Assets(worlds/'assets')
    assets.process(source/'robot.pilot.sdf',directory/'robot.pilot.sdf')
    for name in ('world.sdf','active.sdf'):
        assets.process(worlds/name,worlds/name)
        root=ET.parse(worlds/name).getroot()
        if root.tag!='sdf' or root.find('world') is None:raise ValueError('invalid SDF structure')
        names=[m.get('name') for m in root.findall('world/model')]
        if len(names)!=len(set(names)):raise ValueError('duplicate model names')
    row=dict(spec,files=pb.case_fingerprint(directory),geometry=t['diagram_geometry'],
             passage_m=t['generation']['certificate']['certified_continuous_passage_m'])
    row['sha256']=pb.digest(pb.packed(row));return row


def schedule(cases,smoke=False):
    # ASSUMPTION (matched test budget): use three full repetitions or one smoke repetition.
    selected=[c for c in cases if c['id'] in {'open_straight-0','multi_drum_chicane-1','unpainted_region-1'}] if smoke else cases
    result=[]
    for i,c in enumerate(selected):
        for rep in range(1 if smoke else 3):
            offset=(i+rep)%len(PLANNERS);order=PLANNERS[offset:]+PLANNERS[:offset]
            for planner in order:
                # ASSUMPTION (test deadline): bound each attempt at 360 wall seconds; report wall timeout separately from the rule clock.
                result.append(dict(id=f'attempt-{len(result)+1:05d}',case=c['id'],case_sha256=c['sha256'],
                    planner=planner,repetition=rep,simulator_seed=7000+rep,planner_seed=8000+rep,
                    order=len(result)+1,timeout_s=360))
    return result


def freeze(output):
    source=Path(__file__).resolve().parent;output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    declarations=declared_cases();pb.write_json(output/'declared-cases.json',declarations)
    source_before=pb.source_fingerprint(source)
    builder_hash=pb.digest(Path(__file__).read_bytes());cases=[]
    for spec in declarations:
        directory=output/spec['id']
        try:cases.append(write_case(spec,directory,source))
        except Exception as error:
            directory.mkdir(parents=True,exist_ok=True)
            pb.write_json(directory/'rejection.json',dict(spec=spec,reason=str(error)));raise
    if source_before!=pb.source_fingerprint(source):raise ValueError('source changed during freeze')
    for smoke,name in [(False,'manifest.json'),(True,'smoke-manifest.json')]:
        manifest=dict(schema=pb.SCHEMA,profile='2027',source=source_before,builder_sha256=builder_hash,
            source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            planners=list(PLANNERS),cases=cases,attempts=schedule(cases,smoke),smoke=smoke,
            validation='XML structure and recursive assets only; native SDF acceptance is separate')
        manifest['fixture_sha256']=pb.digest(pb.packed(manifest));pb.write_json(output/name,manifest)
    verify(output);return json.loads((output/'manifest.json').read_text())


def verify(output):
    root=Path(output);full=pb.fixture_verify(root)
    for name in ('manifest.json','smoke-manifest.json'):
        m=pb.read_json(root/name);body={k:v for k,v in m.items() if k!='fixture_sha256'}
        if pb.digest(pb.packed(body))!=m['fixture_sha256']:raise ValueError('manifest hash mismatch')
        lookup={c['id']:c for c in full['cases']}
        if m['cases']!=full['cases']:raise ValueError('smoke fixture mismatch')
        for attempt in m['attempts']:
            if attempt['case_sha256']!=lookup[attempt['case']]['sha256']:raise ValueError('attempt case mismatch')
    return full


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--verify',action='store_true');p.add_argument('--smoke',action='store_true',help='Print the frozen smoke schedule after create/verify')
    a=p.parse_args();m=verify(a.output) if a.verify else freeze(a.output)
    if a.smoke:m=pb.read_json(a.output/'smoke-manifest.json')
    print(json.dumps(dict(cases=len(m['cases']),attempts=len(m['attempts']),sha256=m['fixture_sha256'])))
if __name__=='__main__':main()
