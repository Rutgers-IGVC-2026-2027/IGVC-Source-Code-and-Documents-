"""Reconcile simulator ground truth, physical contacts and onboard timing for one trial."""
import argparse,bisect,csv,json,math,statistics,sys
from pathlib import Path
import numpy as np
import course
from judge_index import make_nearest
from field_curves import width_at
from finish_tail import evaluate as evaluate_finish_tail

def course_outcomes(course_result, gates, finish_tail, rest):
    crossing = finish_tail.get('full_body_crossing_t') is not None
    source_checks = ('buffered_motion_only_allowed_inputs', 'mission_only_two_unordered_pairs',
                     'singleton_command_source', 'only_allowed_inputs', 'full_start')
    evidence_ok = all(gates.get(name) is True for name in source_checks)
    # This is a conservative simulation comparison, not an official ticket score.
    navigation_finish = bool(crossing and course_result.get('targets_hit') == 4
                             and course_result.get('speed_rule_pass') and course_result.get('deadline_pass')
                             and course_result.get('ramp_verified') and finish_tail.get('clean')
                             and not any(course_result.get('violation_counts', {}).values())
                             and gates.get('contact_clean_through_rear') and gates.get('full_body_sim_deadline')
                             and evidence_ok)
    return dict(full_body_crossing_observed=crossing, gps_visits=course_result.get('targets_hit'),
                sensor_only_source_checks=evidence_ok, clean_navigation_finish=navigation_finish,
                onboard_stop_and_runout_verified=rest.get('verified', False),
                video_quality_gate=gates.get('video'), timing_gate=gates.get('real_time'))


def judge(directory):
    d=Path(directory)
    truth=json.loads((d/'course/truth.json').read_text())
    tele=[json.loads(l) for l in (d/'control/telemetry.jsonl').open() if l.strip()]
    motion=[r for r in tele if r['state']=='control']
    if not motion: return dict(clean_pass=False,reason='no armed samples')
    start=(json.loads((d/'judge-start.json').read_text())['wall'] if (d/'judge-start.json').is_file() else motion[0]['wall'])
    trs=list(csv.DictReader((d/'judge/truth.csv').open()))
    trs=[r for r in trs if float(r['wall'])>=start]
    if not trs: return dict(clean_pass=False,reason='missing judge trajectory')
    ramp_times=[]; bad_contacts=[]
    for line in (d/'judge/contacts.jsonl').open():
        row=json.loads(line)
        if row['wall']<start:continue
        for pair in row['collision_pairs']:
            names=[str(v) for v in pair]
            if not any('igvc_robot' in n for n in names):continue
            other=next((n for n in names if 'igvc_robot' not in n),'')
            if 'ramp_' in other and any(part in row['topic'] for part in ('front_left','front_right','rear_left','rear_right')):
                if row['stamp_ns'] is not None:ramp_times.append(row['stamp_ns']*1e-9)
            elif other and (any(part in row['topic'] for part in ('chassis','payload')) or not ('ground::' in other or 'asphalt::' in other or 'ramp_' in other)):
                bad_contacts.append({'wall':row['wall'],'entity':other})
    ramp_times.sort()
    def support(t):
        i=bisect.bisect_left(ramp_times,t)
        return any(abs(ramp_times[j]-t)<.18 for j in (i-1,i) if 0<=j<len(ramp_times))
    samples=[(float(r['t']),float(r['x']),float(r['y']),float(r['yaw']),float(r['z']),support(float(r['t']))) for r in trs]
    nearest=make_nearest(truth["centerline"])
    original=course.nearest_route
    try:
        course.nearest_route=lambda path,x,y: nearest(x,y)
        out=course.score(truth,samples)
    finally:
        course.nearest_route=original
    finish=out['finish_time_s']
    trim=[r for r in trs if finish is None or float(r['t'])<=finish+.02]
    clock0=float(trim[0]['t']); wall0=float(trim[0]['wall'])
    last=trim[-1]; end=float(last['wall']); wall_s=end-start
    rtf=(float(last['t'])-clock0)/max(end-wall0,.001)
    actual=[r for r in tele if start<=r['wall']<=end]
    inferred=[r for r in actual if r['state']=='control']
    period=np.diff([r['wall'] for r in actual])
    p99compute=float(np.percentile([r['compute_ms'] for r in inferred],99)) if inferred else None
    p99period=float(np.percentile(period,99)) if len(period) else None
    maxage=max([max(r['age'].values()) for r in inferred]+[0.])
    unexpected_contacts=[v for v in bad_contacts if v['wall']<=end]
    baginfo=d/'onboard-bag/metadata.yaml'
    numbers={}
    if baginfo.exists():
        import yaml
        meta=yaml.safe_load(baginfo.read_text())['rosbag2_bagfile_information']
        numbers={r['topic_metadata']['name']:r['message_count'] for r in meta['topics_with_message_count']}
    graph=json.loads((d/'command-endpoints.json').read_text()) if (d/'command-endpoints.json').exists() else {}
    topics=set(x[0] for x in graph.get('inputs',[]))
    motion_topics=set(x[0] for x in graph.get('motion_inputs',[]))
    allowed={'/camera/image','/lidar/points','/igvc/imu','/onboard/gps','/odom','/clock','/parameter_events'}
    from mission_pairs import canonical_pairs, load_pairs
    try:
        controller_mission=load_pairs((d/'control/mission.json').read_text())
        supplied=json.loads((d/'course/mission.json').read_text())['targets']
        gps_only=lambda point:{k:point[k] for k in ('latitude_deg','longitude_deg')}
        expected=canonical_pairs(dict(endpoints=[gps_only(supplied[0]),gps_only(supplied[3])],
                                      inner=[gps_only(supplied[1]),gps_only(supplied[2])]))
        only_gps_pairs=canonical_pairs(controller_mission)==expected
    except (ValueError,TypeError,KeyError,IndexError):
        only_gps_pairs=False
    observer = d/'judge/observer_summary.json'
    camera = json.loads(observer.read_text())['images']['camera'] if observer.is_file() else {}
    adapter_path = d/'adapter.json'
    adapter = json.loads(adapter_path.read_text()) if adapter_path.is_file() else {}
    owner = adapter.get('command_owner', 'rutgers_live_controller')
    single_owner = isinstance(owner, str) and bool(owner.strip()) and graph.get('publishers') == [owner]
    rear_time=None
    gate=truth['centerline'][-1]
    prior=truth['centerline'][-2]
    direction=math.atan2(gate[2]-prior[2],gate[1]-prior[1]); c,ss=math.cos(direction),math.sin(direction)
    for r in trs:
        if finish is None or float(r['t'])<finish: continue
        dx,dy=float(r['x'])-gate[1],float(r['y'])-gate[2]
        yaw=float(r['yaw'])-direction
        front=(course.ROBOT_LENGTH/2)*abs(math.cos(yaw))+.37*abs(math.sin(yaw))
        side=(course.ROBOT_LENGTH/2)*abs(math.sin(yaw))+.37*abs(math.cos(yaw))
        if dx*c+dy*ss>=front and abs(-dx*ss+dy*c)+side<width_at(truth,gate[0])/2:
            rear_time=float(r['t']); break
    tail=evaluate_finish_tail(truth,samples,finish) if finish is not None else dict(clean=False,violations=[],full_body_crossing_t=None)
    rear_wall=next((float(r['wall'])-start for r in trs if rear_time is not None and float(r['t'])>=rear_time),None)
    rear_contacts=[v for v in bad_contacts if rear_wall is not None and v['wall']<=start+rear_wall]
    stats=dict(full_body_elapsed_wall_s=rear_wall,finish_tail=tail,full_body_crossing_t=rear_time,start_wall=start,elapsed_wall=wall_s,real_time_factor=rtf,control_period_p99_s=p99period,compute_p99_ms=p99compute,max_onboard_receipt_age_s=maxage,stale_command_ticks=sum(r['state']=='waiting' for r in actual),unexpected_contact_count=len(unexpected_contacts),unexpected_contact_examples=unexpected_contacts[:4],camera_hz=camera.get('positive_stamp_interval_hz'),camera_written=camera.get('written',0),camera_rejected=camera.get('dropped_received'),onboard_bag_topics=numbers,controller_subscriptions=sorted(topics))
    gates=dict(buffered_motion_only_allowed_inputs=motion_topics=={'/igvc/imu','/odom'},mission_only_two_unordered_pairs=only_gps_pairs,finish_sweep_clean=bool(tail['clean']),full_body_deadline=rear_wall is not None and rear_wall<=360 and rear_time-clock0<=360,contact_clean_through_rear=rear_wall is not None and not rear_contacts,full_body_in_finish_gate=rear_time is not None,physical_and_geometric=bool(out.get('clean_pass')),singleton_command_source=single_owner,only_allowed_inputs=bool(topics) and topics<=allowed,full_start=not (d/'diagnostic-start.json').exists(),finish_within_limit=finish is not None and finish-clock0<=360 and wall_s<=360,no_disallowed_contact=not unexpected_contacts,maximum_speed=out['max_speed_mps']<=2.2352,real_time=rtf>=.98 and p99compute is not None and p99compute<=66.7 and p99period is not None and p99period<=.11,sensor_recordings=all(numbers.get(t,0)>0 for t in allowed-{'/parameter_events','/clock'}) and numbers.get('/cmd_vel',0)>0,video=camera.get('written',0)>0 and (camera.get('positive_stamp_interval_hz') or 0)>=29)
    gates['full_body_sim_deadline'] = rear_time is not None and rear_time-clock0 <= course.MAX_TIME_S
    from stopped_finish import judge_stop
    result=dict(course=out,measured=stats,gates=gates,clean_pass=all(gates.values()))
    rest=judge_stop(d,result)
    result["autonomous_finish"]=rest
    gates["autonomous_stop_and_clean_runout"]=rest["verified"]
    from clock_audit import clock_audit
    whole_run=clock_audit(tele,start)
    result['measured']['whole_run_clock']=whole_run
    gates['whole_run_real_time']=bool(whole_run.get('meets_existing_rtf_threshold'))
    gates["no_latched_terminal_failure"]=not (d/"onboard-terminal-failure.json").exists()
    result["clean_pass"]=all(gates.values())
    # A course crossing, an independently observed sensor-only run, and
    # the Rutgers release gates answer three different questions.
    result['course_outcomes'] = course_outcomes(out, gates, tail, rest)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    result=judge(args.directory)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('clean_pass',result.get('clean_pass'),result.get('gates',{}))
