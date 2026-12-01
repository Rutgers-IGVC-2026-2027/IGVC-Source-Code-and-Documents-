"""Independent post-run check of physical standstill beyond a directed finish."""
import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

def verify(run, score):
    stop_path = run / 'onboard-finish.json'
    teardown_path = run / 'teardown.json'
    teardown = json.loads(teardown_path.read_text()) if teardown_path.is_file() else {}
    if not stop_path.exists():
        return {'autonomous_stop_verified': False, 'reason': teardown.get('reason'), 'onboard_finish': False}
    stop = json.loads(stop_path.read_text())
    sample_end = stop['observed_at']
    samples = []
    with (run / 'judge' / 'truth.csv').open() as stream:
        for row in csv.DictReader(stream):
            t, x, y, yaw = (float(row[k]) for k in ('t', 'x', 'y', 'yaw'))
            if sample_end - 1.1 <= t <= sample_end:
                samples.append((t, x, y, yaw))
    course = json.loads((run / 'course' / 'truth.json').read_text())
    prev, end = course['centerline'][-2:]
    dx, dy = end[1]-prev[1], end[2]-prev[2]
    distance = math.hypot(dx, dy)
    dx, dy = dx/distance, dy/distance
    model_path = run / 'worlds' / 'active.sdf' if (run / 'attempt.json').is_file() else run / 'active.sdf'
    model = ET.parse(model_path).find(".//model[@name='igvc_robot']")
    body_length = float(model.findtext("./link[@name='base_link']/collision[@name='chassis_collision']/geometry/box/size").split()[0])
    footprint = course['robot_footprint_m']
    length, width = footprint['length'], footprint['width']
    if abs(length-body_length)>1e-7: raise ValueError('Scored and modeled chassis lengths differ')
    half_gate = course['lane_width_profile_m'][-1][1] / 2
    translation, rotation, dt_values, rear_clear, side_clear = [], [], [], [], []
    for t,x,y,angle in samples:
        along = (x-end[1])*dx+(y-end[2])*dy
        side = -(x-end[1])*dy+(y-end[2])*dx
        c = abs(math.cos(angle)*dx+math.sin(angle)*dy)
        s = abs(math.sin(angle)*dx-math.cos(angle)*dy)
        rear_clear.append(along-(length*c+width*s)/2)
        side_clear.append(half_gate-abs(side)-(length*s+width*c)/2)
    for a,b in zip(samples,samples[1:]):
        dt = b[0]-a[0]
        if dt <= 0: raise ValueError('Nonmonotonic judge trace')
        dt_values.append(dt)
        translation.append(math.hypot(b[1]-a[1],b[2]-a[2])/dt)
        rotation.append(abs(math.remainder(b[3]-a[3],2*math.pi))/dt)
    measured = score.get('measured', {})
    checks = dict(onboard_terminated=teardown.get('reason')=='onboard-finished-at-rest',
                  zero_command_2s=sample_end-stop['stationary_command_since']>=2.,
                  ground_truth_coverage=bool(dt_values) and sum(dt_values)>=1.0 and max(dt_values)<=.06 and sample_end-samples[-1][0]<=.06,
                  body_stationary=bool(dt_values) and max(translation)<=.03 and max(rotation)<=.05,
                  entire_body_past_finish=bool(rear_clear) and min(rear_clear)>0 and min(side_clear)>0)
    return dict(autonomous_stop_verified=all(checks.values()),checks=checks,body_size_m=[length,width],
                rest_window_sim_s=sum(dt_values),peak_linear_mps=max(translation,default=None),peak_yaw_radps=max(rotation,default=None),
                minimum_rear_clearance_m=min(rear_clear,default=None),minimum_gate_side_clearance_m=min(side_clear,default=None),
                controlled_finish=stop,judged_crossing_sim_s=measured.get('full_body_crossing_t'))
if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('score', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, json.loads(args.score.read_text())), indent=2))
