#!/usr/bin/env python3
"""Judge-only finish tail: score until the last robot corner clears the plane.

The baseline judge stops at center crossing. This separate evaluator examines
simulator-truth poses from that instant through full-body crossing. It checks
swept footprint corners against the final marked rails and the full rotated
rectangle against every obstacle. It never supplies information to navigation.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path

try:
    from . import course
except ImportError:
    import course

MAX_TRANSLATION_STEP_M = .02
MAX_YAW_STEP_RAD = math.radians(1)
MAX_TIME_STEP_S = .04


def _normalise(samples):
    rows=[]
    for row in samples:
        if isinstance(row,dict):
            rows.append(tuple(float(row[k]) for k in ('t','x','y','yaw')))
        else:
            rows.append(tuple(float(v) for v in row[:4]))
    if len(rows)<2 or any(b[0]<=a[0] for a,b in zip(rows,rows[1:])):
        raise ValueError('Need at least two time-increasing t,x,y,yaw poses')
    return rows


def _interpolate(a,b,t):
    u=(t-a[0])/(b[0]-a[0])
    dyaw=math.atan2(math.sin(b[3]-a[3]),math.cos(b[3]-a[3]))
    return (t,a[1]+u*(b[1]-a[1]),a[2]+u*(b[2]-a[2]),a[3]+u*dyaw)


def evaluate(truth, samples, finish_time):
    """Return {full_body_crossing_t, violations, clean, ...} for the tail.

    `finish_time` is the baseline judge's directed *center* plane crossing in
    simulator seconds. The trace must continue through rear crossing. Dense
    interpolation limits between-sample footprint motion to 2 cm / 1 degree;
    the final rear-plane crossing time is interpolated within that interval.
    """
    if finish_time is None:
        return {'full_body_crossing_t':None,'violations':[], 'clean':False,
                'reason':'no_center_crossing','evaluated_poses':0}
    rows=_normalise(samples)
    finish_time=float(finish_time)
    times=[row[0] for row in rows]
    index=bisect.bisect_left(times,finish_time)
    if not times[0]<=finish_time<times[-1]:
        return {'full_body_crossing_t':None,'violations':[], 'clean':False,
                'reason':'trace_does_not_cover_finish_tail','evaluated_poses':0}
    start=rows[index] if times[index]==finish_time else _interpolate(rows[index-1],rows[index],finish_time)
    following=rows[index+1:] if times[index]==finish_time else rows[index:]
    path=truth['centerline']
    fx,fy=truth['finish']['x_m'],truth['finish']['y_m']
    _,_,finish_yaw=course.point_at(path,path[-1][0]-.05)
    fc,fs=math.cos(finish_yaw),math.sin(finish_yaw)
    from field_curves import width_at
    rail_limit=width_at(truth,path[-1][0])/2-truth['tape_width_m']/2
    active=set(); violations=[]; evaluated=0; full_time=None

    def rear_projection(pose):
        _,x,y,yaw=pose
        return min((cx-fx)*fc+(cy-fy)*fs for cx,cy in course.footprint(x,y,yaw))

    def check(pose):
        nonlocal active, evaluated
        evaluated+=1
        t,x,y,yaw=pose
        corners=course.footprint(x,y,yaw)
        projections=[(cx-fx)*fc+(cy-fy)*fs for cx,cy in corners]
        lateral=[-(cx-fx)*fs+(cy-fy)*fc for cx,cy in corners]
        current=set()
        for along,side in zip(projections,lateral):
            # The rails end at the finish stripe. Corners already across the
            # plane cannot incur a new paint violation beyond the stripe.
            if along<=0 and abs(side)>=rail_limit:
                current.add('lane_line')
                break
        for i,hazard in enumerate(truth['hazards'],1):
            if course.hazard_overlap(hazard, x, y, yaw):
                current.add(f'{hazard["kind"]}_{i}')
        for kind in sorted(current-active):
            violations.append({'kind':kind,'t_s':round(t,6),'x_m':round(x,4),'y_m':round(y,4)})
        active=current
        return min(projections),max(abs(side) for side in lateral)

    previous=start
    rear_before,start_lateral=check(start)
    if rear_before>=0:
        if start_lateral>=rail_limit:
            violations.append({'kind':'finish_gate','t_s':round(finish_time,6),
                               'x_m':round(start[1],4),'y_m':round(start[2],4)})
        return {'full_body_crossing_t':finish_time,'violations':violations,
                'clean':not violations,'reason':'already_clear_at_center_crossing',
                'evaluated_poses':evaluated}
    for raw in following:
        dt=raw[0]-previous[0]
        if dt<=0:
            continue
        distance=math.hypot(raw[1]-previous[1],raw[2]-previous[2])
        turn=abs(math.atan2(math.sin(raw[3]-previous[3]),math.cos(raw[3]-previous[3])))
        steps=max(1,math.ceil(distance/MAX_TRANSLATION_STEP_M),
                  math.ceil(turn/MAX_YAW_STEP_RAD),math.ceil(dt/MAX_TIME_STEP_S))
        before=previous
        before_rear=rear_before
        for j in range(1,steps+1):
            pose=_interpolate(previous,raw,previous[0]+dt*j/steps)
            rear=rear_projection(pose)
            if before_rear<0<=rear:
                fraction=-before_rear/(rear-before_rear) if rear!=before_rear else 1.0
                full_time=before[0]+fraction*(pose[0]-before[0])
                crossing=_interpolate(before,pose,full_time)
                # Check the precise crossing pose, including its lateral gate.
                _,cross_lateral=check(crossing)
                if cross_lateral>=rail_limit:
                    violations.append({'kind':'finish_gate','t_s':round(full_time,6),
                                       'x_m':round(crossing[1],4),'y_m':round(crossing[2],4)})
                break
            check(pose)
            before,before_rear=pose,rear
        if full_time is not None:
            break
        previous=raw
        rear_before=before_rear
    return {'full_body_crossing_t':full_time,'violations':violations,
            'clean':full_time is not None and not violations,
            'reason':None if full_time is not None else 'rear_not_observed_across_plane',
            'evaluated_poses':evaluated,
            'center_crossing_t':finish_time,
            'tail_duration_s':full_time-finish_time if full_time is not None else None}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth',type=Path,required=True)
    parser.add_argument('--trace',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--finish-time',type=float)
    group.add_argument('--baseline-score',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    finish_time=args.finish_time
    if args.baseline_score:
        baseline=json.loads(args.baseline_score.read_text())
        finish_time=baseline.get('course',baseline).get('finish_time_s')
    result=evaluate(json.loads(args.truth.read_text()),course.read_trace(args.trace),finish_time)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
