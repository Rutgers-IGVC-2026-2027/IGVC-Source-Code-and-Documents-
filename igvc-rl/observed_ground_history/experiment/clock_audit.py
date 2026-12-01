"""Measure simulator clock against wall time for the entire observed armed window."""
import json,math
from pathlib import Path
def clock_audit(rows,start_wall):
    selected=((r['wall'],r.get('clock')) for r in rows if r.get('wall',0)>=start_wall)
    first=last=None;last_advance=None;previous_clock=None;longest=0.;backwards=0
    for wall,clock in selected:
        if clock is None or not math.isfinite(clock):continue
        if first is None:
            first=(wall,clock);last_advance=wall
        if previous_clock is not None:
            backwards+=int(clock<previous_clock-1e-7)
            longest=max(longest,wall-last_advance)
            if clock>previous_clock+1e-7:last_advance=wall
        previous_clock=clock;last=(wall,clock)
    if first is None or last[0]<=first[0]:
        return dict(valid=False,reason='No measurable clock span')
    wall_span=last[0]-first[0];sim_span=last[1]-first[1];ratio=sim_span/wall_span
    return dict(valid=True,wall_span_s=wall_span,sim_span_s=sim_span,real_time_factor=ratio,
                longest_wall_interval_without_observed_advance_s=longest,
                final_clock_stall_s=max(0.,last[0]-last_advance),clock_resets=backwards,
                meets_existing_rtf_threshold=ratio>=.98 and not backwards)
def read_case(case):
    case=Path(case);start=json.loads((case/'judge-start.json').read_bytes())['wall']
    with (case/'control/telemetry.jsonl').open() as stream:
        return clock_audit(map(json.loads,stream),start)
