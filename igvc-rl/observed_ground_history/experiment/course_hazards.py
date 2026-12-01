#!/usr/bin/env python3
"""Diversify existing course hazards while keeping route and GPS targets fixed.

Use this entry point for a matched world/truth/mission bundle:
    python3 experiment/course_hazards.py --seed 123 --output /absolute/run-dir
The controller receives only mission.json and simulator sensors. The offline
judge must use the emitted truth.json, which contains the diversified hazards.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

try:
    from . import course
except ImportError:
    import course

MIN_PASSAGE_M = 1.524
CLEARANCE_MARGIN_M = .04


def _place(hazard, path, lateral):
    x, y, yaw = course.point_at(path, hazard['station_m'])
    hazard['x_m'] = x - lateral * math.sin(yaw)
    hazard['y_m'] = y + lateral * math.cos(yaw)
    hazard['lateral_m'] = lateral


def _straight_blocks(hazard, path):
    x, y, yaw = course.point_at(path, hazard['station_m'])
    return course.distance_circle_to_rectangle(hazard['x_m'], hazard['y_m'],
                                               x, y, yaw) <= hazard['radius_m']


def diversify(truth, seed):
    """Return an independently diversified truth for the same course route.

    Exactly one of three blocker types is guaranteed by construction: a
    marked-lane barrel, a marked-lane painted pothole, or an unlined barrel.
    Other hazards independently draw left, right, or near-center placements.
    Centered marked-lane hazards are excluded: these 10–12 ft lanes cannot
    provide 5 ft clearance *on both sides* of a 0.25–0.305 m obstacle.
    """
    result = copy.deepcopy(truth)
    rng = random.Random(f'igvc-hazards-v1:{seed}')
    path = result['centerline']
    half_width = result['lane_rail_center_width_m']/2
    half_tape = result['tape_width_m']/2
    hazards = result['hazards']
    unlined = [i for i,h in enumerate(hazards) if h['kind']=='barrel' and h['open_gap_m'] is None]
    marked_barrels = [i for i,h in enumerate(hazards) if h['kind']=='barrel' and h['open_gap_m'] is not None]
    marked_potholes = [i for i,h in enumerate(hazards) if h['kind']=='pothole']
    if len(unlined) != 1 or not marked_barrels or not marked_potholes:
        raise ValueError('Expected one unlined barrel and marked barrel/pothole hazards')
    blocker_mode = rng.choice(('marked_barrel', 'marked_pothole', 'unlined_barrel'))
    forced_index = (rng.choice(marked_barrels) if blocker_mode=='marked_barrel' else
                    rng.choice(marked_potholes) if blocker_mode=='marked_pothole' else
                    unlined[0])
    placements = []
    for i,hazard in enumerate(hazards):
        radius = hazard['radius_m']
        if i in unlined:
            if i == forced_index:
                mode = rng.choice(('center', 'near_left', 'near_right'))
            else:
                mode = rng.choice(('center', 'near_left', 'near_right', 'left', 'right'))
            if mode == 'center':
                lateral = 0.0
            elif mode.startswith('near_'):
                lateral = rng.uniform(.08, .30) * (1 if mode.endswith('left') else -1)
            else:
                lateral = rng.uniform(1.05,1.25) * (1 if mode=='left' else -1)
            _place(hazard,path,lateral)
            hazard['open_gap_m'] = None
        else:
            minimum_offset = max(0.0, MIN_PASSAGE_M+radius+half_tape-half_width)
            if i == forced_index:
                mode = rng.choice(('near_left','near_right'))
            else:
                mode = rng.choice(('near_left','near_right','left','right'))
            if mode.startswith('near_'):
                # Still intersects a straight .74 m footprint, while one side
                # remains a full 5 ft opening for a bypass.
                magnitude = max(.30, minimum_offset+CLEARANCE_MARGIN_M) + rng.uniform(0,.06)
            else:
                magnitude = rng.uniform(.78,.95)
            lateral = magnitude * (1 if mode.endswith('left') else -1)
            _place(hazard,path,lateral)
            hazard['open_gap_m'] = half_width+abs(lateral)-radius-half_tape
            if hazard['open_gap_m']+1e-12 < MIN_PASSAGE_M:
                raise ValueError('Marked hazard blocks the required 5 ft passage')
        hazard['placement_mode'] = mode
        placements.append({'index':i,'kind':hazard['kind'],'mode':mode,
                           'lateral_m':lateral,'blocks_straight':_straight_blocks(hazard,path)})
    if not placements[forced_index]['blocks_straight']:
        raise ValueError('Designated hazard did not block straight traversal')
    # The no-man's-land barrel cannot obscure any 2 m-diameter GPS target disc.
    free_barrel = hazards[unlined[0]]
    for target in result['targets']:
        gap = math.hypot(free_barrel['x_m']-target['x_m'],
                         free_barrel['y_m']-target['y_m'])
        if gap < free_barrel['radius_m']+target['radius_m']+.20:
            raise ValueError('Unlined barrel overlaps a GPS target disc')
    result['hazard_diversification'] = {'schema':'igvc-hazards-v1','seed':seed,
                                        'guaranteed_blocker':blocker_mode,
                                        'guaranteed_blocker_index':forced_index,
                                        'placements':placements}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    truth=diversify(course.make_course(args.seed),args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'truth.json').write_text(json.dumps(truth,indent=2)+'\n')
    (args.output/'mission.json').write_text(json.dumps(course.mission(truth),indent=2)+'\n')
    (args.output/'world.sdf').write_text(course.world_sdf(truth))
    (args.output/'overview.svg').write_text(course.svg_overview(truth))
    print(f'seed={args.seed} blocker={truth["hazard_diversification"]["guaranteed_blocker"]} output={args.output}')


if __name__=='__main__':
    main()
