"""Evaluator-only arrangements informed by the 2025/2026 winning footage."""
import math

import numpy as np

import course
from diagram_field import width_at


def populate(truth, rng):
    from historical_props import dimensions

    hazards = []
    truth['hazards'] = hazards
    aisle_side = rng.choice((-1, 1))
    truth['field']['aisle_side'] = aisle_side

    def place(station, offset, kind, role, crosswise=False):
        x, y, yaw = course.point_at(truth['centerline'], station)
        radius, height = .255, .85
        if kind == 'pothole':
            radius, height = .3048, 0.
        elif kind in ('cone', 'barricade'):
            prop = dimensions(kind)
            radius, height = prop['radius_m'], prop['height_m']
        hazards.append(dict(kind=kind, station_m=float(station), lateral_m=offset,
                            x_m=x-offset*math.sin(yaw), y_m=y+offset*math.cos(yaw),
                            yaw_rad=yaw + (math.pi/2 if crosswise else 0.),
                            radius_m=radius, height_m=height, placement_mode=role))

        if kind == 'marker_drum':
            hazards[-1]['color_rgba'] = rng.choice(('.13 .31 .21 1', '.13 .28 .52 1', '.9 .69 .12 1',
                                                    '.67 .21 .23 1', '.31 .33 .34 1'))
            hazards[-1]['height_m'] = .66

    for seg in truth['segments']:
        if not seg['kind'].startswith('marked_winding'):
            continue
        length = seg['s1'] - seg['s0']
        side = rng.choice((-1, 1))
        # Longitudinal spacing reserves room to approach and leave each group.
        for i, fraction in enumerate((.18, .50, .82)):
            station = seg['s0'] + (fraction + rng.uniform(-.025, .025))*length
            half = width_at(truth, station)/2
            size = rng.choice((1, 2, 3))
            # ASSUMPTION (2025/2026 drum rows): sample the paint overlap and drum spacing independently.
            inset, spacing = rng.uniform(.05, .37), rng.uniform(.51, .64)
            for j in range(size):
                place(station, side*(half-inset-spacing*j), 'barrel', 'marked_group')
            side *= -1
        if rng.choice((True, False)):
            station = seg['s0']+.33*length
            place(station, side*(width_at(truth, station)/2-.44), 'pothole', 'marked_disc')

    entry, exit_ = truth['unlined_station_interval_m']
    for station in np.linspace(entry+.25, exit_-.25, rng.randint(8, 11)):
        for side in (-1, 1):
            place(station, side*(width_at(truth, station)/2+.45), 'marker_drum', 'unmarked_side_row')
    for i, (a,b) in enumerate(zip(truth['targets'], truth['targets'][1:])):
        station = (a['station_m'] + b['station_m']) / 2
        ramp = truth['ramp']
        if ramp.get('waypoint_side') and ramp['station_m'] <= station <= ramp['station_m']+6.6:
            continue
        # ASSUMPTION (NML comparison): place opposite end rows in the side-change case.
        side = -aisle_side if truth['field']['nml_case'] == 'straight' or i == 0 else aisle_side
        if truth['field']['nml_case'] == 'side-change':
            # ASSUMPTION (development motif): extend each row past the center and join its flank.
            offsets = np.arange(-.38, width_at(truth,station)/2+.46, .52)
        else:
            offsets = (.52, 1.10) if rng.choice((True,False)) else (.52,)
        for j, offset in enumerate(offsets):
            place(station, side*offset, 'barrel', 'unmarked_blocker' if j==0 else 'unmarked_pair')

    if truth['field']['profile'] == 'historical':
        # A-frame and lime cone group observed at the 2025 event. Dimensions
        # are model assumptions. Use the straight far from the ramp and GPS.
        seg = max((s for s in truth['segments'] if s['kind'] in ('start_straight','ramp_straight')),
                  key=lambda s: s['s1']-s['s0'])
        first = seg['s0'] + .35*(seg['s1']-seg['s0'])
        second = seg['s0'] + .72*(seg['s1']-seg['s0'])
        place(first, 1.10, 'barricade', 'marked_barricade', crosswise=True)
        for shift in (-.70, 0., .70):
            place(second+shift, -1.13, 'cone', 'marked_cones')
