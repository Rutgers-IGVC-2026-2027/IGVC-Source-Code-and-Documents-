#!/usr/bin/env python3
"""Seeded full-length Gazebo course and evaluator-only offline scoring.

Generation: python3 experiment/course.py --seed 123 --output course-output
Scoring:    python3 experiment/course.py score --truth /path/truth.json --trace /path/trace.csv --output /path/score.json
The mission is the only file intended for a navigator. Keep truth.json private to the judge.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from xml.sax.saxutils import escape

LENGTH = 152.4
ORIGIN_LAT, ORIGIN_LON = 42.0, -83.0
EARTH_RADIUS = 6378137.0
ROBOT_LENGTH, ROBOT_WIDTH = 0.92, 0.74
TARGET_RADIUS = 1.0
MAX_TIME_S = 360.0
MAX_SPEED_MPS = 5 * 0.44704


def point_at(path, station):
    """Interpolate an arclength-sampled centerline."""
    station = max(0.0, min(float(station), path[-1][0]))
    lo, hi = 0, len(path) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if path[mid][0] <= station:
            lo = mid
        else:
            hi = mid
    a, b = path[lo], path[hi]
    u = 0 if b[0] == a[0] else (station - a[0]) / (b[0] - a[0])
    x, y = a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2])
    yaw = math.atan2(b[2] - a[2], b[1] - a[1])
    return x, y, yaw


def make_course(seed):
    rng = random.Random(seed)
    leg_count = rng.choice((5, 6))
    handedness = rng.choice((-1, 1))
    radii = ([rng.uniform(2.7, 3.05) for _ in range(4)] if leg_count == 5
             else [rng.uniform(2.45, 2.55) for _ in range(5)])
    x_left = rng.uniform(-0.5, 0.5)
    straight_sum = LENGTH - math.pi * sum(radii)
    x_finish = rng.uniform(20.0, 23.5) if leg_count == 5 else rng.uniform(7.0, 11.0)
    x_right = ((straight_sum + 4 * x_left - x_finish) / 4 if leg_count == 5
               else (straight_sum + 4 * x_left + x_finish) / 6)
    half_width = rng.uniform(1.65, 1.85) if leg_count == 5 else rng.uniform(1.53, 1.62)
    tape_width = rng.uniform(0.0762, 0.1016)
    min_interlane_gap = min(2*r - 2*half_width - tape_width for r in radii)
    assert min_interlane_gap >= 1.524
    y_levels = [0.0]
    for radius in radii:
        y_levels.append(y_levels[-1] + 2 * radius)
    path = [[0.0, 0.0, 0.0]]
    segments = []
    s = 0.0
    for leg in range(leg_count):
        x_start = 0.0 if leg == 0 else (x_right if leg % 2 else x_left)
        x_end = (x_finish if leg == leg_count - 1 else (x_right if leg % 2 == 0 else x_left))
        y = handedness * y_levels[leg]
        direction = 1 if x_end > x_start else -1
        length = abs(x_end - x_start)
        segments.append({"kind": "straight", "index": leg + 1, "s0": s, "s1": s + length,
                         "start": [x_start, y], "end": [x_end, y]})
        steps = math.ceil(length / 0.25)
        for j in range(1, steps + 1):
            u = j / steps
            path.append([s + u * length, x_start + u * (x_end - x_start), y])
        s += length
        if leg == leg_count - 1:
            break
        radius = radii[leg]
        # Eastbound -> left turn around the east edge; westbound -> right turn around west edge.
        side = 1 if direction == 1 else -1
        cx, cy = x_end, y + handedness * radius
        segments.append({"kind": "turn", "index": leg + 1, "s0": s, "s1": s + math.pi * radius,
                         "center": [cx, cy], "radius": radius, "side": side})
        steps = math.ceil(math.pi * radius / 0.18)
        for j in range(1, steps + 1):
            theta = -math.pi / 2 + math.pi * j / steps
            path.append([s + radius * math.pi * j / steps, cx + side * radius * math.cos(theta),
                         cy + handedness * radius * math.sin(theta)])
        s += math.pi * radius
    assert abs(s - LENGTH) < 1e-7, (s, LENGTH)
    # The third or fourth straight opens into no man's land.
    unlined_leg = rng.choice((3, 4))
    middle = next(p for p in segments if p["kind"] == "straight" and p["index"] == unlined_leg)
    end_buffer = 2.5 if leg_count == 5 else 1.5
    unlined_start = middle["s0"] + end_buffer
    unlined_end = middle["s1"] - end_buffer
    if unlined_end - unlined_start < 15:
        raise ValueError("No man's land too short")
    targets = []
    for i, u in enumerate((0.07, 0.36, 0.67, 0.93), 1):
        station = unlined_start + (unlined_end - unlined_start) * u
        x, y, yaw = point_at(path, station)
        lateral = (1 if i % 2 else -1) * rng.uniform(.30, .55)
        targets.append({"order": i, "station_m": station,
                        "x_m": x - lateral * math.sin(yaw),
                        "y_m": y + lateral * math.cos(yaw), "radius_m": TARGET_RADIUS})
    hazards = []
    # The offset leaves a wider-than-5 ft clear passage on the opposite side.
    hazard_plan = ((1, "barrel", .54), (2, "pothole", .43),
                   (leg_count, "pothole", .39))
    if unlined_leg != 4:
        hazard_plan += ((4, "barrel", .52),)
    for leg, kind, nominal_fraction in hazard_plan:
        segment = next(p for p in segments if p["kind"] == "straight" and p["index"] == leg)
        fraction = nominal_fraction + rng.uniform(-.10, .10)
        station = segment["s0"] + fraction * (segment["s1"] - segment["s0"])
        x, y, yaw = point_at(path, station)
        lateral = rng.choice((-1, 1)) * rng.uniform(.78, .95)
        radius = .3048 if kind == "pothole" else rng.uniform(.25, .29)
        x -= lateral * math.sin(yaw)
        y += lateral * math.cos(yaw)
        gap = half_width + abs(lateral) - radius - tape_width / 2
        assert gap >= 1.524
        hazards.append({"kind": kind, "x_m": x, "y_m": y, "radius_m": radius,
                        "height_m": .85 if kind == "barrel" else 0.0,
                        "open_gap_m": gap, "station_m": station})
    # A barrel in open terrain is intentionally away from the centerline and target discs.
    open_station = unlined_start + .51 * (unlined_end - unlined_start)
    x, y, yaw = point_at(path, open_station)
    lateral = rng.choice((-1, 1)) * rng.uniform(1.05, 1.25)
    hazards.append({"kind": "barrel", "x_m": x - lateral * math.sin(yaw),
                    "y_m": y + lateral * math.cos(yaw), "radius_m": .28,
                    "height_m": .85, "open_gap_m": None, "station_m": open_station})
    # Ramp lies on a long marked straight, away from the painted pothole.
    ramp_leg = next(p for p in segments if p["kind"] == "straight" and p["index"] == 5)
    ramp_s = ramp_leg["s0"] + .59 * (ramp_leg["s1"] - ramp_leg["s0"])
    assert ramp_s + 6.6 < ramp_leg["s1"] - .5
    ramp_x, ramp_y, ramp_yaw = point_at(path, ramp_s)
    ramp = {"start_x_m": ramp_x, "y_m": ramp_y, "yaw_rad": ramp_yaw,
            "up_length_m": 2.8, "plateau_length_m": 1.0, "down_length_m": 2.8,
            "height_m": .28, "width_m": 2 * half_width + .3, "station_m": ramp_s}
    return {"schema": "igvc-course-truth-v1", "seed": seed, "world_name": "course",
            "frame": {"world": "ENU", "x": "east", "y": "north", "z": "up",
                      "origin_lat_deg": ORIGIN_LAT, "origin_lon_deg": ORIGIN_LON, "origin_alt_m": 0.0},
            "bounds_m": {"x_min": -5.6, "x_max": 30.976,
                         "y_min": -3.2 if handedness == 1 else -27.28,
                         "y_max": 27.28 if handedness == 1 else 3.2},
            "robot_start": {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0, "ground_z_m": 0.0},
            "robot_footprint_m": {"length": ROBOT_LENGTH, "width": ROBOT_WIDTH},
            "centerline_length_m": LENGTH, "centerline": path, "segments": segments,
            "leg_count": leg_count, "handedness": handedness, "unlined_leg": unlined_leg,
            "lane_rail_center_width_m": 2 * half_width, "tape_width_m": tape_width,
            "minimum_interlane_clear_gap_m": min_interlane_gap,
            "unlined_station_interval_m": [unlined_start, unlined_end],
            "targets": targets, "hazards": hazards, "ramp": ramp,
            "finish": {"station_m": LENGTH, "x_m": path[-1][1], "y_m": path[-1][2], "radius_m": 1.0}}


def gps_from_xy(x, y):
    lat = ORIGIN_LAT + math.degrees(y / EARTH_RADIUS)
    lon = ORIGIN_LON + math.degrees(x / (EARTH_RADIUS * math.cos(math.radians(ORIGIN_LAT))))
    return lat, lon


def mission(truth):
    targets = []
    for target in truth["targets"]:
        lat, lon = gps_from_xy(target["x_m"], target["y_m"])
        targets.append({"order": target["order"], "latitude_deg": lat,
                        "longitude_deg": lon, "altitude_m": 0.0, "radius_m": TARGET_RADIUS})
    return {"schema": "igvc-course-mission-v1",
            "frame": {"world": "ENU", "origin_lat_deg": ORIGIN_LAT,
                      "origin_lon_deg": ORIGIN_LON, "origin_alt_m": 0.0}, "targets": targets}


def material(name, rgba):
    return f'<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>'


def box_model(name, x, y, z, lx, ly, lz, yaw=0, pitch=0, color="1 1 1 1", collision=False):
    geometry = f'<geometry><box><size>{lx:.5f} {ly:.5f} {lz:.5f}</size></box></geometry>'
    visual = f'<visual name="visual">{geometry}{material(name, color)}</visual>'
    collide = f'<collision name="collision">{geometry}</collision>' if collision else ''
    return (f'<model name="{escape(name)}"><static>true</static>'
            f'<pose>{x:.5f} {y:.5f} {z:.5f} 0 {pitch:.8f} {yaw:.8f}</pose>'
            f'<link name="link">{visual}{collide}</link></model>')


def cylinder_model(name, x, y, z, radius, height, color, collision):
    geometry = f'<geometry><cylinder><radius>{radius:.5f}</radius><length>{height:.5f}</length></cylinder></geometry>'
    collide = f'<collision name="collision">{geometry}</collision>' if collision else ''
    return (f'<model name="{name}"><static>true</static><pose>{x:.5f} {y:.5f} {z:.5f} 0 0 0</pose>'
            f'<link name="link"><visual name="visual">{geometry}{material(name, color)}</visual>{collide}</link></model>')


def paint_visual(name, x0, y0, x1, y1, width, z=.012):
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    yaw = math.atan2(y1 - y0, x1 - x0)
    length = math.hypot(x1 - x0, y1 - y0) + .025
    return (f'<visual name="{name}"><pose>{x:.5f} {y:.5f} {z:.5f} 0 0 {yaw:.8f}</pose>'
            f'<geometry><box><size>{length:.5f} {width:.5f} .008</size></box></geometry>'
            f'{material(name, "0.95 0.95 0.92 1")}</visual>')


def visible_paint_segments(path, unlined_a, unlined_b):
    """Clip rail pieces exactly at the unlined entrance and exit."""
    for a, b in zip(path, path[1:]):
        cuts = [a[0], b[0]] + [s for s in (unlined_a, unlined_b) if a[0] < s < b[0]]
        cuts.sort()
        dx, dy = b[1]-a[1], b[2]-a[2]
        norm = math.hypot(dx, dy)
        nx, ny = -dy/norm, dx/norm
        for s0, s1 in zip(cuts, cuts[1:]):
            midpoint = (s0+s1)/2
            if unlined_a <= midpoint <= unlined_b:
                continue
            u0, u1 = (s0-a[0])/(b[0]-a[0]), (s1-a[0])/(b[0]-a[0])
            yield midpoint, a[1]+u0*dx, a[2]+u0*dy, a[1]+u1*dx, a[2]+u1*dy, nx, ny


def world_sdf(truth):
    parts = ['<?xml version="1.0" encoding="utf-8"?>', '<sdf version="1.9"><world name="course">',
             '<gravity>0 0 -9.81</gravity>',
             '<physics name="physics" type="ignored"><max_step_size>0.002</max_step_size><real_time_factor>1</real_time_factor></physics>',
             '<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>',
             '<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>',
             '<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>',
             '<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>',
             '<scene><ambient>0.48 0.48 0.48 1</ambient><background>0.7 0.8 0.95 1</background><shadows>true</shadows></scene>',
             '<light name="sun" type="directional"><pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><direction>-0.6 0.1 -0.75</direction><cast_shadows>true</cast_shadows></light>',
             '<spherical_coordinates><surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation>'
             f'<latitude_deg>{ORIGIN_LAT}</latitude_deg><longitude_deg>{ORIGIN_LON}</longitude_deg>'
             '<elevation>0</elevation><heading_deg>0</heading_deg></spherical_coordinates>',
             box_model('ground', 13, 12 * truth['handedness'], -.05, 48, 40, .1,
                       color="0.28 0.31 0.28 1", collision=True)]
    half_width = truth["lane_rail_center_width_m"] / 2
    tape = truth["tape_width_m"]
    unlined_a, unlined_b = truth["unlined_station_interval_m"]
    path = truth["centerline"]
    # Both painted rails disappear in no man's land. One rail has periodic dashes.
    count = 0
    paint_visuals = []
    for midpoint, ax, ay, bx, by, nx, ny in visible_paint_segments(path, unlined_a, unlined_b):
        for side in (-1, 1):
            near_transition = unlined_a-3 <= midpoint <= unlined_b+3
            if side == 1 and not near_transition and int(midpoint / 2.2) % 4 == 3:
                continue
            x0, y0 = ax + side * half_width * nx, ay + side * half_width * ny
            x1, y1 = bx + side * half_width * nx, by + side * half_width * ny
            count += 1
            paint_visuals.append(paint_visual(f'paint_{count}', x0, y0, x1, y1, tape))
    _, finish_x, finish_y = path[-1]
    _, _, finish_yaw = point_at(path, path[-1][0]-.05)
    nx, ny = -math.sin(finish_yaw), math.cos(finish_yaw)
    paint_visuals.append(paint_visual('finish_stripe',
                                      finish_x-half_width*nx, finish_y-half_width*ny,
                                      finish_x+half_width*nx, finish_y+half_width*ny,
                                      .10))
    parts.append('<model name="course_paint"><static>true</static><link name="paint">'
                 + ''.join(paint_visuals) + '</link></model>')
    for i, hazard in enumerate(truth["hazards"], 1):
        x, y, radius = hazard["x_m"], hazard["y_m"], hazard["radius_m"]
        if hazard["kind"] == "barrel":
            parts.append(cylinder_model(f'barrel_{i}', x, y, hazard["height_m"] / 2,
                                        radius, hazard["height_m"], "0.85 0.26 0.035 1", True))
            # White reflective rings are visible from the camera.
            for j, z in enumerate((.29, .61), 1):
                parts.append(cylinder_model(f'barrel_{i}_reflector_{j}', x, y, z,
                                            radius + .003, .07, "0.95 0.95 0.88 1", False))
        elif hazard["kind"] == "marker_drum":
            # Plain, colored outer markers visible in winning footage.
            parts.append(cylinder_model(f'marker_drum_{i}', x, y, hazard["height_m"]/2,
                                        radius, hazard["height_m"], hazard["color_rgba"], True))
        elif hazard["kind"] in ("barricade", "cone"):
            from historical_props import model_xml
            parts.append(model_xml(hazard, i))
        else:
            parts.append(cylinder_model(f'pothole_{i}', x, y, .006, radius, .005,
                                        "0.95 0.95 0.92 1", False))
    # Collision-carrying tilted boxes create a true 10% grade and traversable contact surface.
    ramp = truth["ramp"]
    x0, y0, yaw = ramp["start_x_m"], ramp["y_m"], ramp["yaw_rad"]
    up, flat, down, h, width = (ramp[k] for k in ("up_length_m", "plateau_length_m", "down_length_m", "height_m", "width_m"))
    direction = math.cos(yaw)
    slope = math.atan2(h, up)
    for name, offset, length, z, pitch in (
        ('up', up / 2, up / math.cos(slope), h / 2 - .04, -slope),
        ('flat', up + flat / 2, flat, h - .04, 0),
        ('down', up + flat + down / 2, down / math.cos(slope), h / 2 - .04, slope)):
        parts.append(box_model('ramp_' + name, x0 + direction * offset, y0, z,
                               length, width, .08, yaw=yaw, pitch=pitch,
                               color=ramp.get("color_rgba","0.36 0.38 0.37 1"), collision=True))
        if ramp.get('unmarked'):
            continue
        for side in (-1, 1):
            parts.append(box_model(f'ramp_{name}_paint_{side}', x0 + direction * offset,
                                   y0 + side * half_width, z + .047,
                                   length, tape, .007, yaw=yaw, pitch=pitch,
                                   color="0.95 0.95 0.92 1"))
    parts.append('<!-- ROBOT -->')
    parts.append('</world></sdf>')
    return '\n'.join(parts) + '\n'


def svg_overview(truth):
    # A QA visualization of generated truth, never a controller input.
    path = truth["centerline"]
    scale = 20
    y_max = truth['bounds_m']['y_max']
    x_min = truth['bounds_m']['x_min']
    def xy(x, y):
        return f'{(x - x_min) * scale:.1f},{(y_max - y) * scale:.1f}'
    poly = ' '.join(xy(p[1], p[2]) for p in path)
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 732 610" width="732" height="610">',
             '<rect width="732" height="610" fill="#536a50"/>',
             f'<polyline points="{poly}" fill="none" stroke="#454b48" stroke-width="{truth["lane_rail_center_width_m"]*scale+8:.1f}" stroke-linecap="round" stroke-linejoin="round"/>']
    unlined_a, unlined_b = truth['unlined_station_interval_m']
    half_width = truth['lane_rail_center_width_m']/2
    for midpoint,ax,ay,bx,by,nx,ny in visible_paint_segments(path,unlined_a,unlined_b):
        for side in (-1,1):
            near_transition=unlined_a-3 <= midpoint <= unlined_b+3
            if side == 1 and not near_transition and int(midpoint/2.2)%4 == 3:
                continue
            x0,y0=xy(ax+side*half_width*nx,ay+side*half_width*ny).split(',')
            x1,y1=xy(bx+side*half_width*nx,by+side*half_width*ny).split(',')
            items.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#f1f1e8" stroke-width="2"/>')
    for hazard in truth['hazards']:
        color = '#df6018' if hazard['kind'] == 'barrel' else '#f4f4ec'
        items.append(f'<circle cx="{(hazard["x_m"]-x_min)*scale:.1f}" cy="{(y_max-hazard["y_m"])*scale:.1f}" r="{hazard["radius_m"]*scale:.1f}" fill="{color}"/>')
    for target in truth['targets']:
        px, py = xy(target['x_m'], target['y_m']).split(',')
        items.append(f'<circle cx="{px}" cy="{py}" r="{scale}" fill="none" stroke="#3ec5ff" stroke-width="2"/><text x="{float(px)+7:.1f}" y="{float(py)-7:.1f}" fill="white" font-size="14">{target["order"]}</text>')
    for label, x, y in [('START', 0, 0), ('FINISH', path[-1][1], path[-1][2])]:
        px, py = xy(x, y).split(',')
        items.append(f'<text x="{float(px)+5:.1f}" y="{float(py)-8:.1f}" fill="white" font-size="13">{label}</text>')
    items.append('</svg>')
    return '\n'.join(items) + '\n'


def read_trace(path):
    if path.suffix.lower() == '.json':
        data = json.loads(path.read_text())
        rows = data['samples'] if isinstance(data, dict) else data
    else:
        with path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
    result = []
    for row in rows:
        # Extra judge columns are permitted; optional z and contact strengthen ramp evidence.
        result.append((*(float(row[k]) for k in ('t', 'x', 'y', 'yaw')),
                       float(row['z']) if row.get('z') not in (None, '') else None,
                       str(row.get('ground_contact', row.get('ramp_contact', ''))).lower()
                       in ('1', 'true', 'yes')))
    if not result or any(b[0] <= a[0] for a, b in zip(result, result[1:])):
        raise ValueError('Trace must contain time-increasing t,x,y,yaw samples')
    return result


def nearest_route(path, x, y):
    # Exact nearest point on sampled polyline, no third-party geometry dependency.
    best = (float('inf'), 0.0, 0.0)
    for a, b in zip(path, path[1:]):
        dx, dy = b[1] - a[1], b[2] - a[2]
        u = max(0.0, min(1.0, ((x-a[1])*dx + (y-a[2])*dy) / (dx*dx + dy*dy)))
        ex, ey = x - (a[1] + u*dx), y - (a[2] + u*dy)
        distance = math.hypot(ex, ey)
        if distance < best[0]:
            best = (distance, a[0] + u*(b[0]-a[0]), (dx*ey-dy*ex)/math.hypot(dx,dy))
    return best


def footprint(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c*dx - s*dy, y + s*dx + c*dy)
            for dx in (-ROBOT_LENGTH/2, ROBOT_LENGTH/2)
            for dy in (-ROBOT_WIDTH/2, ROBOT_WIDTH/2)]


def distance_circle_to_rectangle(cx, cy, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = cx-x, cy-y
    local_x, local_y = c*dx+s*dy, -s*dx+c*dy
    return math.hypot(max(abs(local_x)-ROBOT_LENGTH/2, 0), max(abs(local_y)-ROBOT_WIDTH/2, 0))


def hazard_overlap(hazard, x, y, yaw):
    if hazard['kind'] in ('cone', 'barricade'):
        from historical_props import overlaps_robot
        return overlaps_robot(hazard, x, y, yaw, ROBOT_LENGTH, ROBOT_WIDTH)
    return distance_circle_to_rectangle(hazard['x_m'], hazard['y_m'], x, y, yaw) <= hazard['radius_m']


def score(truth, samples):
    """Judge a simulator-truth trace without providing any truth to navigation."""
    samples = [tuple(s[:4]) + (s[4] if len(s) > 4 else None,
                              bool(s[5]) if len(s) > 5 else False) for s in samples]
    if not samples or any(b[0] <= a[0] for a, b in zip(samples, samples[1:])):
        raise ValueError('Trace must have strictly increasing timestamps')
    path = truth['centerline']
    route_length = path[-1][0]
    unlined_a, unlined_b = truth['unlined_station_interval_m']
    from field_curves import width_at
    tape_half = truth['tape_width_m'] / 2
    targets = truth['targets']
    from unordered_inner import UnorderedInnerVisits
    target_visits = UnorderedInnerVisits(targets, TARGET_RADIUS)
    hit_times = target_visits.hit_times
    next_target = 0
    visited_bins = set()
    violations = []
    active = set()
    max_speed = 0.0
    finish_time = None
    distance_to_finish = None
    first_44ft_time = None
    wrong_way_events = 0
    previous_station = None
    previous_route_time = None
    ramp = truth['ramp']
    ramp_start = ramp['station_m']
    ramp_end = ramp_start + sum(ramp[k] for k in ('up_length_m', 'plateau_length_m', 'down_length_m'))
    ramp_before = False
    ramp_after = False
    ramp_contact = False
    ramp_peak_z = None
    baseline_z = samples[0][4]
    expanded = [samples[0]]
    for a, b in zip(samples, samples[1:]):
        d = math.hypot(b[1]-a[1], b[2]-a[2])
        dt = b[0]-a[0]
        angle = math.atan2(math.sin(b[3]-a[3]), math.cos(b[3]-a[3]))
        steps = max(1, math.ceil(d/.15), math.ceil(abs(angle)/math.radians(5)), math.ceil(dt/.25))
        for j in range(1, steps+1):
            u = j/steps
            z = a[4]+u*(b[4]-a[4]) if a[4] is not None and b[4] is not None else None
            expanded.append((a[0]+u*dt, a[1]+u*(b[1]-a[1]), a[2]+u*(b[2]-a[2]),
                             a[3]+u*angle, z, a[5] or b[5]))
    fx, fy = truth['finish']['x_m'], truth['finish']['y_m']
    _, _, fyaw = point_at(path, route_length - .05)
    fc, fs = math.cos(fyaw), math.sin(fyaw)
    last_before_plane = None
    previous_xy = None
    previous_sample_time = None
    traversed_distance = 0.0
    evaluated_samples = 0
    for t, x, y, yaw, z, contact in expanded:
        evaluated_samples += 1
        if previous_xy is not None:
            step_distance = math.hypot(x-previous_xy[0], y-previous_xy[1])
            traversed_distance += step_distance
            max_speed = max(max_speed, step_distance/(t-previous_sample_time))
        previous_xy = (x,y)
        previous_sample_time = t
        route_d, station, _ = nearest_route(path, x, y)
        lane_half=width_at(truth,station)/2
        if route_d <= lane_half + .5:
            visited_bins.add(min(int(station/2), int(route_length/2)))
        if previous_station is not None and station < previous_station - .8 and route_d < lane_half + .5:
            wrong_way_events += 1
        if first_44ft_time is None and station >= 13.4112 and route_d < lane_half + .5:
            crossing_t = t
            if previous_station is not None and previous_station < 13.4112 < station:
                u = (13.4112-previous_station)/(station-previous_station)
                crossing_t = previous_route_time + u*(t-previous_route_time)
            first_44ft_time = crossing_t - samples[0][0]
        previous_station, previous_route_time = station, t
        target_visits.update(t, x, y)
        next_target = target_visits.count
        if station <= ramp_start - .25:
            ramp_before = True
        if station >= ramp_end + .25:
            ramp_after = True
        if ramp_start <= station <= ramp_end:
            if z is not None:
                ramp_peak_z = z if ramp_peak_z is None else max(ramp_peak_z,z)
            if contact:
                ramp_contact = True
        along = (x-fx)*fc + (y-fy)*fs
        lateral = abs(-(x-fx)*fs + (y-fy)*fc)
        if along < -1e-5:
            last_before_plane = (t, along, traversed_distance, x, y, yaw, z)
        if (finish_time is None and last_before_plane is not None and along > 1e-5
                and next_target == len(targets) and station >= route_length - .5
                and lateral <= width_at(truth,route_length)/2 + .2):
            before_t, before_along, before_distance, before_x, before_y, before_yaw, before_z = last_before_plane
            u = -before_along / (along-before_along)
            finish_time = before_t + u*(t-before_t)
            distance_to_finish = before_distance + u*(traversed_distance-before_distance)
            x, y = before_x+u*(x-before_x), before_y+u*(y-before_y)
            yaw = before_yaw+u*math.atan2(math.sin(yaw-before_yaw), math.cos(yaw-before_yaw))
            z = before_z+u*(z-before_z) if before_z is not None and z is not None else None
            t = finish_time
            traversed_distance = distance_to_finish
            route_d, station, _ = nearest_route(path, x, y)
        current = set()
        if station < unlined_a or station > unlined_b:
            for px, py in footprint(x, y, yaw):
                _, corner_station, signed = nearest_route(path, px, py)
                if (corner_station < unlined_a or corner_station > unlined_b) and abs(signed) >= width_at(truth,corner_station)/2-tape_half:
                    current.add('lane_line')
                    break
        for i, hazard in enumerate(truth['hazards'], 1):
            if hazard_overlap(hazard, x, y, yaw):
                current.add(f'{hazard["kind"]}_{i}')
        for kind in sorted(current-active):
            violations.append({'kind': kind, 't_s': round(t, 3), 'x_m': round(x, 3), 'y_m': round(y, 3)})
        active = current
        if finish_time is not None:
            break
    raw_elapsed = samples[-1][0]-samples[0][0]
    elapsed = (finish_time-samples[0][0]) if finish_time is not None else raw_elapsed
    scored_time = elapsed
    first_speed = 13.4112/first_44ft_time if first_44ft_time and first_44ft_time > 0 else None
    mean_speed = traversed_distance/scored_time if scored_time else 0.0
    ramp_gain = ramp_peak_z-baseline_z if ramp_peak_z is not None and baseline_z is not None else None
    ramp_verified = ramp_before and ramp_after and ramp_contact and ramp_gain is not None and ramp_gain >= .20
    coverage = len(visited_bins)/(int(route_length/2)+1)
    kinds = ['lane_line', 'barrel', 'pothole']
    present = {h['kind'] for h in truth['hazards']}
    kinds.extend(sorted(present - {'barrel', 'pothole'}))
    counts = {kind: sum(v['kind'].startswith(kind) for v in violations)
              for kind in kinds}
    speed_ok = (first_44ft_time is not None and first_44ft_time <= 30.0
                and first_speed is not None and first_speed > .44704
                and mean_speed > .44704 and max_speed <= MAX_SPEED_MPS)
    deadline_ok = finish_time is not None and elapsed <= MAX_TIME_S
    clean_pass = (finish_time is not None and next_target == 4 and coverage >= .95
                  and not any(counts.values()) and wrong_way_events == 0
                  and ramp_verified and speed_ok and deadline_ok)
    return {'schema': 'igvc-course-score-v3-unordered-inner', 'seed': truth['seed'],
            'clean_pass': clean_pass, 'complete': finish_time is not None,
            'finish_time_s': finish_time, 'target_hit_times_s': hit_times, 'targets_hit': next_target,
            'elapsed_s': elapsed, 'raw_trace_elapsed_s': raw_elapsed,
            'distance_traveled_m': traversed_distance,
            'distance_to_finish_m': distance_to_finish,
            'first_44ft_time_s': first_44ft_time, 'first_44ft_speed_mps': first_speed,
            'mean_speed_mps': mean_speed, 'max_speed_mps': max_speed, 'speed_rule_pass': speed_ok,
            'deadline_pass': deadline_ok,
            'route_coverage_fraction': coverage, 'wrong_way_events': wrong_way_events,
            'ramp_traversed': ramp_before and ramp_after, 'ramp_contact_observed': ramp_contact,
            'ramp_elevation_gain_m': ramp_gain, 'ramp_verified': ramp_verified,
            'violation_events': violations, 'violation_counts': counts,
            'trace_samples': len(samples), 'interpolated_samples': len(expanded),
            'evaluated_samples': evaluated_samples}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path)
    sub = parser.add_subparsers(dest='command')
    scorer = sub.add_parser('score', help='Score a simulator-only ground-truth trace')
    scorer.add_argument('--truth', required=True, type=Path)
    scorer.add_argument('--trace', required=True, type=Path)
    scorer.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'score':
        result = score(json.loads(args.truth.read_text()), read_trace(args.trace))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))
        return
    if args.seed is None or args.output is None:
        parser.error('generation requires --seed and --output')
    truth = make_course(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'truth.json').write_text(json.dumps(truth, indent=2)+'\n')
    (args.output/'mission.json').write_text(json.dumps(mission(truth), indent=2)+'\n')
    (args.output/'world.sdf').write_text(world_sdf(truth))
    (args.output/'overview.svg').write_text(svg_overview(truth))
    print(f'seed={args.seed} length={LENGTH:.3f}m output={args.output}')


if __name__ == '__main__':
    main()
