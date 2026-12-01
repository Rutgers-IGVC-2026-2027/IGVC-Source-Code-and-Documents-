"""Historical prop geometry. Dimensions are modeling assumptions in metres."""
from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

_ASSETS = Path(__file__).resolve().parent / 'historical_props_assets'
_LIME = '0.65 1 0.015 1'
_WHITE = '0.95 0.95 0.91 1'
_ORANGE = '1 0.21 0.015 1'
_BLACK = '0.025 0.025 0.025 1'
_GRAY = '0.26 0.28 0.29 1'
_LEAN = math.atan2(.28, .91)


def dimensions(kind):
    """Fresh spec mapping in metres. Assumptions, not field measurements."""
    if kind == 'cone':
        return dict(kind=kind, height_m=.710, radius_m=math.hypot(.18, .18),
                    length_m=.360, width_m=.360, base_thickness_m=.040,
                    body_bottom_radius_m=.145, body_top_radius_m=.012)
    if kind == 'barricade':
        return dict(kind=kind, height_m=.950, radius_m=math.hypot(.45, .32),
                    length_m=.900, width_m=.640, board_height_m=.200,
                    board_thickness_m=.025, leg_width_m=.045,
                    leg_depth_m=.040, leg_lean_rad=_LEAN)
    raise ValueError(f'Unsupported historical prop kind: {kind!r}')


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return value


def _pose(hazard):
    spec = dimensions(hazard['kind'])
    for key in ('height_m', 'radius_m'):
        if key in hazard and abs(_finite(hazard[key], key) - spec[key]) > 1e-9:
            raise ValueError(f'{key} must match dimensions({hazard["kind"]!r}): {spec[key]}')
    return (_finite(hazard['x_m'], 'x_m'), _finite(hazard['y_m'], 'y_m'),
            _finite(hazard.get('yaw_rad', 0), 'yaw_rad'))


def _boxes(kind):
    """(name, center XYZ, size XYZ, roll, color); single source for scoring/SDF."""
    if kind == 'cone':
        return [('base', (0, 0, .020), (.360, .360, .040), 0, _BLACK)]
    dimensions(kind)  # reject unsupported kinds
    boxes = [('hinge', (0, 0, .930), (.900, .060, .040), 0, _GRAY)]
    for side in (-1, 1):
        roll = side * _LEAN
        suffix = 'front' if side == 1 else 'back'
        for xsign in (-1, 1):
            boxes.append((f'leg_{suffix}_{xsign+1}', (xsign*.405, side*.140, .475),
                          (.045, .040, math.hypot(.28, .91)), roll, _WHITE))
            boxes.append((f'foot_{suffix}_{xsign+1}', (xsign*.405, side*.280, .015),
                          (.090, .080, .030), 0, _BLACK))
        for name, z, height in [('board', .740, .200), ('lower_board', .280, .200)]:
            y = side * (.140 - (z-.475)*math.tan(_LEAN))
            boxes.append((f'{name}_{suffix}', (0, y, z), (.900, .025, height),
                          roll, _WHITE))
    return boxes


def _numbers(values):
    return ' '.join(f'{v:.12g}' for v in values)


def _mesh(name):
    path = _ASSETS / name
    if not path.is_file():
        raise FileNotFoundError(f'Copy historical_props_assets with module: {path}')
    return f'<mesh><uri>{escape(path.as_uri())}</uri></mesh>'


def _part(name, pose, geometry, color, collision=True):
    pose = _numbers(pose)
    material = (f'<material><ambient>{color}</ambient><diffuse>{color}</diffuse>'
                '<specular>0.08 0.08 0.08 1</specular></material>')
    result = (f'<visual name="{name}_visual"><pose>{pose}</pose>'
              f'<geometry>{geometry}</geometry>{material}</visual>')
    if collision:
        result += (f'<collision name="{name}_collision"><pose>{pose}</pose>'
                   f'<geometry>{geometry}</geometry></collision>')
    return result


def model_xml(hazard, index):
    """Return a static model fragment for an SDF 1.9 world (Gazebo Harmonic)."""
    x, y, yaw = _pose(hazard)
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError('index must be a nonnegative integer')
    kind = hazard['kind']
    parts = [f'<model name="historical_{kind}_{index}"><static>true</static>',
             f'<pose>{_numbers((x,y,0,0,0,yaw))}</pose><link name="body">']
    for name, center, size, roll, color in _boxes(kind):
        geometry = f'<box><size>{_numbers(size)}</size></box>'
        parts.append(_part(name, (*center,roll,0,0), geometry, color))
        if 'board_' in name:
            parts.append(_part(name+'_stripes', (*center,roll,0,0),
                               _mesh('barricade_stripes.obj'), _ORANGE, False))
    if kind == 'cone':
        parts.append(_part('taper', (0,0,0,0,0,0), _mesh('cone_taper.obj'), _LIME))
    parts.append('</link></model>')
    return ''.join(parts)


def _obb_overlap(ax, ay, angle, length, width, bx, by, bangle, blength, bwidth):
    au = (math.cos(angle), math.sin(angle))
    av = (-au[1], au[0])
    bu = (math.cos(bangle), math.sin(bangle))
    bv = (-bu[1], bu[0])
    dx, dy = bx-ax, by-ay
    for ux, uy in (au, av, bu, bv):
        separation = abs(dx*ux + dy*uy)
        extent = (length/2*abs(au[0]*ux+au[1]*uy) + width/2*abs(av[0]*ux+av[1]*uy)
                  + blength/2*abs(bu[0]*ux+bu[1]*uy) + bwidth/2*abs(bv[0]*ux+bv[1]*uy))
        if separation > extent + 1e-12:
            return False
    return True


def overlaps_robot(hazard, x, y, yaw, length, width):
    """Touch-inclusive exact union of projected component OBBs, not a circle.

    Elevated parts are projected: this intentionally follows planar course
    scoring; it does not assert a 3D robot of arbitrary height hits a board.
    """
    hx, hy, hyaw = _pose(hazard)
    x, y, yaw, length, width = [_finite(v, n) for v, n in
                              zip((x,y,yaw,length,width), ('x','y','yaw','length','width'))]
    if length <= 0 or width <= 0:
        raise ValueError('robot length and width must be positive')
    c, s = math.cos(hyaw), math.sin(hyaw)
    for _, (bx,by,_), (lx,ly,lz), roll, _ in _boxes(hazard['kind']):
        # Roll-only parts project exactly to rectangles in model XY.
        depth = abs(math.cos(roll))*ly + abs(math.sin(roll))*lz
        if _obb_overlap(x,y,yaw,length,width, hx+c*bx-s*by,hy+s*bx+c*by,hyaw,lx,depth):
            return True
    return False
