"""Model-geometry contracts. These tests do not establish hardware validity."""
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import course
import generate_course
from diagram_field import make_field, rails, geometry_check, _layout
from diagram_render import _paint, render
from passage_geometry import footprint_boxes


@pytest.mark.parametrize('profile', ['2027', 'historical-2025-2026'])
@pytest.mark.parametrize('nml', ['straight', 'side-change'])
def test_repeatable_independent_paint(profile, nml):
    a=make_field(10,profile,obstacle_seed=1000,nml_case=nml)
    b=make_field(10,profile,obstacle_seed=1001,nml_case=nml)
    assert a==make_field(10,profile,obstacle_seed=1000,nml_case=nml)
    assert a['centerline']==b['centerline']
    assert a['lane_width_profile_m']==b['lane_width_profile_m']
    assert ET.tostring(_paint(a))==ET.tostring(_paint(b))
    assert a['hazards']!=b['hazards']
    cert=a['generation']['certificate']
    assert len(cert['footprint_parts'])==6
    assert cert['swept_composite_clearance_lower_bound_m']>0
    if nml=='side-change':
        witness=np.array(cert['witness_station_xy_offset_m'])
        lo,hi=a['unlined_station_interval_m']
        offsets=witness[(witness[:,0]>lo)&(witness[:,0]<hi),3]
        assert offsets.min()<0<offsets.max()


def test_rejection_is_retained(tmp_path,monkeypatch):
    def reject(*args,**kwargs):
        raise ValueError(json.dumps(dict(seed=123,attempts=[dict(status='rejected',reason='injected impassable layout')])) )
    monkeypatch.setattr(generate_course,'make_field',reject)
    with pytest.raises(ValueError):generate_course.generate(123,tmp_path/'rejected')
    receipt=json.loads((tmp_path/'rejected/rejection.json').read_text())
    assert receipt['seed']==123 and receipt['attempts'][0]['status']=='rejected'


def test_blocked_passage_is_rejected():
    truth=_layout(10,0,'reference')
    hazard=copy.deepcopy(truth['hazards'][0])
    x,y,_=course.point_at(truth['centerline'],15.)
    hazard.update(x_m=x,y_m=y,station_m=15.,lateral_m=0.,radius_m=5.)
    truth['hazards']=[hazard]
    with pytest.raises(ValueError):geometry_check(truth)


def test_historical_ramp_has_white_borders(tmp_path):
    truth=make_field(10,'historical')
    world=ET.fromstring(render(truth,10,tmp_path)).find('world')
    assert truth['field']['rules_edition']==2026
    for part in ('up','flat','down'):
        for side in (-1,1):
            model=world.find(f"model[@name='ramp_{part}_paint_{side}']")
            assert model is not None
            assert model.find('link/visual/material/diffuse').text=='0.95 0.95 0.92 1'


def test_footprint_matches_serialized_pilot():
    boxes=footprint_boxes()
    assert {r[0] for r in boxes}=={'chassis_collision','payload_collision','front_left_collision','front_right_collision','rear_left_collision','rear_right_collision'}
    assert max(y+w/2 for _,x,y,l,w in boxes)==pytest.approx(.37)
    assert min(y-w/2 for _,x,y,l,w in boxes)==pytest.approx(-.37)
