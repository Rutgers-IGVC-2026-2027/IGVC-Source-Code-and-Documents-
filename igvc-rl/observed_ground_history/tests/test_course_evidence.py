import copy

import course
import numpy as np
import pytest
from diagram_field import make_field, rails
from diagram_render import _paint
from judge_run import course_outcomes


@pytest.mark.parametrize('profile', ['reference', 'schematic', 'historical'])
@pytest.mark.parametrize('seed', [10, 11])
def test_published_layout_and_counterexamples(profile, seed):
    truth = make_field(seed, profile)
    start, end = truth['unlined_station_interval_m']
    ramp = truth['ramp']
    if profile == 'historical':
        assert start < ramp['station_m'] < ramp['station_m'] + 6.6 < end
        assert truth['field']['hazard_counts']['cone'] == 3
        assert truth['field']['hazard_counts']['barricade'] == 1
    else:
        assert ramp['station_m'] > end
    cert = truth['generation']['certificate']
    assert cert['swept_composite_clearance_lower_bound_m'] > 0 and cert['waypoint_discs_reached'] == 4
    assert truth['generation']['certificate']['certified_continuous_passage_m'] >= 1.524
    assert 480*.3048 <= truth['centerline_length_m'] <= 520*.3048
    geometry = truth['diagram_geometry']
    span = np.asarray(geometry['conservative_physical_span_m'])
    nominal = np.array([120, 100]) * .3048  # 2027 AutoNav II.2, feet to metres
    assert span.shape == (2,) and np.all(np.isfinite(span) & (span > 0))
    np.testing.assert_allclose(geometry['nominal_site_span_m'], nominal)
    np.testing.assert_allclose(geometry['site_span_deviation_m'], span - nominal, atol=1e-12)
    assert geometry['within_nominal_site_envelope'] == np.all(span <= nominal)
    assert not geometry['within_nominal_site_envelope']
    assert geometry['site_span_deviation_m'][0] > 0
    paint = _paint(truth)
    names = {v.get('name') for v in paint.iter('visual')}
    assert not names & {'start_stripe','finish_stripe'}
    assert ('finish_tab_left' in names) == (profile == 'historical')
    dashed = copy.deepcopy(truth)
    dashed['field']['dashed_boundary'] = True
    assert len(list(_paint(dashed).iter('visual'))) < len(names)
    assert np.array_equal(rails(truth)[0], rails(dashed)[0])


def test_observed_crossing_independent_of_video_or_onboard_stop():
    gates = dict.fromkeys(('buffered_motion_only_allowed_inputs', 'mission_only_two_unordered_pairs',
                           'singleton_command_source', 'only_allowed_inputs', 'full_start',
                           'contact_clean_through_rear','full_body_sim_deadline'), True)
    gates.update(video=False, real_time=False)
    result = dict(targets_hit=4, speed_rule_pass=True, deadline_pass=True,
                  ramp_verified=True, violation_counts={'barrel': 0})
    tail = dict(full_body_crossing_t=139., clean=True)
    assert course_outcomes(result, gates, tail, {})['clean_navigation_finish']
    gates['only_allowed_inputs'] = False
    assert not course_outcomes(result, gates, tail, {})['clean_navigation_finish']
    assert course_outcomes(result, gates, tail, {})['full_body_crossing_observed']


def test_cone_and_barricade_contacts_reach_judge():
    from historical_props import dimensions
    for kind in ('cone','barricade'):
        hazard = dict(dimensions(kind), x_m=0., y_m=0., yaw_rad=.4)
        assert course.hazard_overlap(hazard, 0., 0., 0.)
        assert not course.hazard_overlap(hazard, 2., 2., 0.)
