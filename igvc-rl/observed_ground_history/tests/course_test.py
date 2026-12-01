"""Small independent contract checks for the generated world and judge."""
import csv
import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import course


def ideal_trace(truth, speed=.8, beyond=True, contact=True):
    path = truth['centerline']
    ramp = truth['ramp']
    start = ramp['station_m']
    up, flat, down, height = (ramp[k] for k in
                              ('up_length_m', 'plateau_length_m', 'down_length_m', 'height_m'))
    samples = []
    for station, x, y in path:
        _, _, yaw = course.point_at(path, min(station + .1, course.LENGTH))
        u = station - start
        if u < 0 or u > up + flat + down:
            rise = 0
        elif u < up:
            rise = height * u / up
        elif u < up + flat:
            rise = height
        else:
            rise = height * (1-(u-up-flat)/down)
        samples.append((station/speed, x, y, yaw, .2+rise,
                        contact and 0 <= u <= up+flat+down))
    if beyond:
        x, y, yaw = course.point_at(path, course.LENGTH)
        samples.append(((course.LENGTH+.4)/speed, x+.4*math.cos(yaw),
                        y+.4*math.sin(yaw), yaw, .2, False))
    return samples


class CourseContract(unittest.TestCase):
    def setUp(self):
        self.truth = course.make_course(3)

    def test_generator_and_unchanged_mission_schema(self):
        variants = set()
        for seed in range(200):
            truth = course.make_course(seed)
            variants.add((truth['leg_count'], truth['handedness'], truth['unlined_leg']))
            self.assertAlmostEqual(truth['centerline'][-1][0], 152.4)
            bounds = truth['bounds_m']
            self.assertAlmostEqual(bounds['x_max']-bounds['x_min'], 36.576)
            self.assertAlmostEqual(bounds['y_max']-bounds['y_min'], 30.48)
            self.assertEqual(len(course.mission(truth)['targets']), 4)
            self.assertEqual(set(course.mission(truth)), {'schema', 'frame', 'targets'})
            self.assertTrue(all(h['open_gap_m'] is None or h['open_gap_m'] >= 1.524
                                for h in truth['hazards']))
        self.assertEqual(len(variants), 8)
        sdf = course.world_sdf(self.truth)
        self.assertEqual(sdf.count('<!-- ROBOT -->'), 1)
        self.assertEqual(ET.fromstring(sdf).find('world').attrib['name'], 'course')

    def test_clean_route_requires_ramp_evidence(self):
        result = course.score(self.truth, ideal_trace(self.truth))
        self.assertTrue(result['clean_pass'])
        self.assertEqual(result['targets_hit'], 4)
        self.assertTrue(result['ramp_verified'])
        no_contact = course.score(self.truth, ideal_trace(self.truth, contact=False))
        self.assertFalse(no_contact['clean_pass'])
        self.assertFalse(no_contact['ramp_verified'])

    def test_partial_endpoint_and_speed(self):
        trace = ideal_trace(self.truth)
        partial = course.score(self.truth, trace[:len(trace)//2])
        self.assertFalse(partial['complete'])
        endpoint = course.score(self.truth, trace[:-1])
        self.assertFalse(endpoint['complete'])
        slow = course.score(self.truth, ideal_trace(self.truth, speed=.3))
        self.assertTrue(slow['complete'])
        self.assertFalse(slow['speed_rule_pass'])
        self.assertFalse(slow['clean_pass'])
        too_fast = course.score(self.truth, ideal_trace(self.truth, speed=2.5))
        self.assertTrue(too_fast['complete'])
        self.assertFalse(too_fast['speed_rule_pass'])
        self.assertFalse(too_fast['clean_pass'])
        overdue = course.score(self.truth, ideal_trace(self.truth, speed=.4))
        self.assertTrue(overdue['complete'])
        self.assertFalse(overdue['deadline_pass'])
        self.assertFalse(overdue['clean_pass'])

    def test_scoring_stops_at_finish(self):
        trace = ideal_trace(self.truth)
        baseline = course.score(self.truth, trace)
        barrel = next(h for h in self.truth['hazards'] if h['kind']=='barrel')
        after = trace + [(trace[-1][0]+20,barrel['x_m'],barrel['y_m'],0,.2,False)]
        result = course.score(self.truth, after)
        self.assertEqual(result['violation_counts'], baseline['violation_counts'])
        self.assertEqual(result['route_coverage_fraction'], baseline['route_coverage_fraction'])
        self.assertAlmostEqual(result['distance_traveled_m'],baseline['distance_traveled_m'])
        self.assertAlmostEqual(result['elapsed_s'],baseline['elapsed_s'])
        self.assertGreater(result['raw_trace_elapsed_s'],result['elapsed_s'])

    def test_shortcut_reverse_and_collision(self):
        truth = self.truth
        route = ideal_trace(truth)
        reverse = course.score(truth, list(reversed([(300-t,x,y,yaw,z,c)
                                                    for t,x,y,yaw,z,c in route])))
        self.assertFalse(reverse['clean_pass'])
        # A direct target-to-target shortcut can find every goal but lacks course coverage.
        shortcuts = [route[0]]
        t = 10.0
        for target in truth['targets']:
            shortcuts.append((t,target['x_m'],target['y_m'],0,.2,False))
            t += 10
        x,y,yaw = course.point_at(truth['centerline'],course.LENGTH)
        shortcuts += [(t,x-0.2*math.cos(yaw),y-0.2*math.sin(yaw),yaw,.2,False),
                      (t+1,x+0.2*math.cos(yaw),y+0.2*math.sin(yaw),yaw,.2,False)]
        shortcut = course.score(truth, shortcuts)
        self.assertFalse(shortcut['clean_pass'])
        self.assertLess(shortcut['route_coverage_fraction'],.95)
        barrel = next(h for h in truth['hazards'] if h['kind']=='barrel')
        x,y=barrel['x_m'],barrel['y_m']
        collision = course.score(truth, [(0,x,y-1,math.pi/2),(2,x,y+1,math.pi/2)])
        self.assertGreater(collision['violation_counts']['barrel'],0)

    def test_score_cli_accepts_extra_judge_columns(self):
        trace = ideal_trace(self.truth)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            truth_file, trace_file, score_file = (root/name for name in
                                                  ('truth.json','trace.csv','score.json'))
            truth_file.write_text(json.dumps(self.truth))
            with trace_file.open('w',newline='') as handle:
                writer=csv.writer(handle)
                writer.writerow(('t','x','y','yaw','z','ground_contact','unused'))
                writer.writerows((*row, 'judge') for row in trace)
            parsed=course.read_trace(trace_file)
            result=course.score(json.loads(truth_file.read_text()),parsed)
            score_file.write_text(json.dumps(result))
            self.assertTrue(json.loads(score_file.read_text())['clean_pass'])


if __name__ == '__main__':
    unittest.main()
