"""Focused finish-tail checks independent of the baseline course scorer."""
import copy
import math
import unittest

import course
import finish_tail


class FinishTailTest(unittest.TestCase):
    def setUp(self):
        self.truth=course.make_course(0)
        self.fx,self.fy=self.truth['finish']['x_m'],self.truth['finish']['y_m']
        _,_,self.heading=course.point_at(self.truth['centerline'],course.LENGTH-.05)
        self.c,self.s=math.cos(self.heading),math.sin(self.heading)

    def pose(self,t,along,lateral,yaw=0):
        return (t,self.fx+self.c*along-self.s*lateral,
                self.fy+self.s*along+self.c*lateral,self.heading+yaw)

    def test_clear_and_missing_rear(self):
        trace=[self.pose(10,0,0),self.pose(10.5,.2,0),self.pose(11,.7,0)]
        clear=finish_tail.evaluate(self.truth,trace,10)
        self.assertTrue(clear['clean'])
        self.assertIsNotNone(clear['full_body_crossing_t'])
        short=finish_tail.evaluate(self.truth,trace[:2],10)
        self.assertFalse(short['clean'])
        self.assertIsNone(short['full_body_crossing_t'])
        no_center=finish_tail.evaluate(self.truth,trace,None)
        self.assertFalse(no_center['clean'])

    def test_swept_yaw_grazes_rail_with_safe_endpoints(self):
        rail_limit=self.truth['lane_rail_center_width_m']/2-self.truth['tape_width_m']/2
        lateral=rail_limit-.50
        trace=[self.pose(10,0,lateral,0),
               self.pose(10.5,.2,lateral,math.pi/2),
               self.pose(11,.7,lateral,math.pi/2)]
        # At both raw endpoints, the final straight rail is clear. The
        # rectangle reaches farther sideways during the intervening turn.
        for pose in trace[:2]:
            corners=course.footprint(pose[1],pose[2],pose[3])
            self.assertLess(max(abs(-(x-self.fx)*self.s+(y-self.fy)*self.c)
                                for x,y in corners),rail_limit)
        result=finish_tail.evaluate(self.truth,trace,10)
        self.assertFalse(result['clean'])
        self.assertTrue(any(v['kind']=='lane_line' for v in result['violations']))
        self.assertIsNotNone(result['full_body_crossing_t'])

    def test_tail_obstacle_contact(self):
        truth=copy.deepcopy(self.truth)
        truth['hazards'][0]['x_m']=self.fx+self.c*.24
        truth['hazards'][0]['y_m']=self.fy+self.s*.24
        truth['hazards'][0]['radius_m']=.28
        trace=[self.pose(10,0,0),self.pose(11,.7,0)]
        result=finish_tail.evaluate(truth,trace,10)
        self.assertFalse(result['clean'])
        self.assertTrue(any(v['kind']=='barrel_1' for v in result['violations']))

    def test_obstacle_after_full_body_crossing_is_excluded(self):
        truth=copy.deepcopy(self.truth)
        truth['hazards'][0]['x_m']=self.fx+self.c*1.3
        truth['hazards'][0]['y_m']=self.fy+self.s*1.3
        truth['hazards'][0]['radius_m']=.28
        result=finish_tail.evaluate(truth,[self.pose(10,0,0),self.pose(12,1.2,0)],10)
        self.assertTrue(result['clean'])
        self.assertFalse(result['violations'])
        self.assertLess(result['full_body_crossing_t'],12)


if __name__=='__main__':
    unittest.main()
