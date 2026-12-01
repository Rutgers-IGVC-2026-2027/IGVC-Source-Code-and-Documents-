"""Onboard-only re-entry handoff regression tests."""

import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiment"))

from reentry import ReentrySelector


MISSION = [(3.6049, -10.8702), (8.9629, -11.8775),
           (14.6904, -10.9191), (19.4941, -11.9329)]


def memory(conf=.74, heading=.07, target=-.96):
    return dict(lane_confidence=conf, lane_heading=heading,
                lane_offset_m=target - 2.2 * math.tan(heading),
                corridor_target_y_m=target, corridor_confidence=conf,
                lane_width_m=3.5, hazards=[],
                scan_free_distance_m={"center": 20, "left": 20, "right": 20})


class ReentryTest(unittest.TestCase):
    def test_seed_2_oblique_memory_is_vetoed_and_turns_in_place(self):
        selector = ReentrySelector(MISSION)
        decision = selector.update(
            112.01, 19.9709, -12.3465, -1.0197, {}, memory(),
            {"live_support": [1.88, 2.00]}, goal_index=4, camera_stamp=111.97)
        self.assertFalse(decision.lane_confirmed)
        self.assertEqual(decision.perception["lane_confidence"], 0)
        self.assertEqual(decision.speed_cap_mps, 0)
        self.assertGreater(decision.turn_rate_radps, 0)

    def test_neighboring_corridor_center_is_rejected(self):
        selector = ReentrySelector(MISSION)
        for t, x in [(1.0, 19.6), (1.2, 19.8), (1.4, 20.0)]:
            decision = selector.update(
                t, x, -11.95, -0.21, {}, memory(0.9, 0.0, 2.7),
                {"live_support": [3, 3]}, goal_index=4, camera_stamp=t)
            self.assertFalse(decision.lane_confirmed)

    def test_compatible_fresh_rails_require_independent_motion(self):
        selector = ReentrySelector(MISSION)
        for t, x, stamp in [(1.0, 19.65, 1.0), (1.07, 19.65, 1.0)]:
            decision = selector.update(
                t, x, -11.95, -0.21, {}, memory(.8, .02, .10),
                {"live_support": [1.4, 1.3]}, goal_index=4, camera_stamp=stamp)
            self.assertFalse(decision.lane_confirmed)
        decision = selector.update(
            1.22, 19.87, -12.00, -0.20, {}, memory(.8, .01, .08),
            {"live_support": [1.6, 1.5]}, goal_index=4, camera_stamp=1.22)
        self.assertTrue(decision.lane_confirmed)
        self.assertFalse(decision.handoff_complete)
        self.assertGreater(decision.perception["lane_confidence"], .65)

    def test_forward_lock_hands_off_later_hairpin_without_veto(self):
        selector = ReentrySelector(MISSION)
        for t, x in [(1.0, 19.65), (1.22, 19.87), (1.47, 20.12)]:
            decision = selector.update(
                t, x, -11.95 - .2 * (x - 19.65), -.21, {},
                memory(.8, .01, .08), {"live_support": [1.7, 1.6]},
                goal_index=4, camera_stamp=t)
        self.assertTrue(decision.handoff_complete)
        curved = memory(.9, 1.0, 1.4)
        later = selector.update(8.0, 25.0, -12.5, 1.6, {}, curved, {},
                                goal_index=4, camera_stamp=8.0)
        self.assertTrue(later.handoff_complete)
        self.assertEqual(later.perception, curved)
        self.assertIsNone(later.speed_cap_mps)

    def test_seed_2_cohort_cannot_false_lock(self):
        selector = ReentrySelector(MISSION)
        samples = [
            (112.01, 19.97, -12.35, -1.02, .74, .07, -.96, [1.88, 2.00]),
            (112.56, 20.01, -12.03, -1.00, .80, .90, -.59, [0.0, 5.12]),
            (113.04, 20.15, -12.83, -1.07, .79, .97, .28, [0.0, 5.52]),
            (116.51, 22.06, -14.42, .16, .93, -.46, 2.0, [6.0, 6.2]),
        ]
        for t, x, y, yaw, confidence, heading, target, support in samples:
            decision = selector.update(
                t, x, y, yaw, {}, memory(confidence, heading, target),
                {"live_support": support}, goal_index=4, camera_stamp=t - .04)
            self.assertFalse(decision.lane_confirmed)
            self.assertFalse(decision.handoff_complete)

    def test_no_rails_has_bounded_forward_travel(self):
        selector = ReentrySelector(MISSION)
        first = selector.update(1, 19.6, -11.95, -.21, {}, memory(), {},
                                goal_index=4, camera_stamp=1)
        self.assertGreater(first.speed_cap_mps, 0)
        far = selector.update(6, 22.8, -12.60, -.21, {}, memory(), {},
                              goal_index=4, camera_stamp=6)
        self.assertEqual(far.speed_cap_mps, 0)
        self.assertFalse(far.lane_confirmed)

    def test_non_reentry_and_armed_finish_pass_through(self):
        selector = ReentrySelector(MISSION)
        p = memory()
        before = selector.update(1, 0, 0, 0, {}, p, {}, goal_index=3)
        self.assertEqual(before.perception, p)
        armed = selector.update(2, 20, -12, -.21, {}, p, {},
                                goal_index=4, finish_armed=True)
        self.assertEqual(armed.perception, p)

    def test_frozen_camera_cannot_confirm_rails(self):
        selector = ReentrySelector(MISSION)
        first = selector.update(1.0, 19.65, -11.95, -.21, {},
                                memory(.8, .02, .10), {"live_support": [2, 2]},
                                goal_index=4, camera_stamp=1.0)
        self.assertFalse(first.lane_confirmed)
        stale = selector.update(1.4, 19.9, -12.0, -.21, {},
                                memory(.8, .02, .10), {"live_support": [2, 2]},
                                goal_index=4, camera_stamp=1.0)
        self.assertFalse(stale.lane_confirmed)
        self.assertEqual(stale.perception["lane_confidence"], 0)


if __name__ == "__main__":
    unittest.main()
