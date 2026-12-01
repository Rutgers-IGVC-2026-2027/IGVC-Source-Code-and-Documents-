"""Geometry and conservative behavior checks for live onboard perception."""

import math
import unittest

import cv2  # noqa: F401; required by experiment.perception
import numpy as np

from experiment.perception import _ground_points, perceive


def render_ground(center=lambda x: 0 * x, pothole=None, pitch=0.0):
    """Independent planar paint fixture in the calibrated camera image."""
    h, w = 360, 640
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    x, y = _ground_points(uu, vv, w, h, pitch)
    image = np.full((h, w, 3), 110, dtype=np.uint8)
    image[x < 0] = 210
    c = center(x)
    paint = (x > .5) & (x < 9) & (
        (np.abs(y - c - 1.8) < .05) | (np.abs(y - c + 1.8) < .05))
    if pothole is not None:
        px, py = pothole
        paint |= (x - px) ** 2 + (y - py) ** 2 < .3048 ** 2
    image[paint] = 235
    return image


class LivePerceptionTests(unittest.TestCase):
    def test_straight_lane_and_pothole_are_separate(self):
        result = perceive(render_ground(pothole=(3, .5)), [], 0, 1)
        self.assertGreater(result["lane_confidence"], .75)
        self.assertAlmostEqual(result["lane_width_m"], 3.6, delta=.2)
        self.assertAlmostEqual(result["lane_heading"], 0, delta=.05)
        holes = [h for h in result["hazards"] if h["kind"] == "pothole"]
        self.assertEqual(len(holes), 1)
        self.assertAlmostEqual(holes[0]["x_m"], 3, delta=.2)
        self.assertAlmostEqual(holes[0]["y_m"], .5, delta=.2)
        self.assertLess(result["corridor_target_y_m"], 0)

    def test_diagonal_paint_fragment_is_not_a_pothole(self):
        h, w = 360, 640
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        x, y = _ground_points(uu, vv, w, h, 0)
        image = render_ground()
        slash = ((x > 3) & (x < 3.7) &
                 (np.abs(y - (x - 3.35)) < .035))
        image[slash] = 235
        result = perceive(image, [], 0, 1)
        self.assertEqual([h for h in result["hazards"] if h["kind"] == "pothole"], [])

    def test_curving_lane_and_grade_adjustment(self):
        image = render_ground(center=lambda x: .2 * x + .015 * x * x, pitch=.07)
        result = perceive(image, [], 0, 1, pitch=.07)
        self.assertGreater(result["lane_confidence"], .7)
        self.assertGreater(result["lane_heading"], .15)
        self.assertGreater(result["corridor_target_y_m"], .25)

    def test_unpainted_area_does_not_create_two_rails(self):
        result = perceive(np.full((360, 640, 3), 110, dtype=np.uint8), [], 0, 1)
        self.assertEqual(result["lane_confidence"], 0)
        self.assertIsNone(result["left_boundary_m"])
        self.assertIsNone(result["right_boundary_m"])

    def test_distant_only_rails_never_cast_missing_boundary(self):
        image = render_ground()
        h, w = image.shape[:2]
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        x, _ = _ground_points(uu, vv, w, h, 0)
        image[x < 5] = 110
        result = perceive(image, [], 0, 1)
        self.assertTrue(math.isfinite(result["corridor_target_y_m"]))
        self.assertTrue(math.isfinite(result["left_boundary_m"]))
        self.assertTrue(math.isfinite(result["right_boundary_m"]))
        self.assertLessEqual(result["lane_confidence"], .45)

    def test_scan_obstacle_and_left_sign(self):
        scan = np.full(640, np.inf)
        angle_min = -math.pi
        increment = 2 * math.pi / 640
        # Obstacle centered 0.3 rad to the robot's left.
        scan[337:363] = 2.0
        result = perceive(None, scan, angle_min, increment)
        obstacle = result["hazards"][0]
        self.assertEqual(obstacle["kind"], "obstacle")
        self.assertGreater(obstacle["y_m"], 0)
        self.assertAlmostEqual(result["scan_free_distance_m"]["left"], 2, delta=.01)
        self.assertEqual(result["lane_confidence"], 0)

    def test_single_curved_arc_gives_turn_cue_without_lane(self):
        h, w = 360, 640
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        x, y = _ground_points(uu, vv, w, h, 0)
        image = np.full((h, w, 3), 110, dtype=np.uint8)
        arc = -1.8 + .20 * (x - 2) ** 2
        image[(x > 2) & (x < 6) & (np.abs(y - arc) < .06)] = 235
        result = perceive(image, [], 0, 1)
        self.assertLess(result["lane_confidence"], .5)
        self.assertGreater(result["turn_cue_rad"], .3)
        self.assertGreater(result["turn_cue_confidence"], .2)

    def test_finish_stripe_touching_approach_rails(self):
        h, w = 360, 640
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        x, y = _ground_points(uu, vv, w, h, 0)
        image = np.full((h, w, 3), 110, dtype=np.uint8)
        rails = (x > .5) & (x < 4) & (
            (np.abs(y - 1.8) < .05) | (np.abs(y + 1.8) < .05))
        stripe = (np.abs(x - 4) < .09) & (np.abs(y) < 1.8)
        image[rails | stripe] = 235
        result = perceive(image, [], 0, 1)
        self.assertGreater(result["lane_confidence"], .5)
        self.assertGreater(result["finish_confidence"], .65)
        self.assertAlmostEqual(result["finish_distance_m"], 4, delta=.3)

    def test_rail_continuing_past_transverse_paint_is_not_finish(self):
        h, w = 360, 640
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        x, y = _ground_points(uu, vv, w, h, 0)
        image = render_ground()
        image[(np.abs(x - 4) < .09) & (np.abs(y) < 1.8)] = 235
        result = perceive(image, [], 0, 1)
        self.assertEqual(result["finish_confidence"], 0)
        self.assertIsNone(result["finish_distance_m"])

    def test_finish_stripe_reports_normal_and_lateral_midpoint(self):
        h, w = 360, 640
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        x, y = _ground_points(uu, vv, w, h, 0)
        image = np.full((h, w, 3), 110, dtype=np.uint8)
        rails = (x > .5) & (x < 4) & (
            (np.abs(y - 1.8) < .05) | (np.abs(y + 1.8) < .05))
        # dx/dy=-0.1, so the forward normal points about +0.1 rad left.
        stripe = (np.abs(x - (4 - .1 * y)) < .08) & (y > -1.4) & (y < 1.8)
        image[rails | stripe] = 235
        result = perceive(image, [], 0, 1)
        self.assertGreater(result["finish_confidence"], .65)
        self.assertAlmostEqual(result["finish_heading_rad"], .10, delta=.07)
        self.assertAlmostEqual(result["finish_midpoint_y_m"], .20, delta=.12)


if __name__ == "__main__":
    unittest.main()
